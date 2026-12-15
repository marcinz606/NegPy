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
    """The engine writes every render into one output texture, so a repaint of it must wait
    while it holds a frame that is not the one on screen."""

    def setUp(self):
        super().setUp()
        self.state.current_file_hash = "frame"
        self.state.uploaded_files = [{"path": "/x/a.tif", "hash": "frame"}]
        self.shown = MagicMock(spec=GPUTexture)

    def _land_edit(self):
        self.controller._on_render_finished(None, {"source_hash": "frame", "base_positive": self.shown})

    def _repaints_now(self) -> bool:
        self.repaints.clear()
        self.controller.repaint_display()
        return bool(self.repaints)

    def test_a_shown_edit_frame_repaints(self):
        self._land_edit()
        self.assertTrue(self._repaints_now())

    def test_a_compare_capture_holds_the_texture_until_the_edit_lands_again(self):
        self._land_edit()
        self.controller._on_render_finished(None, {"source_hash": "frame", "compare": True, "base_positive": self.shown})
        self.assertFalse(self._repaints_now())
        self._land_edit()
        self.assertTrue(self._repaints_now())

    def test_a_dispatched_compare_capture_holds_the_texture(self):
        self._land_edit()
        self.state.preview_raw = np.zeros((4, 4, 3), np.float32)
        self.controller.request_render(readback_metrics=False, config_override=self.state.config, compare_capture=True)
        self.assertFalse(self._repaints_now())

    def test_a_dropped_frame_holds_the_texture(self):
        self._land_edit()
        self.controller._on_render_finished(None, {"source_hash": "another frame"})
        self.assertFalse(self._repaints_now())

    def test_a_test_strip_holds_the_texture(self):
        self._land_edit()
        self.state.preview_raw = np.zeros((4, 4, 3), np.float32)
        self.controller.toggle_test_strip(force=True)
        self.assertTrue(self.state.test_strip_pending)
        self.assertFalse(self._repaints_now())

    def test_a_host_buffer_is_never_overwritten(self):
        self.state.last_metrics["base_positive"] = np.zeros((2, 2, 3), np.float32)
        self.controller._pool_shows_edit = False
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
        window = types.SimpleNamespace(
            state=state,
            controller=controller,
            canvas=canvas,
            empty_state=MagicMock(),
            _export_size_shape=None,
            _refresh_image_info=MagicMock(),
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
