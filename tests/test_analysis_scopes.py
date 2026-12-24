"""The scope passes a drag frame runs, the render a tab switch asks for, and the texture
a dispatched render must not write into."""

import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PyQt6.QtWidgets import QApplication

from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager
from negpy.desktop.workers.render import RenderTask
from negpy.domain.models import ProofCondition, WorkspaceConfig
from negpy.infrastructure.gpu.resources import GPUTexture
from negpy.services.rendering.preview_manager import PreviewManager

if not QApplication.instance():
    _app = QApplication(sys.argv)


class TestAnalysisScopes(unittest.TestCase):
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

    def test_drag_frames_run_the_scopes_of_the_tab_in_front(self):
        expected = {
            "curve": {"hist"},
            "waveform": {"hist", "waveform"},
            "parade": {"hist", "waveform"},
            "vectorscope": {"hist", "vectorscope"},
        }
        with patch.object(self.controller, "proof_profiles", return_value=None):
            for view, scopes in expected.items():
                self.state.active_analysis_view = view
                self.assertEqual(self.controller._interactive_scopes(), scopes, view)

    def test_drag_frames_measure_the_gamut_only_against_an_output_profile(self):
        self.state.active_analysis_view = "curve"
        with patch.object(self.controller, "proof_profiles", return_value=ProofCondition(None, "/paper.icc")):
            self.assertEqual(self.controller._interactive_scopes(), {"hist", "color_hist"})
        with patch.object(self.controller, "proof_profiles", return_value=ProofCondition("/scanner.icc", None)):
            self.assertEqual(self.controller._interactive_scopes(), {"hist"})

    def _tab_switch_renders(self, view: str, ran) -> bool:
        self.state.active_analysis_view = view
        if ran == "absent":
            self.state.last_metrics.pop("scope_subset", None)
        else:
            self.state.last_metrics["scope_subset"] = ran
        with (
            patch.object(self.controller, "proof_profiles", return_value=None),
            patch.object(self.controller, "request_render") as render,
        ):
            self.controller.refresh_analysis_scopes()
        return render.called

    def test_a_tab_switch_renders_the_scopes_a_drag_frame_skipped(self):
        self.assertTrue(self._tab_switch_renders("waveform", frozenset({"hist"})))
        self.assertTrue(self._tab_switch_renders("vectorscope", frozenset({"hist", "waveform"})))

    def test_a_tab_switch_renders_nothing_when_its_scopes_are_current(self):
        self.assertFalse(self._tab_switch_renders("curve", frozenset({"hist"})))
        self.assertFalse(self._tab_switch_renders("waveform", frozenset({"hist", "waveform"})))
        self.assertFalse(self._tab_switch_renders("waveform", None))
        self.assertFalse(self._tab_switch_renders("waveform", "absent"))

    def test_a_tab_switch_does_not_end_a_peek(self):
        self.state.flat_peek = True
        self.assertFalse(self._tab_switch_renders("waveform", frozenset({"hist"})))

    def _dispatched(self, shown) -> RenderTask:
        self.state.last_metrics["base_positive"] = shown
        sent: list = []
        self.controller.render_requested.connect(sent.append)
        try:
            task = RenderTask(buffer=np.zeros((2, 2, 3), np.float32), config=WorkspaceConfig(), source_hash="f", preview_size=16.0)
            self.controller._emit_render(task)
        finally:
            self.controller.render_requested.disconnect(sent.append)
        self.assertEqual(len(sent), 1)
        return sent[0]

    def test_a_dispatched_render_names_the_texture_on_screen(self):
        shown = MagicMock(spec=GPUTexture)
        self.assertIs(self._dispatched(shown).displayed_output, shown)

    def test_a_host_buffer_on_screen_names_no_texture(self):
        self.assertIsNone(self._dispatched(np.zeros((2, 2, 3), np.float32)).displayed_output)


if __name__ == "__main__":
    unittest.main()
