import pathlib
import unittest
from functools import partial
from typing import Optional
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from negpy.desktop.session import UNCROPPED_PREVIEW_TOOLS, AppState, ToolMode
from negpy.domain.models import WorkspaceConfig


def _config_with_crop() -> WorkspaceConfig:
    from dataclasses import replace

    cfg = WorkspaceConfig()
    return replace(cfg, geometry=replace(cfg.geometry, crop_rect=(0.25, 0.25, 0.75, 0.75)))


class TestNegativePeekFramesLikeTheTools(unittest.TestCase):
    def _paint(self, tool: ToolMode) -> dict:
        from negpy.desktop.controller import AppController

        state = SimpleNamespace(
            preview_raw=np.full((40, 60, 3), 0.5, dtype=np.float32),
            current_file_hash="h1",
            config=_config_with_crop(),
            original_res=(40, 60),
            active_tool=tool,
            preview_cam_xyz=None,
            preview_camera_wb=None,
            metrics_lock=MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None),
            last_metrics={},
            peek_frame=None,
        )
        stub = SimpleNamespace(state=state, image_updated=MagicMock())
        stub._store_peek_frame = partial(AppController._store_peek_frame, stub)
        stub._peek_context = partial(AppController._peek_context, stub)
        AppController._paint_negative_peek(stub)
        return state.peek_frame

    def test_every_uncropped_tool_peeks_the_whole_frame(self):
        for tool in UNCROPPED_PREVIEW_TOOLS:
            metrics = self._paint(tool)
            self.assertTrue(metrics["crop_preview_full"], tool)
            self.assertEqual(metrics["base_positive"].shape[:2], (40, 60), tool)

    def test_a_plain_peek_is_cropped_and_says_so(self):
        metrics = self._paint(ToolMode.NONE)
        self.assertFalse(metrics["crop_preview_full"])
        self.assertLess(metrics["base_positive"].shape[0], 40)


def _controller() -> MagicMock:
    controller = MagicMock(display_transform_params=MagicMock(return_value=("sRGB", None, False)))
    controller.sharp_viewer.on_cpu_view.return_value = False
    return controller


class TestBorderGateReadsTheBuffersFlag(unittest.TestCase):
    def _update(self, metrics: dict, peek_frame: Optional[dict] = None) -> MagicMock:
        from dataclasses import replace

        from negpy.desktop.view.main_window import MainWindow

        cfg = WorkspaceConfig()
        cfg = replace(cfg, finish=replace(cfg.finish, border_size=1.0))
        stub = SimpleNamespace(
            _shown_rotation=lambda *_a: (None, (0.5, 0.5)),
            _sharp_place=lambda *_a: None,
            state=AppState(
                uploaded_files=[{"hash": "h1"}],
                last_metrics=metrics,
                gpu_enabled=False,
                config=cfg,
                # The live tool contradicts the buffer: the gate must not read it.
                active_tool=ToolMode.NONE,
                peek_frame=peek_frame,
            ),
            empty_state=MagicMock(),
            controller=_controller(),
            canvas=MagicMock(),
            _export_size_shape=None,
        )
        MainWindow._on_image_updated(stub)
        self.display_params = stub.controller.display_transform_params
        return stub.canvas.update_buffer

    def test_a_crop_preview_buffer_is_not_padded(self):
        buf = np.full((200, 300, 3), 0.5, dtype=np.float32)
        update = self._update({"base_positive": buf, "crop_preview_full": True})
        self.assertEqual(update.call_args[0][0].shape, buf.shape)
        self.assertIsNone(update.call_args.kwargs["content_rect"])

    def test_a_plain_buffer_still_gets_the_border(self):
        buf = np.full((200, 300, 3), 0.5, dtype=np.float32)
        update = self._update({"base_positive": buf, "crop_preview_full": False})
        rect = update.call_args.kwargs["content_rect"]
        self.assertIsNotNone(rect)
        self.assertGreater(rect[0], 0)


class TestThePeekFrameIsPainted(unittest.TestCase):
    _update = TestBorderGateReadsTheBuffersFlag._update

    def setUp(self):
        self.print_buffer = np.full((200, 300, 3), 0.5, dtype=np.float32)
        self.metrics = {"base_positive": self.print_buffer, "content_rect": (10, 10, 280, 180), "splash": False, "proof": True}

    def test_a_peek_on_screen_is_painted_in_place_of_the_print(self):
        peek = np.full((100, 150, 3), 0.2, dtype=np.float32)
        frame = {"base_positive": peek, "content_rect": None, "crop_preview_full": True, "splash": True, "proof": False}
        update = self._update(self.metrics, peek_frame=frame)
        self.assertIs(update.call_args[0][0], peek)
        self.assertIsNone(update.call_args.kwargs["content_rect"])
        self.display_params.assert_called_once_with(splash=True, proofed=False)

    def test_without_a_peek_frame_the_print_is_painted(self):
        update = self._update({**self.metrics, "crop_preview_full": True})
        self.assertIs(update.call_args[0][0], self.print_buffer)
        self.assertEqual(update.call_args.kwargs["content_rect"], (10, 10, 280, 180))
        self.display_params.assert_called_once_with(splash=False, proofed=True)


class TestExportSizeOpensEachSizeAt100(unittest.TestCase):
    def setUp(self):
        from negpy.desktop.view.main_window import MainWindow

        self.window = MainWindow
        self.stub = SimpleNamespace(
            _shown_rotation=lambda *_a: (None, (0.5, 0.5)),
            _sharp_place=lambda *_a: None,
            # An export frame is painted only while the view is on (_paint_export_view).
            state=AppState(
                uploaded_files=[{"hash": "h1"}], last_metrics={}, gpu_enabled=False, config=WorkspaceConfig(), export_size_view=True
            ),
            empty_state=MagicMock(),
            controller=_controller(),
            canvas=MagicMock(),
            _export_size_shape=None,
        )

    def _land(self, shape: tuple[int, int]) -> None:
        buf = np.full((*shape, 3), 0.5, dtype=np.float32)
        self.stub.state.peek_frame = {"base_positive": buf, "content_rect": None, "export_view": True, "proof": True}
        self.window._on_image_updated(self.stub)

    def test_the_first_export_frame_opens_at_100(self):
        self._land((40, 60))
        self.stub.canvas.zoom_to_percent.assert_called_once_with(100.0)

    def test_an_edit_that_keeps_the_size_keeps_the_zoom(self):
        self._land((40, 60))
        self._land((40, 60))
        self.stub.canvas.zoom_to_percent.assert_called_once_with(100.0)

    def test_a_new_export_size_opens_at_100_again(self):
        self._land((40, 60))
        self._land((80, 120))
        self.assertEqual(self.stub.canvas.zoom_to_percent.call_count, 2)

    def test_turning_it_on_again_opens_at_100(self):
        self._land((40, 60))
        self.window._on_export_size_view_changed(self.stub, False)
        self.window._on_export_size_view_changed(self.stub, True)
        self._land((40, 60))
        self.assertEqual(self.stub.canvas.zoom_to_percent.call_count, 2)

    def test_a_plain_render_leaves_the_zoom_alone(self):
        self.stub.state.last_metrics = {"base_positive": np.full((40, 60, 3), 0.5, dtype=np.float32)}
        self.window._on_image_updated(self.stub)
        self.stub.canvas.zoom_to_percent.assert_not_called()


class TestTheToolSetIsSpelledOnce(unittest.TestCase):
    def test_no_hand_spelled_copy_outside_session(self):
        root = pathlib.Path(__file__).resolve().parents[1] / "negpy"
        offenders = [
            str(p.relative_to(root))
            for p in root.rglob("*.py")
            if p.name != "session.py" and "ToolMode.CROP_MANUAL, ToolMode.ANALYSIS_DRAW" in p.read_text(encoding="utf-8")
        ]
        self.assertEqual(offenders, [], "spell the set once: UNCROPPED_PREVIEW_TOOLS in session.py")


if __name__ == "__main__":
    unittest.main()
