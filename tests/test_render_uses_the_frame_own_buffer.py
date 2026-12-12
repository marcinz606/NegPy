"""A render reads the buffer of the frame it paints.

The buffer on the state belongs to the frame it was decoded for. A render that
reads it for another frame measures the other frame's picture, so the frame comes
back with a reading that is not its own, and the picture changes under the user.
"""

import gc
import sys
from unittest.mock import MagicMock, patch

import numpy as np

from PyQt6.QtWidgets import QApplication

from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager

if not QApplication.instance():
    _app = QApplication(sys.argv)


def _controller() -> AppController:
    session = MagicMock(spec=DesktopSessionManager)
    session.state = AppState()
    session.repo = MagicMock()
    session.asset_model = MagicMock()
    with (
        patch("negpy.desktop.controller.RenderWorker") as render_worker,
        patch("negpy.desktop.controller.PreviewManager") as preview_manager,
    ):
        render_worker.return_value = MagicMock()
        preview_manager.return_value = MagicMock()
        preview_manager.return_value.load_linear_preview.return_value = (None, (0, 0), {})
        return AppController(session)


def _stop(controller: AppController) -> None:
    controller.roll_ai_worker.cancel()
    controller.ai_worker.cancel()
    for name in ("render", "export", "thumb", "norm", "discovery", "preview_load", "prefetch_load", "scan", "ai", "roll_ai"):
        thread = getattr(controller, f"{name}_thread", None)
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()
    del controller
    gc.collect()


def test_a_render_of_a_frame_reads_its_own_buffer() -> None:
    """The frame on the canvas is the frame the render paints."""
    controller = _controller()
    try:
        controller.state.preview_raw = np.zeros((8, 8, 3), dtype=np.float32)
        controller.state.preview_lens_path = "/p/a.tif"
        controller.state.current_file_path = "/p/a.tif"
        controller.state.current_file_hash = "a"
        sent = []
        controller.render_requested.connect(sent.append)

        controller.request_render()

        assert sent, "the frame is rendered"
        assert sent[0].buffer is controller.state.preview_raw
    finally:
        _stop(controller)


def test_a_render_waits_for_the_frame_own_buffer() -> None:
    """The buffer still belongs to the frame the user left.

    The frame's own buffer arrives with its decode. A render before that reads
    the other frame's picture, so the frame would be measured on it.
    """
    controller = _controller()
    try:
        controller.state.preview_raw = np.zeros((8, 8, 3), dtype=np.float32)
        controller.state.preview_lens_path = "/p/other.tif"
        controller.state.current_file_path = "/p/a.tif"
        controller.state.current_file_hash = "a"
        sent = []
        controller.render_requested.connect(sent.append)

        controller.request_render()

        assert not sent, "the frame waits for its own buffer"
    finally:
        _stop(controller)
