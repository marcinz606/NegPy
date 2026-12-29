import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from negpy.desktop.session import AppState
from negpy.desktop.view.canvas.overlay import CanvasOverlay

_app = QApplication.instance() or QApplication([])


def test_leaving_compare_drops_the_divider_cursor() -> None:
    overlay = CanvasOverlay(AppState())
    overlay.setCursor(Qt.CursorShape.SplitHCursor)
    overlay.state.compare_mode = False

    overlay.refresh_compare()

    assert overlay.cursor().shape() != Qt.CursorShape.SplitHCursor


def test_a_new_baseline_leaves_the_divider_in_the_hand() -> None:
    overlay = CanvasOverlay(AppState())
    overlay.state.compare_mode, overlay.state.compare_before = True, np.zeros((4, 4, 3), np.float32)
    overlay._split_dragging = True

    overlay.refresh_compare()
    assert overlay._split_dragging

    overlay.state.compare_hold = True
    overlay.refresh_compare()
    assert not overlay._split_dragging

    overlay.state.compare_hold, overlay._split_dragging, overlay.state.compare_before = False, True, None
    overlay.refresh_compare()
    assert not overlay._split_dragging
