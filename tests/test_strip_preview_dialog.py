"""Offline tests for the whole-strip preview dialog.

Constructs the real StripPreviewDialog against a light fake controller under an
offscreen Qt platform. Proves the per-frame tiles, the Use gating, the getters
the sidebar reads on accept, and the roll-preview request/result flow.
"""

from __future__ import annotations

import dataclasses
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QObject, QPoint, Qt, pyqtSignal
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from negpy.desktop.view.widgets.scan_preview_common import preview_positive
from negpy.desktop.view.widgets.strip_preview_dialog import (
    _TILE_H_MAX,
    StripPreviewDialog,
    _display_to_scan_rect,
    _scan_to_display_rect,
)
from negpy.infrastructure.scanners.base import ScannerCapabilities, ScannerDevice
from negpy.infrastructure.scanners.params import ScanMode
from negpy.infrastructure.scanners.roll import RollPreview

if not QApplication.instance():
    _app = QApplication(sys.argv)


def _device(capacity: int) -> ScannerDevice:
    caps = ScannerCapabilities(
        ir_channel=False,
        supported_dpi=(1000, 4000),
        supported_depths=(8, 14),
        sources=(ScanMode.NEGATIVE,),
        max_area_mm=(25.0, 38.0),
        adapter_frame_capacity=capacity,
        can_eject=True,
    )
    return ScannerDevice(id="coolscan3:usb:libusb:001:050", vendor="Nikon", model="LS-50", capabilities=caps)


def _discovery_device() -> ScannerDevice:
    """A transport that measures the strip: no capacity, tiles grow from the previews."""
    caps = ScannerCapabilities(
        ir_channel=False,
        supported_dpi=(4000,),
        supported_depths=(16,),
        sources=(ScanMode.NEGATIVE,),
        max_area_mm=(25.0, 38.0),
        adapter_frame_capacity=None,
        roll_discovery=True,
        can_eject=True,
    )
    return ScannerDevice(id="nkscan:usb:001", vendor="Nikon", model="LS-50", capabilities=caps)


class _FakeController(QObject):
    scan_roll_preview_ready = pyqtSignal(object)
    scan_roll_preview_finished = pyqtSignal()
    scan_progress = pyqtSignal(float, str)
    scan_error = pyqtSignal(str)
    scan_cancelled = pyqtSignal()
    scan_strip_returned = pyqtSignal(bool)

    def __init__(self, *, raise_on_preview: bool = False) -> None:
        super().__init__()
        self.preview_reqs: list = []
        self.cancels = 0
        self._raise = raise_on_preview

    def cancel_scan(self) -> None:
        self.cancels += 1

    def start_roll_preview(self, req) -> None:
        if self._raise:
            raise RuntimeError("A scanner request is already active")
        self.preview_reqs.append(req)

    def deliver(self, slot: int, *, rgb=None, offset: float = 0.0, error: str | None = None) -> None:
        """Hand back one slot the way the worker does."""
        self.scan_roll_preview_ready.emit(
            RollPreview(slot=slot, rgb=_rgb() if rgb is None and error is None else rgb, offset=offset, error=error)
        )

    def deliver_all(self, slots, *, offset: float = 0.0) -> None:
        for slot in slots:
            self.deliver(slot, offset=offset)
        self.scan_roll_preview_finished.emit()


def _rgb():
    return np.zeros((8, 8, 3), dtype=np.uint8)


def test_the_current_frame_takes_the_film_strips_line():
    from PyQt6.QtGui import QColor

    from negpy.desktop.view.styles.theme import THEME

    ctl = _FakeController()
    dialog = StripPreviewDialog(ctl, _device(3))
    dialog.show()
    ctl.deliver_all((1, 2, 3))

    def mat(frame: int) -> list[str]:
        """The pixels of the mat from its left edge to the picture, half way down."""
        QApplication.processEvents()
        tile = dialog._tiles[frame]
        image, label = tile._mat.grab().toImage(), tile.label
        assert (label.x(), label.y()) == (4, 4)
        return [image.pixelColor(x, label.y() + label.height() // 2).name() for x in range(4)]

    ground, line = mat(2)[0], QColor(THEME.border_open).name()
    assert mat(1) == [ground, line, line, ground]
    assert mat(2) == [ground] * 4
    dialog._select(2)
    assert mat(1) == [ground] * 4
    assert mat(2) == [ground, line, line, ground]
    dialog.done(0)


def _double_click(slider, x: int | None = None) -> None:
    QTest.mouseDClick(slider, Qt.MouseButton.LeftButton, pos=QPoint(round(slider._handle_x()) if x is None else x, slider.height() // 2))


def _set(slider, value: float) -> None:
    """Move an offset or drift slider as a hand does, without the pause before it reports."""
    slider.mirror_value(value, commit=False)


def _nudge(dialog, frame: int, value: float) -> None:
    """Move one frame with the slider of the frame card."""
    dialog._select(frame)
    _set(dialog.frame_offset_slider, value)


def _preview_one(dialog, frame: int) -> None:
    dialog._select(frame)
    dialog._on_preview_current()


@pytest.fixture(autouse=True)
def _answers(monkeypatch):
    """What the discard question gets, and how often it is asked: a real message box would wait for a click."""
    asked: dict = {"count": 0, "answer": True}

    def confirm(*_args, **_kwargs) -> bool:
        asked["count"] += 1
        return asked["answer"]

    monkeypatch.setattr("negpy.desktop.view.widgets.strip_preview_dialog.confirm_action", confirm)
    return asked


@pytest.fixture(autouse=True)
def _destroy_dialogs():
    """A dialog left to the garbage collector can be destroyed while another one paints, which crashes."""
    yield
    for window in QApplication.topLevelWidgets():
        if isinstance(window, StripPreviewDialog):
            _dispose(window)


def test_builds_one_tile_per_frame() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(6))
    assert sorted(dialog._tiles) == [1, 2, 3, 4, 5, 6]


def test_preview_uses_lowest_supported_dpi() -> None:
    caps = ScannerCapabilities(
        ir_channel=False,
        supported_dpi=(90, 400, 4000),
        supported_depths=(8, 14),
        sources=(ScanMode.NEGATIVE,),
        max_area_mm=(25.0, 38.0),
        adapter_frame_capacity=6,
        can_eject=True,
    )
    device = ScannerDevice(id="coolscan3:usb:libusb:001:050", vendor="Nikon", model="LS-50", capabilities=caps)
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, device)

    _preview_one(dialog, 1)

    assert controller.preview_reqs[0].dpi == 90


def test_offset_indicator_grows_from_the_right_tracking_the_slider() -> None:
    # The tile is anchored to the next scan, so +offset slides content toward the
    # display's LEFT and the band grows from the RIGHT: film past the frame
    # boundary the transport cannot deliver at this offset.
    dialog = StripPreviewDialog(_FakeController(), _device(3), initial_offset=4.0)
    dialog._refresh_offset_indicators()

    ((frac, edge),) = dialog._tiles[1].label._offset_indicators
    assert edge == "right"
    assert frac == pytest.approx(4.0 / 38.0, abs=1e-3)  # extent = max_area_mm[1]


def test_preview_offsets_follow_drift_per_frame_position() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3), initial_offset=1.0, initial_offset_modifier=0.2)

    dialog._on_preview_all()

    # Offsets go out as fractions of one pitch; the session converts and clamps.
    offsets = controller.preview_reqs[0].offsets
    assert [offsets[f] * 38.0 for f in (1, 2, 3)] == pytest.approx([1.0, 1.2, 1.4])


def test_negative_drift_floors_the_offset_at_zero() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3), initial_offset=0.3, initial_offset_modifier=-0.25)

    assert dialog._offset_for_frame(1) == pytest.approx(0.3)
    assert dialog._offset_for_frame(2) == pytest.approx(0.05)
    assert dialog._offset_for_frame(3) == 0.0  # below 0 is physically impossible


def test_drift_slider_spans_plus_minus_two_point_five() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3), initial_offset_modifier=2.5)
    assert (dialog.drift_slider.spin.minimum(), dialog.drift_slider.spin.maximum()) == (-2.5, 2.5)
    assert dialog.frame_offset_modifier() == pytest.approx(2.5)


def test_negative_drift_pins_the_line_to_the_edge_on_floored_frames() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3))

    _set(dialog.drift_slider, -0.5)  # -0.50 mm/frame, base 0

    assert dialog._tiles[1].label._offset_indicators == []  # raw 0: genuinely no offset
    ((f2, e2),) = dialog._tiles[2].label._offset_indicators
    assert (e2, f2) == ("right", 0.0)  # floored → line pinned at the edge
    ((f3, e3),) = dialog._tiles[3].label._offset_indicators
    assert (e3, f3) == ("right", 0.0)


def test_drift_slider_updates_indicators_live_per_frame() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3))

    _set(dialog.drift_slider, 0.5)  # +0.50 mm/frame

    assert dialog.drift_slider.spin.text() == "0.50 mm/frame"
    assert dialog._tiles[1].label._offset_indicators == []  # frame 1: no drift yet
    ((f2, e2),) = dialog._tiles[2].label._offset_indicators
    assert (e2, f2) == ("right", pytest.approx(0.5 / 38.0, abs=1e-3))
    ((f3, e3),) = dialog._tiles[3].label._offset_indicators
    assert (e3, f3) == ("right", pytest.approx(1.0 / 38.0, abs=1e-3))


def test_offset_slider_is_non_negative_up_to_ten_mm() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3), initial_offset=-2.0)

    assert (dialog.offset_slider.spin.minimum(), dialog.offset_slider.spin.maximum()) == (0.0, 10.0)
    assert dialog.frame_offset() == 0.0  # a stale negative setting clamps to 0


def test_indicator_is_absolute_per_frame_not_relative_to_the_shown_preview() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3), initial_offset=2.0)

    # Preview frame 1 at the current offset — the band must still show the
    # absolute 2.0 mm cut, not disappear because "nothing changed".
    _preview_one(dialog, 1)
    controller.deliver(1, offset=2.0 / 38.0)

    ((frac, edge),) = dialog._tiles[1].label._offset_indicators
    assert edge == "right"
    assert frac == pytest.approx(2.0 / 38.0, abs=1e-3)


def test_offset_and_drift_sliders_reset_to_zero_on_double_click() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3), initial_offset=2.0, initial_offset_modifier=0.5)

    _double_click(dialog.offset_slider.slider)
    _double_click(dialog.drift_slider.slider)

    assert dialog.frame_offset() == 0.0
    assert dialog.frame_offset_modifier() == 0.0
    assert all(not tile.label._offset_indicators for tile in dialog._tiles.values())


@pytest.mark.parametrize("modifier, moved", [(Qt.KeyboardModifier.NoModifier, 0.1), (Qt.KeyboardModifier.ShiftModifier, 1.0)])
def test_a_click_beside_the_handle_of_the_offset_slider_steps_it(monkeypatch, modifier, moved) -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3), initial_offset=2.0)
    monkeypatch.setattr(QApplication, "keyboardModifiers", staticmethod(lambda: modifier))
    slider = dialog.offset_slider.slider

    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=QPoint(slider.width() - 4, slider.height() // 2))
    assert dialog.frame_offset() == pytest.approx(2.0 + moved)
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=QPoint(4, slider.height() // 2))
    assert dialog.frame_offset() == pytest.approx(2.0)


def test_a_fast_second_click_on_an_end_steps_and_does_not_reset() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3), initial_offset=2.0)

    _double_click(dialog.offset_slider.slider, x=4)
    dialog.offset_slider.slider.release()

    assert dialog.frame_offset() == pytest.approx(1.9)


def test_enter_and_the_filled_button_follow_the_next_step() -> None:
    """Preview the strip, then scan it, then, with nothing picked, go back."""
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))

    def next_step() -> tuple[list[str], list[str]]:
        buttons = {"preview": dialog.preview_all_btn, "apply": dialog.ok_btn, "scan": dialog.scan_btn}
        return [n for n, b in buttons.items() if b.isDefault()], [n for n, b in buttons.items() if b.property("primary")]

    assert dialog.ok_btn.text() == "Apply Framing" and dialog.scan_btn.text().strip() == "Scan 3 frames"
    assert next_step() == (["preview"], ["preview"])
    assert dialog.scan_btn.isEnabled()  # a saved framing can scan without a new preview

    dialog._on_preview_all()
    controller.deliver_all((1, 2, 3))
    assert next_step() == (["scan"], ["scan"])

    dialog.select_none_btn.click()
    assert dialog.scan_btn.text().strip() == "Scan"
    assert next_step() == (["apply"], ["scan"])


def test_the_detail_lives_where_the_hand_is_and_in_the_guide() -> None:
    from negpy.desktop.view.widgets.section_help_dialog import has_guide

    dialog = StripPreviewDialog(_FakeController(), _device(3))

    assert "line it up" in dialog.offset_slider.toolTip()
    assert "per frame position" in dialog.drift_slider.toolTip()
    assert has_guide("scan_strip") and dialog.help_btn.isVisibleTo(dialog) is True


def test_preview_dpi_dropdown_defaults_to_lowest_and_flows_into_requests() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))  # supported_dpi=(1000, 4000)
    assert dialog._preview_dpi() == 1000

    dialog.preview_dpi_combo.setCurrentIndex(1)
    _preview_one(dialog, 1)

    assert controller.preview_reqs[0].dpi == 4000


def test_preview_positive_inverts_and_levels() -> None:
    neg = np.zeros((4, 4, 3), dtype=np.uint8)
    neg[:, :2, :] = 20  # low negative value = scene shadow → should become bright
    neg[:, 2:, :] = 200  # high negative value = scene highlight → should become dark
    pos = preview_positive(neg)
    assert pos.dtype == np.uint8
    assert pos.shape == neg.shape
    assert pos[:, :2, :].mean() > pos[:, 2:, :].mean()  # inverted


def test_scan_button_marks_scan_requested_and_use_does_not() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3))
    assert dialog.scan_requested() is False

    dialog._on_scan_clicked()
    assert dialog.scan_requested() is True

    other = StripPreviewDialog(_FakeController(), _device(3))
    other.accept()
    assert other.scan_requested() is False


def test_tiles_have_constant_size_at_landscape_aspect() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3))  # max_area_mm=(25, 38) → aspect 1.52
    assert dialog._tile_aspect == pytest.approx(38.0 / 25.0, abs=1e-3)

    w, h = dialog._tile_size()
    assert h == 140
    assert w == int(h * dialog._tile_aspect)
    assert (dialog._tiles[1].label.width(), dialog._tiles[1].label.height()) == (w, h)

    dialog.resize(2000, 1000)  # tiles must not track the window size
    assert (dialog._tiles[1].label.width(), dialog._tiles[1].label.height()) == (w, h)


def test_scan_button_is_gated_on_a_frame_being_checked() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3))
    for tile in dialog._tiles.values():
        tile.toggle.setChecked(False)
    assert dialog.scan_btn.isEnabled() is False
    dialog._tiles[2].toggle.setChecked(True)
    assert dialog.scan_btn.isEnabled() is True


def test_use_is_disabled_when_no_frame_is_checked() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3))
    for tile in dialog._tiles.values():
        tile.toggle.setChecked(False)
    assert dialog.ok_btn.isEnabled() is False
    dialog._tiles[2].toggle.setChecked(True)
    assert dialog.ok_btn.isEnabled() is True


def test_getters_reflect_selection_windows_and_offset() -> None:
    scan_rect = (0.1, 0.2, 0.6, 0.7)  # a window on an unchecked frame is still kept
    dialog = StripPreviewDialog(
        _FakeController(),
        _device(3),
        initial_windows={2: scan_rect},
        initial_selected=(1, 3),
        initial_offset=0.5,
        initial_offset_modifier=0.05,
    )
    assert dialog.selected_frames() == (1, 3)
    windows = dialog.frame_windows()
    assert set(windows) == {2}
    assert windows[2] == pytest.approx(scan_rect)  # round-trips through the display rotation
    assert dialog.frame_offset() == 0.5
    assert dialog.frame_offset_modifier() == 0.05


def test_portrait_preview_is_shown_landscape() -> None:
    # The scanner raster is portrait; the strip view rotates it so the frame reads
    # landscape, as it sits on the film strip.
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))
    _preview_one(dialog, 1)
    controller.deliver(1, rgb=np.zeros((60, 20, 3), dtype=np.uint8))  # tall (H > W)
    pixmap = dialog._tiles[1].label._pixmap
    assert pixmap is not None
    assert pixmap.width() > pixmap.height()


def test_rect_transform_round_trips() -> None:
    scan = (0.1, 0.2, 0.6, 0.7)
    assert _display_to_scan_rect(_scan_to_display_rect(scan)) == pytest.approx(scan)


def test_scan_top_maps_to_display_left() -> None:
    # The scan top (small fy) is the frame's feed-axis start, adjacent to the
    # PREVIOUS frame; after the -90 rotation it lands on the display's LEFT edge,
    # so tiles laid out 1..N left-to-right read continuously like the strip.
    assert _scan_to_display_rect((0.0, 0.0, 1.0, 0.25)) == pytest.approx((0.0, 0.0, 0.25, 1.0))


def test_preview_all_asks_for_the_whole_strip_in_one_request() -> None:
    # The session owns the traversal: one request for every slot, results streamed
    # back per slot. A transport that reads the strip in one pass can honour this.
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))

    dialog._on_preview_all()

    assert [r.slots for r in controller.preview_reqs] == [(1, 2, 3)]
    assert dialog.preview_all_btn.isEnabled() is False  # locked until finished

    controller.deliver_all((1, 2, 3))

    assert all(dialog._tiles[f].label.has_frame() for f in (1, 2, 3))
    assert dialog.preview_all_btn.isEnabled() is True


def test_previews_route_by_their_own_slot_number() -> None:
    """Results carry their slot, so out-of-order delivery still lands correctly."""
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))

    dialog._on_preview_all()
    controller.deliver(3)
    controller.deliver(1)

    assert dialog._tiles[1].label.has_frame() is True
    assert dialog._tiles[2].label.has_frame() is False
    assert dialog._tiles[3].label.has_frame() is True


def test_a_failed_slot_does_not_abort_the_strip() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))

    dialog._on_preview_all()
    controller.deliver(1, error="film jam")
    controller.deliver(2)
    controller.deliver(3)
    controller.scan_roll_preview_finished.emit()

    assert dialog._tiles[1].label.has_frame() is False
    assert all(dialog._tiles[f].label.has_frame() for f in (2, 3))
    assert "1" in dialog.status_strip.message()  # the failed slot is named
    assert dialog.preview_all_btn.isEnabled() is True


def test_a_terminal_error_unlocks_the_dialog() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))

    dialog._on_preview_all()
    controller.scan_error.emit("scanner went away")

    assert dialog.preview_all_btn.isEnabled() is True
    assert "scanner went away" in dialog.status_strip.message()


def test_a_second_preview_is_refused_while_one_is_running() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))

    dialog._on_preview_all()
    _preview_one(dialog, 2)

    assert len(controller.preview_reqs) == 1


def test_start_preview_busy_is_handled_gracefully() -> None:
    controller = _FakeController(raise_on_preview=True)
    dialog = StripPreviewDialog(controller, _device(3))

    _preview_one(dialog, 1)  # must not raise

    assert controller.preview_reqs == []
    assert dialog.preview_all_btn.isEnabled() is True


def _pitch_device(capacity: int, pitch: float = 37.83) -> ScannerDevice:
    device = _device(capacity)
    return ScannerDevice(
        id=device.id,
        vendor=device.vendor,
        model=device.model,
        capabilities=dataclasses.replace(device.capabilities, frame_pitch_mm=pitch),
    )


def test_current_preview_sits_flush_left_and_ends_at_the_boundary() -> None:
    # The tile is anchored to the next scan: a raster previewed at the current
    # offset starts at the tile's left edge and ends where delivery blacks out.
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _pitch_device(3), initial_offset=4.8)

    _preview_one(dialog, 1)
    controller.deliver(1, offset=4.8 / 37.83)

    start, end = dialog._tiles[1].label._coverage
    assert start == pytest.approx(0.0, abs=1e-4)
    assert end == pytest.approx(1.0 - 4.8 / 37.83, abs=1e-4)
    assert dialog._tiles[1].previewed_offset == pytest.approx(4.8 / 37.83)


def test_moving_the_slider_slides_stale_previews_live() -> None:
    # No re-scan needed to see the effect: a raster previewed at x re-places at
    # (x - y, 1 - y) when the slider reads y, so content slides under the cursor.
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _pitch_device(3), initial_offset=2.0)

    _preview_one(dialog, 1)
    controller.deliver(1, offset=2.0 / 37.83)
    _set(dialog.offset_slider, 4.8)  # 4.8 mm

    start, end = dialog._tiles[1].label._coverage
    assert start == pytest.approx((2.0 - 4.8) / 37.83, abs=1e-4)
    assert end == pytest.approx(1.0 - 4.8 / 37.83, abs=1e-4)

    _set(dialog.offset_slider, 0.0)  # back down: the un-previewed head is a gap
    start, end = dialog._tiles[1].label._coverage
    assert start == pytest.approx(2.0 / 37.83, abs=1e-4)
    assert end == pytest.approx(1.0, abs=1e-4)


def test_preview_at_zero_offset_covers_the_whole_frame() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _pitch_device(3))

    _preview_one(dialog, 1)
    controller.deliver(1, offset=0.0)

    assert dialog._tiles[1].label._coverage == (0.0, 1.0)


def test_offset_indicator_lands_on_the_edge_of_its_own_preview() -> None:
    # The cut line and the previewed content must agree once the preview is current
    # — the whole "did the offset apply?" confusion was these two disagreeing.
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _pitch_device(3), initial_offset=4.8)
    label = dialog._tiles[1].label

    _preview_one(dialog, 1)
    controller.deliver(1, offset=4.8 / 37.83)

    ((frac, _edge),) = label._offset_indicators
    assert 1.0 - frac == pytest.approx(label._coverage[1], abs=1e-4)  # band starts at the raster end


def test_indicator_uses_the_reported_pitch_over_the_scan_extent() -> None:
    dialog = StripPreviewDialog(_FakeController(), _pitch_device(3), initial_offset=4.0)
    dialog._refresh_offset_indicators()

    ((frac, _edge),) = dialog._tiles[1].label._offset_indicators
    assert frac == pytest.approx(4.0 / 37.83, abs=1e-4)  # not / 38.0 (max_area_mm)


def test_offset_past_the_frame_budget_warns_about_picture_loss() -> None:
    # The 20260719 scan-2 incident: 5.5 mm offset silently cost ~3.7 mm of every
    # frame's tail (delivery ends one pitch past the frame start, frame is 36 mm).
    dialog = StripPreviewDialog(_FakeController(), _pitch_device(3), initial_offset=5.5)
    dialog._refresh_offset_indicators()

    text = dialog.warning.text()
    assert dialog.warning.isVisibleTo(dialog)
    assert "up to 3.7 mm" in text  # 5.5 - (37.83 - 36.0)
    assert "frames 1-3" in text


def test_offset_within_the_frame_budget_does_not_warn() -> None:
    dialog = StripPreviewDialog(_FakeController(), _pitch_device(3), initial_offset=5.5)
    dialog._refresh_offset_indicators()

    _set(dialog.offset_slider, 1.4)  # 1.4 mm — inside pitch - 36 mm budget

    assert not dialog.warning.isVisibleTo(dialog)  # cleared once the offset is safe


def test_drift_past_the_pitch_is_clamped_and_flagged() -> None:
    dialog = StripPreviewDialog(_FakeController(), _pitch_device(14), initial_offset=8.0, initial_offset_modifier=2.5)

    assert dialog._offset_for_frame(1) == pytest.approx(8.0)
    assert dialog._offset_for_frame(14) == pytest.approx(36.83)  # pitch - 1 mm, not 40.5
    assert "cannot move" in dialog.warning.text() and "14" in dialog.warning.text()


# ── a transport that measures the strip ───────────────────────────────────


def _discovery_device() -> ScannerDevice:
    caps = ScannerCapabilities(
        ir_channel=True,
        supported_dpi=(500, 4000),
        supported_depths=(16,),
        sources=(ScanMode.NEGATIVE,),
        max_area_mm=(24.0, 36.0),
        can_eject=True,
        roll_discovery=True,
        film_formats=("135", "66"),
    )
    return ScannerDevice(id="usb:1-3.2", vendor="Nikon", model="LS-50", capabilities=caps)


def test_a_measured_strip_opens_with_no_tiles() -> None:
    dialog = StripPreviewDialog(_FakeController(), _discovery_device())
    assert dialog._tiles == {}
    assert dialog.preview_all_btn.text().strip() == "Detect Frames"


def test_tiles_grow_from_the_frames_the_measurement_found() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())

    dialog._on_preview_all()
    controller.deliver_all((1, 2, 3))

    assert sorted(dialog._tiles) == [1, 2, 3]
    assert dialog.selected_frames() == (1, 2, 3)
    assert "3 frames detected" in dialog.status_strip.message()


def test_the_selection_is_read_off_the_tiles_that_appeared() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()
    controller.deliver_all((1, 2, 3))

    dialog._tiles[2].toggle.setChecked(False)
    assert dialog.selected_frames() == (1, 3)


def test_a_measured_strip_asks_for_a_roll_worth_of_slots() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()

    # The count is unknown until the strip is measured, so ask wide and keep what arrives.
    assert controller.preview_reqs[0].slots[0] == 1
    assert len(controller.preview_reqs[0].slots) > 6


def test_the_film_format_rides_along_with_the_request() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device(), film_format="66")
    dialog._on_preview_all()

    assert controller.preview_reqs[0].film_format == "66"


def test_a_measured_strip_slides_the_frame_instead_of_losing_its_tail() -> None:
    """The whole rect is re-addressed, so the raster keeps full length and just moves."""
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()
    controller.deliver_all((1,), offset=0.0)
    assert dialog._tile_coverage(dialog._tiles[1]) == (0.0, 1.0)

    _set(dialog.offset_slider, 2.5)  # 2.5 mm, the whole span
    start, end = dialog._tile_coverage(dialog._tiles[1])
    assert start < 0.0 and end < 1.0
    assert end - start == pytest.approx(1.0), "a slid frame is still a whole frame"


def test_a_measured_strip_draws_no_line_when_it_moves() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()
    controller.deliver_all((1,), offset=0.0)
    assert dialog._tiles[1].label._offset_indicators == []

    _set(dialog.offset_slider, 2.5)
    assert dialog._tiles[1].label._offset_indicators == []
    assert dialog.warning.text() == ""


def test_a_measured_strip_can_slide_a_frame_backwards() -> None:
    dialog = StripPreviewDialog(_FakeController(), _discovery_device())
    assert dialog.offset_slider.spin.minimum() < 0

    _set(dialog.offset_slider, -2.5)
    assert dialog.frame_offset() == -2.5


def test_a_feeder_cannot_slide_backwards() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3))
    assert dialog.offset_slider.spin.minimum() == 0


def test_an_empty_strip_says_so() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()
    controller.scan_roll_preview_finished.emit()

    assert "No frames were detected" in dialog.status_strip.message()
    assert dialog.ok_btn.isEnabled() is False


def test_a_measured_strip_offers_no_preview_resolution() -> None:
    """Its previews are cut from the measurement's own pass; nothing chooses that resolution."""
    dialog = StripPreviewDialog(_FakeController(), _discovery_device())
    assert dialog.preview_dpi_combo.isVisibleTo(dialog) is False
    assert dialog.preview_dpi_label.isVisibleTo(dialog) is False


def test_a_feeder_still_picks_its_preview_resolution() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(6))
    assert dialog.preview_dpi_combo.isVisibleTo(dialog) is True


def test_a_measured_strip_raster_is_not_rotated() -> None:
    """nkscan delivers the feed axis along the columns already, unlike a coolscan3 raster."""
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()
    controller.deliver(1, rgb=np.zeros((8, 24, 3), dtype=np.uint8))

    pixmap = dialog._tiles[1].label._pixmap
    assert (pixmap.width(), pixmap.height()) == (24, 8)


def test_a_feeder_raster_turns_landscape() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))
    _preview_one(dialog, 1)
    controller.deliver(1, rgb=np.zeros((24, 8, 3), dtype=np.uint8))

    pixmap = dialog._tiles[1].label._pixmap
    assert (pixmap.width(), pixmap.height()) == (24, 8)


def test_a_measured_strip_crop_maps_display_x_to_the_feed_and_display_top_to_the_sensor_end() -> None:
    # The tile is not rotated, but the backend window has y along the feed and x along the
    # sensor, high addresses at the top: the same transform a feeder tile needs.
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()
    controller.deliver_all((1,))
    dialog._tiles[1].label.set_window((0.0, 0.0, 0.5, 0.3))  # top-left: first half of the feed

    assert dialog.frame_windows()[1] == pytest.approx((0.7, 0.0, 1.0, 0.5))


# ── picking the frames to scan ────────────────────────────────────────────


def test_an_unmeasured_strip_says_it_is_working_rather_than_what_to_press() -> None:
    dialog = StripPreviewDialog(_FakeController(), _discovery_device())
    assert dialog._empty_hint.isVisibleTo(dialog) is True
    assert "Finding the frames" in dialog._empty_hint.text()
    assert dialog.selection_label.text() == "none yet"


def test_the_hint_goes_once_the_strip_has_frames() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()
    controller.deliver_all((1, 2, 3))

    assert dialog._empty_hint.isVisibleTo(dialog) is False


def test_the_selection_is_counted_where_the_buttons_are() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()
    controller.deliver_all((1, 2, 3))
    assert dialog.selection_label.text() == "3 of 3 frames"

    dialog._tiles[2].toggle.setChecked(False)
    assert dialog.selection_label.text() == "2 of 3 frames"


def test_none_and_all_move_the_whole_selection() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()
    controller.deliver_all((1, 2, 3))

    dialog.select_none_btn.click()
    assert dialog.selected_frames() == ()
    # Nothing to scan, so neither button that would act on it is live.
    assert dialog.ok_btn.isEnabled() is False and dialog.scan_btn.isEnabled() is False

    dialog.select_all_btn.click()
    assert dialog.selected_frames() == (1, 2, 3)
    assert dialog.ok_btn.isEnabled() is True


def test_stopping_a_running_preview_cancels_it_and_keeps_the_dialog_open() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()
    assert dialog.cancel_btn.text() == "Stop Preview"

    dialog.cancel_btn.click()

    assert controller.cancels == 1
    assert dialog.result() == 0  # not rejected: the tiles already in hand stay


def test_cancel_closes_the_dialog_when_no_preview_is_running() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())

    dialog.cancel_btn.click()

    assert controller.cancels == 0
    assert dialog.isVisible() is False


def test_leaving_mid_preview_stops_the_transport() -> None:
    # The unit is held for the whole pass, so an abandoned preview would refuse the next scan.
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()

    dialog.accept()

    assert controller.cancels == 1


def test_committing_is_refused_while_the_preview_runs() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()
    controller.deliver_all((1, 2, 3))
    assert dialog.ok_btn.isEnabled() is True

    dialog._on_preview_all()

    assert dialog.ok_btn.isEnabled() is False
    assert dialog.scan_btn.isEnabled() is False


def test_preview_progress_reaches_the_bar_and_names_the_phase() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()

    controller.scan_progress.emit(0.4, "Detecting frames")

    assert dialog.status_strip._bar.value() == 40
    assert dialog.status_strip._bar.format() == "Detecting frames… %p%"

    controller.deliver_all((1,))
    assert dialog.status_strip.showing() != "progress"


def test_idle_progress_updates_are_ignored() -> None:
    # A batch scan started from the sidebar drives the same signal.
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())

    controller.scan_progress.emit(0.9, "Scanning")

    assert dialog.status_strip._bar.value() == 0


def test_reversal_film_previews_without_inversion() -> None:
    slide = np.zeros((4, 4, 3), dtype=np.uint8)
    slide[:, :2, :] = 20  # a dark slide stays dark
    slide[:, 2:, :] = 200
    pos = preview_positive(slide, "positive")
    assert pos[:, :2, :].mean() < pos[:, 2:, :].mean()


def test_the_film_type_decides_which_way_a_tile_reads() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device(), film_type="kodachrome")
    dialog._on_preview_all()
    rgb = np.zeros((4, 8, 3), dtype=np.uint8)
    rgb[:, :4, :] = 20
    rgb[:, 4:, :] = 200

    controller.deliver(1, rgb=rgb)

    assert dialog._tiles[1].label.has_frame() is True


def test_a_measured_strip_says_it_is_measuring_not_how_many_slots_it_asked_for() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())

    dialog._on_preview_all()

    assert dialog.status_strip.message() == "Measuring the strip…"


def test_a_feeder_still_counts_the_frames_it_previews() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))

    dialog._on_preview_all()

    assert dialog.status_strip.message() == "Previewing 3 frames…"


def test_the_offset_on_a_measured_strip_goes_one_frame_pitch_in_each_direction() -> None:
    # Nikon Scan moves a frame by one frame or less. The transport holds it on the strip.
    measured = StripPreviewDialog(_FakeController(), _discovery_device())
    assert (measured.offset_slider.spin.minimum(), measured.offset_slider.spin.maximum()) == (-36.0, 36.0)

    _set(measured.offset_slider, 400.0)
    assert measured.frame_offset() == measured._frame_pitch()


def test_a_saved_negative_offset_comes_back_as_it_was() -> None:
    dialog = StripPreviewDialog(_FakeController(), _discovery_device(), initial_offset=-1.5)
    assert dialog.frame_offset() == -1.5
    assert dialog.offset_slider.spin.text() == "-1.50 mm"


# ── the per-frame offset slider ───────────────────────────────────────────


def test_a_tile_slider_corrects_its_own_frame_only() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3), initial_offset=2.0)

    _nudge(dialog, 2, -0.5)  # tenths of a mm

    assert dialog._raw_offset_for_frame(1) == pytest.approx(2.0)
    assert dialog._raw_offset_for_frame(2) == pytest.approx(1.5)
    assert dialog._raw_offset_for_frame(3) == pytest.approx(2.0)


def test_a_tile_slider_moves_that_tiles_band_and_no_other() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3), initial_offset=4.0)

    _nudge(dialog, 2, 1.9)  # +1.9 mm

    ((first, _),) = dialog._tiles[1].label._offset_indicators
    ((second, _),) = dialog._tiles[2].label._offset_indicators
    assert first == pytest.approx(4.0 / 38.0, abs=1e-3)
    assert second == pytest.approx(5.9 / 38.0, abs=1e-3)


def test_frame_offsets_reports_the_corrected_frames_only() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3))

    _nudge(dialog, 3, 0.7)

    assert dialog.frame_offsets() == {3: 0.7}


def test_a_saved_correction_comes_back_on_its_tile() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3), initial_frame_offsets={2: -0.8})

    dialog._select(2)
    assert dialog.frame_offset_slider.value() == -0.8
    assert dialog.frame_offsets() == {2: -0.8}


def test_double_clicking_a_tile_slider_clears_its_correction() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3), initial_frame_offsets={1: 1.2})

    _double_click(dialog.frame_offset_slider.slider)

    assert dialog.frame_offsets() == {}


def test_the_preview_request_carries_the_per_frame_correction() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3), initial_offset=1.0, initial_frame_offsets={2: 0.9})

    dialog._on_preview_all()

    assert controller.preview_reqs[0].offsets[2] == pytest.approx(1.9 / 38.0, abs=1e-4)


# ── the tile size slider ──────────────────────────────────────────────────


def test_tiles_start_at_the_saved_size() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3), initial_tile_height=220)

    assert dialog.size_slider.value() == 220
    assert dialog._tiles[1].label.height() == 220
    assert dialog.tile_height() == 220


def test_a_saved_size_outside_the_slider_is_clamped() -> None:
    assert StripPreviewDialog(_FakeController(), _device(2), initial_tile_height=10_000).tile_height() == 340
    assert StripPreviewDialog(_FakeController(), _device(2), initial_tile_height=1).tile_height() == 90


def test_moving_the_slider_resizes_every_tile() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3))

    dialog.size_slider.setValue(300)

    assert {tile.label.height() for tile in dialog._tiles.values()} == {300}


def _cell(dialog, frame: int) -> tuple[int, int]:
    grid = dialog._strip
    return grid.getItemPosition(grid.indexOf(dialog._tiles[frame]))[:2]


def _fit(dialog, cols: int) -> None:
    dialog.resize(cols * dialog._cell_size()[0] + dialog._beside_grid(), 700)
    dialog._relayout(force=True)


def test_the_grid_reflows_to_the_columns_that_fit() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(12))

    _fit(dialog, 6)
    assert dialog._cols == 6
    assert _cell(dialog, 7) == (1, 0)

    _fit(dialog, 2)
    assert dialog._cols == 2
    assert _cell(dialog, 7) == (3, 0)


def test_a_strip_area_narrower_than_one_tile_still_shows_a_column() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3))

    dialog.resize(60, 600)
    dialog._relayout(force=True)

    assert dialog._cols == 1


def test_bigger_tiles_reflow_into_fewer_columns_at_a_fixed_width() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(12))
    _fit(dialog, 6)
    assert dialog._cols == 6

    dialog.size_slider.setValue(_TILE_H_MAX)

    assert dialog._cols < 6


def test_resizing_the_tiles_does_not_rescan() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))

    dialog.size_slider.setValue(320)

    assert controller.preview_reqs == []


def test_reflowing_does_not_accumulate_layout_items() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(6))
    before = dialog._strip.count()

    for width in (400, 900, 400, 1200):
        dialog.resize(width, 600)
        dialog._relayout(force=True)

    assert dialog._strip.count() == before


# ── the per-frame offset, end to end ──────────────────────────────────────


def test_the_preview_and_the_scan_land_on_the_same_millimetres() -> None:
    """Preview (fractions of a pitch) and scan (mm) compose base, drift and correction alike."""

    from negpy.desktop.workers.scan_worker import BatchRequest, ScanWorker
    from negpy.infrastructure.scanners.params import ScanParams

    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(5), initial_offset=1.0, initial_offset_modifier=0.2)
    _nudge(dialog, 3, -0.7)  # -0.7 mm on frame 3 alone

    dialog._on_preview_all()
    pitch = 38.0  # _device's max_area_mm[1]
    previewed = [controller.preview_reqs[0].offsets[f] * pitch for f in (1, 2, 3, 4, 5)]

    scanned: list[float] = []

    class _Service:
        def run_scan(self, device_id, params, progress, cancel):
            scanned.append(params.frame_offset_mm)
            return object()

        def write_result(self, **_kwargs):
            return "/tmp/frame.tif"

        def eject(self, *_args, **_kwargs):
            return True

    worker = ScanWorker()
    worker._service = _Service()  # type: ignore[assignment]
    worker.run_batch(
        BatchRequest(
            device_id="coolscan3:test",
            params=ScanParams(dpi=4000, depth=16, capture_ir=False, frame_offset_mm=dialog.frame_offset()),
            output_folder="/tmp",
            filename_pattern='{{ date }}_{{ "%03d" % seq }}',
            output_format="TIFF",
            frames=(1, 2, 3, 4, 5),
            frame_offset_modifier_mm=dialog.frame_offset_modifier(),
            frame_offsets=dialog.frame_offsets(),
        )
    )

    assert scanned == pytest.approx([1.0, 1.2, 0.7, 1.6, 1.8])
    assert scanned == pytest.approx(previewed)


def test_a_feeder_names_the_frame_it_cannot_move_that_far() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(6), initial_offset=0.5)

    _nudge(dialog, 2, -2.0)  # drives frame 2 below the transport's floor

    assert dialog._offset_for_frame(2) == 0.0  # the feeder cannot back up
    assert "cannot move frame 2 that far" in dialog.warning.text()


def test_accepting_without_detecting_keeps_the_saved_corrections() -> None:
    """A measured strip opens with no tiles, and must not erase what was saved for them."""
    dialog = StripPreviewDialog(_FakeController(), _discovery_device(), initial_frame_offsets={3: -0.7})

    assert dialog._tiles == {}
    assert dialog.frame_offsets() == {3: -0.7}


def test_a_tile_the_operator_reset_drops_its_saved_correction() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(4), initial_frame_offsets={2: 0.5, 3: -0.4})

    _nudge(dialog, 2, 0.0)  # deliberately cleared, with the tile in view

    assert dialog.frame_offsets() == {3: -0.4}


def test_a_detected_strip_overrides_the_saved_correction() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(4), initial_frame_offsets={2: 0.5})

    _nudge(dialog, 2, -0.9)

    assert dialog.frame_offsets() == {2: -0.9}


def test_a_tile_with_its_own_offset_is_marked() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(4), initial_frame_offsets={3: 1.5})
    moved, still = dialog._tiles[3], dialog._tiles[2]

    assert not moved.offset_value.isHidden() and moved.offset_value.text() == "+1.5 mm"
    assert still.offset_value.isHidden()


def test_resetting_a_tile_offset_clears_its_marks() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(4), initial_frame_offsets={3: 1.5})
    tile = dialog._tiles[3]

    dialog._select(3)
    _double_click(dialog.frame_offset_slider.slider)

    assert dialog.frame_offsets() == {}
    assert tile.offset_value.isHidden()


# ── finding the frames as the dialog opens ────────────────────────────────


def test_a_measured_strip_finds_its_frames_as_it_opens() -> None:
    """Every per-frame control lives on a tile, so an empty dialog offers nothing to adjust."""
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    assert controller.preview_reqs == []  # nothing before it is on screen

    dialog.show()

    assert len(controller.preview_reqs) == 1


def test_it_only_finds_them_once_however_often_the_dialog_is_shown() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())

    dialog.show()
    dialog.hide()
    dialog.show()

    assert len(controller.preview_reqs) == 1


def test_a_feeder_is_left_alone_because_previewing_it_costs_a_pass_per_frame() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(6))

    dialog.show()

    assert controller.preview_reqs == []


def test_the_offset_sliders_reach_a_boundary_several_millimetres_out() -> None:
    """A measured boundary can sit several millimetres off the picture."""
    dialog = StripPreviewDialog(_FakeController(), _discovery_device())
    ctl = _FakeController()
    grown = StripPreviewDialog(ctl, _device(3))

    assert dialog.offset_slider.spin.minimum() == -36.0 and dialog.offset_slider.spin.maximum() == 36.0  # one 36 mm pitch
    # A feeder cannot back up, and its forward reach is unchanged.
    assert grown.offset_slider.spin.minimum() == 0 and grown.offset_slider.spin.maximum() == 10.0
    _nudge(grown, 1, 8.5)
    assert grown.frame_offsets() == {1: 8.5}


# ── re-cutting a nudged frame out of the strip pass ────────────────────────


def _measured(controller, slots=(1, 2, 3), **kwargs):
    """A dialog over a measured strip with its tiles already cut at offset 0."""
    dialog = StripPreviewDialog(controller, _discovery_device(), **kwargs)
    controller.deliver_all(slots)
    controller.preview_reqs.clear()
    return dialog


def _dispose(dialog) -> None:
    """Close and destroy a dialog: a timer left armed on a collected one crashes teardown."""
    dialog.done(0)
    dialog.deleteLater()
    QApplication.processEvents()
    # Outside an event loop, processEvents() leaves a deleteLater() waiting.
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_a_moved_frame_offset_re_cuts_that_frame_alone() -> None:
    controller = _FakeController()
    dialog = _measured(controller)

    _nudge(dialog, 2, 1.5)
    dialog._recut_moved_tiles()
    _dispose(dialog)

    assert [r.slots for r in controller.preview_reqs] == [(2,)]
    assert controller.preview_reqs[0].offsets[2] == pytest.approx(1.5 / 36.0, abs=1e-4)


def test_the_global_offset_re_cuts_every_tile() -> None:
    controller = _FakeController()
    dialog = _measured(controller)

    _set(dialog.offset_slider, 2.0)
    dialog._recut_moved_tiles()
    _dispose(dialog)

    assert [r.slots for r in controller.preview_reqs] == [(1, 2, 3)]


def test_an_offset_the_tiles_were_already_cut_at_re_cuts_nothing() -> None:
    controller = _FakeController()
    dialog = _measured(controller)

    dialog._recut_moved_tiles()
    _dispose(dialog)

    assert controller.preview_reqs == []


def test_a_tile_with_a_cut_follows_the_slider_without_the_worker() -> None:
    controller = _FakeController()
    dialog = _measured(controller)
    cuts: list[float] = []

    def cut(offset: float) -> RollPreview:
        cuts.append(offset)
        return RollPreview(slot=2, rgb=_rgb(), offset=offset, cut=cut)

    dialog._tiles[2].cut = cut
    _nudge(dialog, 2, 1.5)
    armed = dialog._recut.isActive()
    shown = dialog._tiles[2].previewed_offset
    _dispose(dialog)

    assert cuts == [pytest.approx(1.5 / 36.0, abs=1e-4)]
    assert shown == pytest.approx(cuts[0])
    assert not armed and controller.preview_reqs == []


def test_moving_an_offset_arms_the_re_cut() -> None:
    controller = _FakeController()
    dialog = _measured(controller)

    _nudge(dialog, 1, 0.4)
    assert dialog._recut.isActive()
    dialog.reject()
    assert not dialog._recut.isActive()  # closing takes the pending re-cut with it


def test_a_feeder_never_re_cuts_its_tiles() -> None:
    """Only a measured strip has the pass in memory; a feeder would have to scan again."""
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))
    controller.deliver_all((1, 2, 3))
    controller.preview_reqs.clear()

    _nudge(dialog, 1, 0.6)
    armed = dialog._recut.isActive()
    _dispose(dialog)

    assert not armed


def test_a_re_cut_does_not_report_the_strip_as_freshly_detected() -> None:
    controller = _FakeController()
    dialog = _measured(controller)

    _nudge(dialog, 3, -0.9)
    dialog._recut_moved_tiles()
    assert dialog.status_strip.message().startswith("Re-cutting")
    controller.deliver_all((3,))
    assert dialog.status_strip.message() == ""


def test_a_stopped_detection_does_not_erase_the_saved_framing() -> None:
    """Accepting before any tile exists must keep what a previous pass set, not wipe it."""
    controller = _FakeController()
    dialog = StripPreviewDialog(
        controller,
        _discovery_device(),
        initial_windows={2: (0.1, 0.1, 0.9, 0.9)},
        initial_selected=(2, 3),
        initial_frame_offsets={2: 0.4},
    )
    assert dialog._tiles == {}

    windows, selected, offsets = dialog.frame_windows(), dialog.selected_frames(), dialog.frame_offsets()
    _dispose(dialog)

    assert windows == {2: (0.1, 0.1, 0.9, 0.9)}
    assert selected == (2, 3)
    assert offsets == {2: 0.4}


def test_clearing_a_crop_on_a_tile_drops_the_saved_one() -> None:
    controller = _FakeController()
    dialog = _measured(controller, initial_windows={2: (0.1, 0.1, 0.9, 0.9)})
    assert dialog.frame_windows()[2] == pytest.approx((0.1, 0.1, 0.9, 0.9))

    dialog._tiles[2].label.clear_window()
    windows = dialog.frame_windows()
    _dispose(dialog)

    assert windows == {}


def test_the_eye_shows_only_where_previewing_one_frame_scans_it_again() -> None:
    import dataclasses

    scanned = _device(3)
    cut = dataclasses.replace(scanned, capabilities=dataclasses.replace(scanned.capabilities, strip_pass=True))

    assert not StripPreviewDialog(_FakeController(), scanned).preview_frame_btn.isHidden()
    assert StripPreviewDialog(_FakeController(), cut).preview_frame_btn.isHidden()


def test_the_unit_returning_the_strip_drops_its_frame_state_and_measures_it_again() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(
        controller,
        _discovery_device(),
        initial_selected=(2,),
        initial_windows={1: (0.1, 0.1, 0.9, 0.9)},
        initial_frame_offsets={2: 0.4, 7: -0.3},
        initial_offset=1.5,
    )
    dialog._on_preview_all()
    controller.deliver_all((1, 2, 3))
    assert dialog.selected_frames() == (2,) and dialog.frame_offsets() == {2: 0.4, 7: -0.3}

    dialog._on_preview_all()
    controller.scan_error.emit("returned")
    controller.scan_strip_returned.emit(True)

    assert dialog._tiles == {}
    assert dialog.selected_frames() == ()
    assert dialog.frame_windows() == {}
    assert dialog.frame_offsets() == {}
    assert dialog.frame_offset() == 1.5
    assert len(controller.preview_reqs) == 3  # measured again
    assert "long enough to return the strip" in dialog.status_strip.message()


def test_a_returned_strip_not_back_in_waits_for_detect_frames() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device(), initial_selected=(1, 2, 3), initial_frame_offsets={2: 0.4})
    dialog._on_preview_all()
    controller.deliver_all((1, 2, 3, 4, 5, 6))
    dialog._on_preview_all()
    controller.scan_error.emit("returned")

    controller.scan_strip_returned.emit(False)

    assert dialog._tiles == {}
    assert (dialog.selected_frames(), dialog.frame_offsets()) == ((), {})
    assert len(controller.preview_reqs) == 2  # no retry while the strip is out
    assert "Insert it again" in dialog.status_strip.message()
    assert not dialog._empty_hint.isHidden() and "Insert the strip" in dialog._empty_hint.text()

    dialog._on_preview_all()  # Detect frames once it is back in
    controller.deliver_all((1, 2, 3, 4, 5))

    assert dialog.selected_frames() == (1, 2, 3, 4, 5)


def test_a_measured_strip_is_asked_for_a_half_frame_rolls_worth() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    dialog._on_preview_all()
    assert set(range(1, 81)) <= set(controller.preview_reqs[0].slots)


# ── the current frame ─────────────────────────────────────────────────────


def _click(widget) -> None:
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton)


def test_a_click_on_a_tile_opens_that_frame_and_makes_no_crop() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3), initial_frame_offsets={2: -0.8}, initial_selected=(1, 3))
    dialog._on_preview_all()
    controller.deliver_all((1, 2, 3))
    assert dialog.frame_title.text() == "FRAME 1"

    _click(dialog._tiles[2])

    assert dialog.frame_title.text() == "FRAME 2"
    assert dialog.frame_offset_slider.value() == -0.8
    assert dialog.frame_toggle.isChecked() is False
    assert dialog.frame_view.has_frame()
    assert dialog.frame_windows() == {}
    assert not dialog._touched


def test_a_crop_on_the_large_picture_belongs_to_the_current_frame() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))
    dialog._on_preview_all()
    controller.deliver_all((1, 2, 3))
    dialog._select(2)
    assert not dialog.clear_crop_btn.isEnabled()

    QTest.keyClick(dialog.frame_view, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
    assert list(dialog.frame_windows()) == [2]
    assert dialog._tiles[2].label.scan_rect() == pytest.approx((0.0, 0.0, 0.99, 1.0))

    dialog._select(3)
    assert dialog.frame_view.scan_rect() is None
    dialog._select(2)
    dialog.clear_crop_btn.click()
    assert dialog.frame_windows() == {}


def test_the_frame_toggle_and_the_tile_toggle_are_one_choice() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3))
    dialog._select(2)

    dialog.frame_toggle.click()
    assert dialog.selected_frames() == (1, 3)
    dialog._tiles[2].toggle.click()
    assert dialog.frame_toggle.isChecked() and dialog.selected_frames() == (1, 2, 3)

    dialog._tiles[3].toggle.click()  # another frame leaves the card alone
    assert dialog.frame_toggle.isChecked() and dialog.frame_title.text() == "FRAME 2"


def test_an_offset_still_in_hand_stays_with_its_own_frame() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3))
    dialog.show()
    dialog.frame_offset_slider.spin.setFocus()
    dialog.frame_offset_slider.spin.setValue(1.5)  # typed; the slider has not reported it yet

    _click(dialog._tiles[2])

    assert dialog.frame_offsets() == {1: 1.5}
    assert dialog.frame_offset_slider.value() == 0.0


def test_enter_takes_a_typed_offset_and_does_not_scan() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))
    dialog.show()
    dialog.activateWindow()
    dialog._on_preview_all()
    controller.deliver_all((1, 2, 3))
    spin = dialog.frame_offset_slider.spin
    spin.setFocus()
    spin.setValue(1.5)

    QTest.keyClick(spin, Qt.Key.Key_Return)

    assert dialog.isVisible() and not dialog.scan_requested()
    assert dialog.frame_offsets() == {1: 1.5}


def test_the_arrow_buttons_and_keys_walk_the_strip() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(6))
    assert (dialog.prev_btn.isEnabled(), dialog.next_btn.isEnabled()) == (False, True)

    dialog.next_btn.click()
    assert dialog._current == 2
    QTest.keyClick(dialog._scroll, Qt.Key.Key_Down)
    assert dialog._current == 2 + dialog._cols
    QTest.keyClick(dialog._scroll, Qt.Key.Key_Space)
    assert dialog._current not in dialog.selected_frames()

    dialog._select(6)
    QTest.keyClick(dialog._scroll, Qt.Key.Key_Right)  # nothing after the last frame
    assert dialog._current == 6
    assert (dialog.prev_btn.isEnabled(), dialog.next_btn.isEnabled()) == (True, False)


def test_the_frame_card_waits_for_the_first_frame() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device())
    assert not dialog.frame_card.isEnabled()

    dialog._on_preview_all()
    controller.deliver_all((1, 2))

    assert dialog.frame_card.isEnabled() and dialog.frame_title.text() == "FRAME 1"


def test_every_control_has_a_name_for_a_screen_reader() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(2))

    sliders = (dialog.offset_slider, dialog.drift_slider, dialog.frame_offset_slider)
    named = [w for s in sliders for w in (s.slider, s.spin)]
    named += [dialog.frame_view, dialog.size_slider, dialog._scroll, dialog._tiles[1].toggle]
    assert all(w.accessibleName() for w in named)
    assert dialog.frame_offset_slider.slider.accessibleName() != dialog.offset_slider.slider.accessibleName()


# ── leaving ───────────────────────────────────────────────────────────────


def test_escape_stops_a_running_preview_before_it_closes_the_dialog() -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _device(3))
    dialog.show()
    dialog._on_preview_all()

    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    assert controller.cancels == 1 and dialog.isVisible()

    controller.scan_cancelled.emit()
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    assert not dialog.isVisible()


def test_a_second_escape_leaves_a_transport_that_does_not_answer() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3))
    dialog.show()
    dialog._on_preview_all()

    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    QTest.keyClick(dialog, Qt.Key.Key_Escape)

    assert not dialog.isVisible()


@pytest.mark.parametrize("leave", ["cancel_btn", "close"])
def test_changes_are_not_lost_without_a_question(_answers, leave) -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(3))
    dialog.show()
    _nudge(dialog, 2, 0.5)
    go = dialog.cancel_btn.click if leave == "cancel_btn" else dialog.close

    _answers["answer"] = False
    go()
    assert dialog.isVisible() and _answers["count"] == 1
    dialog._on_preview_all()  # still listens to the transport
    dialog._controller.deliver_all((1,))
    assert dialog._tiles[1].label.has_frame()

    _answers["answer"] = True
    go()
    assert not dialog.isVisible() and _answers["count"] == 2


def test_nothing_is_asked_when_nothing_changed(_answers) -> None:
    controller = _FakeController()
    dialog = StripPreviewDialog(controller, _discovery_device(), initial_offset=1.5, initial_windows={1: (0.1, 0.1, 0.9, 0.9)})
    dialog.show()
    controller.deliver_all((1, 2, 3))
    dialog._select(3)
    dialog.size_slider.setValue(200)

    dialog.cancel_btn.click()

    assert not dialog.isVisible() and _answers["count"] == 0


def test_a_roll_opens_with_four_columns() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(36))
    dialog.show()

    assert dialog._cols == 4


def test_a_frame_that_is_off_is_not_warned_about() -> None:
    dialog = StripPreviewDialog(_FakeController(), _pitch_device(3), initial_offset=5.5)
    assert "frames 1-3" in dialog.warning.text()

    dialog._tiles[2].toggle.setChecked(False)
    assert "frames 1, 3" in dialog.warning.text()
    dialog.select_none_btn.click()
    assert dialog.warning.text() == ""


def test_the_smallest_tiles_keep_the_frame_number_and_its_offset_readable() -> None:
    dialog = StripPreviewDialog(_FakeController(), _device(12), initial_frame_offsets={12: -0.5})
    dialog.size_slider.setValue(dialog.size_slider.minimum())
    dialog.show()
    QApplication.processEvents()

    tile = dialog._tiles[12]
    assert tile.toggle.width() >= tile.toggle.sizeHint().width()
    assert tile.offset_value.width() >= tile.offset_value.sizeHint().width()
    assert dialog._scroll.widget().width() <= dialog._scroll.viewport().width()
    _dispose(dialog)
