from dataclasses import replace
from unittest.mock import MagicMock

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QDialog

from negpy.desktop.session import AppState
from negpy.desktop.view.sidebar.retouch import RetouchSidebar
from negpy.features.retouch.models import RetouchConfig


def _sidebar():
    controller = MagicMock()
    controller.state = AppState()
    return controller, RetouchSidebar(controller)


def test_retouch_sidebar_builds_all_sections(qapp):
    _, sb = _sidebar()
    for name in ("auto_dust_btn", "pick_dust_btn", "pick_scratch_btn", "ir_dust_btn", "overlay_btn"):
        assert getattr(sb, name) is not None


def test_right_click_toggle_sits_beside_optical_removal(qapp):
    _, sb = _sidebar()
    row = next(
        lay
        for i in range(sb.layout.count())
        if (lay := sb.layout.itemAt(i).layout()) is not None and any(lay.itemAt(j).widget() is sb.auto_dust_btn for j in range(lay.count()))
    )
    assert [row.itemAt(j).widget() for j in range(row.count())] == [sb.auto_dust_btn, sb.right_click_btn]
    assert sb.right_click_btn.isCheckable() and sb.right_click_btn.text() == "", "an icon-only toggle"


def test_right_click_toggle_reads_the_session_setting(qapp):
    controller, sb = _sidebar()
    controller.state.right_click_excludes = True
    sb.sync_ui()
    assert sb.right_click_btn.isChecked()

    controller.state.right_click_excludes = False
    sb.sync_ui()
    assert not sb.right_click_btn.isChecked()


def test_ir_tooltip_restores_after_ir_loads(qapp):
    """The stale 'No IR channel' tooltip must clear once a scan with IR loads
    (the bug: re-enabling read back the overwritten tooltip)."""
    controller, sb = _sidebar()
    controller.state.has_ir = False
    sb.sync_ui()
    assert sb.ir_dust_btn.toolTip() == "No IR channel in this scan"

    controller.state.has_ir = True
    sb.sync_ui()
    assert "infrared channel" in sb.ir_dust_btn.toolTip()


def test_ir_degenerate_shows_hint(qapp):
    controller, sb = _sidebar()
    controller.state.has_ir = True
    controller.state.ir_degenerate = True
    sb.sync_ui()
    assert "Kodachrome" in sb.ir_dust_btn.toolTip()


def test_ir_buttons_unchecked_without_ir(qapp):
    """No IR plane → IR toggles show off (and disabled), never checked-but-greyed;
    the real state returns when an IR file loads again."""
    controller, sb = _sidebar()
    controller.state.config = replace(
        controller.state.config,
        retouch=RetouchConfig(ir_dust_remove=True, ir_attenuation=True),
    )
    controller.state.has_ir = False
    sb.sync_ui()
    assert not sb.ir_dust_btn.isChecked()
    assert sb.ir_dust_btn.isHidden() and sb.ir_rail.isHidden()

    controller.state.has_ir = True
    sb.sync_ui()
    assert sb.ir_dust_btn.isChecked()
    assert not sb.ir_dust_btn.isHidden() and not sb.ir_rail.isHidden()


def test_manual_heal_count_label(qapp):
    controller, sb = _sidebar()
    controller.state.config = replace(
        controller.state.config,
        retouch=RetouchConfig(manual_heal_strokes=[([[0.5, 0.5]], 5.0, 0.0, 0.0)]),
    )
    sb.sync_ui()
    assert sb.heals_subheader.text() == "MANUAL HEAL · 1"


def test_brush_size_shows_while_optical_removal_is_on(qapp):
    """The exclusion band is painted with no tool active, so the slider it reads has to show
    there. Line Sensitivity waits for the Line tool."""
    controller, sb = _sidebar()
    cfg = controller.state.config

    controller.state.config = replace(cfg, retouch=replace(cfg.retouch, dust_remove=False))
    sb.sync_ui()
    assert sb.manual_size_slider.isHidden(), "no tool and no detector, so nothing sizes a brush"
    assert sb.optical_rail.isHidden()

    controller.state.config = replace(cfg, retouch=replace(cfg.retouch, dust_remove=True))
    sb.sync_ui()
    assert not sb.manual_size_slider.isHidden() and not sb.optical_rail.isHidden()
    assert sb.line_threshold_slider.isHidden()


def test_a_tool_shows_its_rail_while_armed(qapp):
    _controller, sb = _sidebar()
    sb.pick_line_btn.setChecked(True)
    assert not sb.line_threshold_slider.isHidden()
    sb.pick_line_btn.setChecked(False)
    sb.clone_btn.setChecked(True)
    assert not sb.clone_rail.isHidden() and not sb.manual_size_slider.isHidden()


def test_brush_size_spans_the_shared_range(qapp):
    """One range for the slider, the canvas wheel and the pinch, so none can leave the
    others' bounds."""
    from negpy.features.retouch.models import HEAL_SIZE_MAX, HEAL_SIZE_MIN

    _, sb = _sidebar()
    sb.manual_size_slider.setValue(HEAL_SIZE_MAX + 40.0)
    assert sb.manual_size_slider.value() == HEAL_SIZE_MAX
    sb.manual_size_slider.setValue(HEAL_SIZE_MIN - 40.0)
    assert sb.manual_size_slider.value() == HEAL_SIZE_MIN


def test_overlay_choice_sets_the_mode_and_ir_needs_an_ir_plane(qapp):
    controller, sb = _sidebar()
    controller.state.has_ir = False
    sb.sync_ui()
    assert not sb.overlay_btn.is_choice_enabled(2)

    sb.overlay_btn.setCurrentIndex(1)
    controller.set_dust_overlay.assert_called_once_with("marked")

    controller.state.dust_overlay_mode = "ir"
    sb.sync_ui()
    assert sb.overlay_btn.currentIndex() == 0, "an IR overlay with no IR plane draws nothing"


def test_undo_and_clear_sit_on_the_manual_heal_header(qapp):
    _, sb = _sidebar()
    row = next(
        lay
        for i in range(sb.layout.count())
        if (lay := sb.layout.itemAt(i).layout()) is not None
        and any(lay.itemAt(j).widget() is sb.heals_subheader for j in range(lay.count()))
    )
    assert [row.itemAt(j).widget() for j in range(row.count())] == [sb.heals_subheader, sb.undo_btn, sb.clear_btn]


def test_removal_toggles_share_a_left_aligned_label_column(qapp):
    _, sb = _sidebar()
    for btn in (sb.auto_dust_btn, sb.ir_dust_btn):
        assert "text-align: left" in btn.styleSheet()


def test_detection_sliders_persist_on_commit(qapp):
    controller, sb = _sidebar()
    for slider, field in (
        (sb.threshold_slider, "dust_threshold"),
        (sb.hair_threshold_slider, "dust_hair_threshold"),
        (sb.auto_size_slider, "dust_size"),
        (sb.line_threshold_slider, "scratch_threshold"),
        (sb.ir_threshold_slider, "ir_threshold"),
    ):
        controller.apply_config.reset_mock()
        slider.valueCommitted.emit(3.0)
        config = controller.apply_config.call_args.args[0]
        assert getattr(config.retouch, field) == 3
        assert controller.apply_config.call_args.kwargs["persist"] is True, field


def test_brush_and_clone_sliders_persist_once_per_drag(qapp):
    controller, sb = _sidebar()
    update = controller.session.update_config
    for slider in (sb.manual_size_slider, sb.clone_strength_slider, sb.clone_feather_slider):
        update.reset_mock()
        slider.valueChanged.emit(30.0)
        assert update.call_args.kwargs["persist"] is False
        slider.valueCommitted.emit(30.0)
        assert update.call_args.kwargs["persist"] is True


def test_clone_sliders_follow_a_drag(qapp):
    _, sb = _sidebar()
    sb.resize(400, 900)
    sb.show()
    sb.clone_btn.setChecked(True)
    qapp.processEvents()
    for slider in (sb.clone_strength_slider, sb.clone_feather_slider):
        track = slider.slider
        y = track.height() // 2
        QTest.mousePress(track, Qt.MouseButton.LeftButton, pos=QPoint(2, y))
        QTest.mouseMove(track, QPoint(track.width() - 2, y))
        QTest.mouseRelease(track, Qt.MouseButton.LeftButton, pos=QPoint(track.width() - 2, y))
        assert slider.value() == 100.0, slider.label.text()


def _ai_sidebar(monkeypatch, *, ready=True, percent=None, searched=False, marks=None):
    monkeypatch.setattr("negpy.desktop.view.sidebar.retouch.dust_model.model_ready", lambda: ready)
    controller, sb = _sidebar()
    controller.dust_search_percent.return_value = percent
    controller.dust_searched.return_value = searched
    controller.state.last_metrics["ai_dust_marks"] = marks
    config = controller.state.config
    controller.state.config = replace(config, retouch=RetouchConfig(dust_remove=True, dust_detector="ai"))
    sb.sync_ui()
    return controller, sb


def test_each_detector_shows_its_own_controls(qapp, monkeypatch):
    controller, sb = _ai_sidebar(monkeypatch)
    standard = (sb.threshold_slider, sb.hair_threshold_slider, sb.auto_size_slider)
    ai = (sb.find_dust_btn, sb.ai_threshold_slider, sb.ai_hint)
    assert all(w.isHidden() for w in standard) and not any(w.isHidden() for w in ai)

    controller.state.config = replace(controller.state.config, retouch=RetouchConfig(dust_remove=True))
    sb.sync_ui()
    assert not any(w.isHidden() for w in standard) and all(w.isHidden() for w in ai)


def test_the_ai_hint_and_button_follow_the_search(qapp, monkeypatch):
    for state, hint, button, enabled in (
        ({"ready": False}, "not on this computer", "Find Dust", True),
        ({}, "Click Find Dust", "Find Dust", True),
        ({"percent": 40}, "40%", "Cancel", True),
        ({"searched": True, "marks": 12}, "12", "Find Dust", False),
        ({"searched": True, "marks": 0}, "No dust found", "Find Dust", False),
    ):
        _, sb = _ai_sidebar(monkeypatch, **state)
        assert hint in sb.ai_hint.text()
        assert button in sb.find_dust_btn.text()
        assert sb.find_dust_btn.isEnabled() is enabled, state


def _download(monkeypatch, result):
    dialog = MagicMock()
    dialog.return_value.exec.return_value = result
    monkeypatch.setattr("negpy.desktop.view.sidebar.retouch.dust_download_dialog", dialog)
    return dialog


def test_ai_without_the_model_asks_for_the_download_and_cancel_keeps_standard(qapp, monkeypatch):
    monkeypatch.setattr("negpy.desktop.view.sidebar.retouch.dust_model.model_ready", lambda: False)
    controller, sb = _sidebar()
    dialog = _download(monkeypatch, QDialog.DialogCode.Rejected)

    sb.detector_btn.setCurrentIndex(1)

    dialog.return_value.exec.assert_called_once_with()
    assert sb.detector_btn.currentData() == "standard"
    controller.apply_config.assert_not_called()


def test_ai_is_chosen_once_the_model_is_downloaded(qapp, monkeypatch):
    monkeypatch.setattr("negpy.desktop.view.sidebar.retouch.dust_model.model_ready", lambda: False)
    controller, sb = _sidebar()
    _download(monkeypatch, QDialog.DialogCode.Accepted)

    sb.detector_btn.setCurrentIndex(1)

    assert controller.apply_config.call_args.args[0].retouch.dust_detector == "ai"
    assert controller.apply_config.call_args.kwargs["persist"] is True
    controller.find_dust.assert_not_called()


def test_opening_a_frame_never_opens_the_download(qapp, monkeypatch):
    dialog = _download(monkeypatch, QDialog.DialogCode.Rejected)

    _ai_sidebar(monkeypatch, ready=False)

    dialog.assert_not_called()


def test_find_dust_starts_and_cancels_the_search(qapp, monkeypatch):
    controller, sb = _ai_sidebar(monkeypatch)
    sb.find_dust_btn.click()
    controller.find_dust.assert_called_once_with()

    controller, sb = _ai_sidebar(monkeypatch, percent=10)
    sb.find_dust_btn.click()
    controller.cancel_find_dust.assert_called_once_with()
    controller.find_dust.assert_not_called()


def test_the_shortcut_turns_on_ai_removal_and_starts(qapp, monkeypatch):
    monkeypatch.setattr("negpy.desktop.view.sidebar.retouch.dust_model.model_ready", lambda: True)
    controller, sb = _sidebar()
    controller.dust_search_percent.return_value = None
    controller.dust_searched.return_value = False
    controller.apply_config.side_effect = lambda config, **_k: setattr(controller.state, "config", config)

    sb.start_find_dust()

    assert controller.state.config.retouch.dust_remove
    assert controller.state.config.retouch.dust_detector == "ai"
    controller.find_dust.assert_called_once_with()


def test_the_ai_threshold_persists_on_commit(qapp, monkeypatch):
    controller, sb = _ai_sidebar(monkeypatch)
    sb.ai_threshold_slider.valueCommitted.emit(0.7)
    assert controller.apply_config.call_args.args[0].retouch.dust_ai_threshold == 0.7
