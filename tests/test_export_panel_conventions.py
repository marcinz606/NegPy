from dataclasses import replace

from conftest import FakeController, FakeRepo
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QCheckBox, QPushButton

from negpy.desktop.view.sidebar.export import ExportSidebar
from negpy.features.hdr.models import HdrConfig
from negpy.features.stitch.models import StitchConfig


def _sidebar() -> ExportSidebar:
    return ExportSidebar(FakeController(repo=FakeRepo()))


def test_booleans_are_toggle_buttons():
    assert _sidebar().findChildren(QCheckBox) == []


def test_export_is_the_one_primary_action():
    sidebar = _sidebar()
    primary = [b for b in sidebar.findChildren(QPushButton) if b.property("primary")]
    assert primary == [sidebar.export_main_btn]


def test_soft_proof_settings_follow_the_master_toggle():
    sidebar = _sidebar()
    sidebar.soft_proof_btn.setChecked(False)
    sidebar.state.soft_proof_enabled = False
    sidebar._sync_proof_controls()
    assert not sidebar.proof_gamut_btn.isEnabled()
    assert not sidebar.proof_profile_combo.isEnabled()


def test_sync_keeps_a_pending_form_edit():
    sidebar = _sidebar()
    sidebar.form.mode_btn.setCurrentIndex(2)
    assert sidebar.update_timer.isActive()
    sidebar.sync_ui()
    assert sidebar.form.mode_btn.currentIndex() == 2


def _export_spaces_saved(sidebar) -> list:
    """The color space of each config the panel hands to the controller, which adopts it."""
    saved = []

    def adopt(config, **_kwargs):
        sidebar.state.config = config
        saved.append(config.export.export_color_space)

    sidebar.controller.apply_config.side_effect = adopt
    return saved


def test_a_picked_export_profile_is_saved_immediately():
    sidebar = _sidebar()
    sidebar.sync_ui()
    saved = _export_spaces_saved(sidebar)
    combo = sidebar.form.export_profile_combo
    before = combo.currentData()
    right_arrow = QPointF(combo.width() - 2, combo.height() / 2).toPoint()
    QTest.mouseClick(combo, Qt.MouseButton.LeftButton, pos=right_arrow)
    assert combo.currentData() != before
    assert saved == [combo.currentData()]
    assert not sidebar.update_timer.isActive()


def test_a_picked_input_profile_is_saved_immediately():
    sidebar = _sidebar()
    sidebar.sync_ui()
    saved = _export_spaces_saved(sidebar)
    combo = sidebar.form.input_combo
    combo.addItem("scanner", "/scanner.icc")
    QTest.keyClick(combo, Qt.Key.Key_End)
    assert sidebar.state.icc_input_path == "/scanner.icc"
    assert len(saved) == 1
    assert not sidebar.update_timer.isActive()


def test_picking_the_profile_already_set_saves_nothing():
    sidebar = _sidebar()
    sidebar.sync_ui()
    saved = _export_spaces_saved(sidebar)
    combo = sidebar.form.export_profile_combo
    combo.activated.emit(combo.currentIndex())
    assert saved == []


def test_a_typed_file_name_still_waits_for_the_pause():
    sidebar = _sidebar()
    sidebar.sync_ui()
    saved = _export_spaces_saved(sidebar)
    QTest.keyClicks(sidebar.form.filename_edit, "scan")
    assert saved == []
    assert sidebar.update_timer.isActive()


def test_a_picked_profile_saves_the_name_typed_just_before():
    sidebar = _sidebar()
    sidebar.sync_ui()
    saved = _export_spaces_saved(sidebar)
    sidebar.form.filename_edit.setText("scan")
    QTest.keyClick(sidebar.form.export_profile_combo, Qt.Key.Key_Down)
    assert len(saved) == 1
    assert sidebar.state.config.export.filename_pattern == "scan"
    assert sidebar.form.filename_edit.text() == "scan"


def test_preview_export_size_drives_the_view_and_unlights_when_refused():
    sidebar = _sidebar()
    toggle = sidebar.controller.toggle_export_size_view

    def accept(force):
        sidebar.state.export_size_view = force

    toggle.side_effect = accept
    sidebar.export_size_btn.click()
    toggle.assert_called_once_with(force=True)
    assert sidebar.export_size_btn.isChecked()

    # No frame open: the controller refuses and signals nothing.
    sidebar.state.export_size_view = False
    toggle.side_effect = None
    sidebar.export_size_btn.setChecked(False)
    sidebar.export_size_btn.click()
    assert not sidebar.export_size_btn.isChecked()


def test_preview_export_size_follows_the_print_menu():
    sidebar = _sidebar()
    sidebar._on_export_size_view_changed(True)
    assert sidebar.export_size_btn.isChecked()
    sidebar.controller.toggle_export_size_view.assert_not_called()


def test_preview_export_size_sits_above_paper_ratio():
    sidebar = _sidebar()
    box = sidebar.form._size_box
    row = box.itemAt(box.indexOf(sidebar.form._ratio_row_widget) - 1).layout()
    assert row is not None and row.indexOf(sidebar.export_size_btn) >= 0


def test_flat_analyze_grays_without_a_roll_and_says_why(qapp):
    sidebar = _sidebar()
    sidebar.intent_btn.setCurrentIndex(1)
    for roll_id, enabled, text in (
        (None, False, "Open or save a roll to use Roll Analysis."),
        ("roll-1", True, "For consistent masters across a roll, lock one baseline for every frame."),
    ):
        sidebar.controller.state.active_roll_id = roll_id
        sidebar._sync_flat_roll_warning()
        assert sidebar.flat_bake_btn.isEnabled() is enabled
        assert sidebar.flat_roll_warning.text() == text


def test_a_composite_offers_no_infrared_correction_in_linear_output():
    sidebar = _sidebar()
    config = sidebar.state.config
    sidebar.state.has_ir = True
    sidebar._refresh_linear_expansion_combo()
    assert not sidebar.linear_ice_btn.isHidden()
    hdr = HdrConfig(hdr_enabled=True, hdr_paths=("b.ARW",), hdr_ratios=(1.0, 0.5))
    for composite in (replace(config, stitch=StitchConfig(stitch_enabled=True, stitch_paths=("b.ARW",))), replace(config, hdr=hdr)):
        sidebar.state.config = composite
        sidebar._refresh_linear_expansion_combo()
        assert sidebar.linear_ice_btn.isHidden()
