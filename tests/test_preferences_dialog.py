import itertools
import unittest
from unittest.mock import MagicMock, call, patch

from PyQt6.QtWidgets import QDialog

from negpy.desktop.view.widgets.collapsible import CollapsibleSection
from negpy.desktop.view.widgets.preferences_dialog import NUMBER_ROWS, PreferencesDialog, default_for, row_ceiling, row_recommendation
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.override import Machine
from tests.conftest import FakeController, FakeRepo

_MODULE = "negpy.desktop.view.widgets.preferences_dialog"


def _dlg(pinned=None, **settings) -> PreferencesDialog:
    controller = FakeController(FakeRepo(**settings))
    return PreferencesDialog(controller, None, pinned_keys=pinned or set())


class TestPreferencesDialog(unittest.TestCase):
    def test_every_performance_row_gets_a_spin_box(self):
        dlg = _dlg()
        self.assertEqual(set(dlg._spins), {row.key for row in NUMBER_ROWS})

    def test_each_control_sits_in_the_card_of_its_subject(self):
        dlg = _dlg()
        cards = {card.toggle_button.accessibleName(): card for card in dlg.findChildren(CollapsibleSection)}
        self.assertEqual(list(cards), ["Interface", "Canvas & Film Strip", "Frames & Edits", "Performance", "ML Models"])
        for title, controls in {
            "Interface": (dlg.language_combo, dlg.vision_combo, dlg.shortcut_hints_box, dlg.analysis_below_box),
            "Canvas & Film Strip": (dlg.canvas_combo, dlg.strip_scrollbar_box, dlg.sticky_zoom_box),
            "Frames & Edits": (dlg.sticky_settings_box, dlg.auto_thumbnails_box),
            "Performance": (dlg.gpu_box, dlg.low_vram_tiling_box, *dlg._spins.values()),
            "ML Models": (dlg.semantic_box, dlg.auto_orient_box, dlg.auto_wb_box, dlg.orient_model_combo),
        }.items():
            for control in controls:
                self.assertTrue(cards[title].isAncestorOf(control), title)

    def test_ui_scale_is_saved_as_a_fraction(self):
        dlg = _dlg(ui_scale=1.0)
        dlg.scale_combo.setCurrentIndex(0)  # 80%
        self.assertAlmostEqual(dlg.repo.data["ui_scale"], 0.8)

    def test_the_color_scheme_opens_on_the_saved_one_and_waits_for_a_restart(self):
        from negpy.desktop.view.styles.theme import SCHEMES, THEME

        self.assertEqual(_dlg().scheme_combo.currentData(), "dark")
        self.assertEqual(_dlg(ui_color_scheme="gone").scheme_combo.currentData(), "dark")
        dlg = _dlg(ui_color_scheme="gray")
        combo = dlg.scheme_combo
        self.assertEqual([combo.itemData(i) for i in range(combo.count())], list(SCHEMES))
        self.assertEqual(combo.currentText(), "Gray")
        self.assertTrue(dlg._restart_hint.isHidden())
        before = THEME.bg_panel
        combo.setCurrentIndex(combo.findData("dark"))
        self.assertEqual(dlg.repo.data["ui_color_scheme"], "dark")
        self.assertFalse(dlg._restart_hint.isHidden())
        self.assertEqual(THEME.bg_panel, before)

    def test_the_scale_combo_opens_on_the_saved_value(self):
        self.assertEqual(_dlg(ui_scale=1.2).scale_combo.currentText(), "120%")

    def test_every_ui_scale_survives_the_next_start(self):
        from negpy.desktop.main import _saved_ui_scale

        dlg = _dlg()
        for i in range(dlg.scale_combo.count()):
            dlg.scale_combo.setCurrentIndex(i)
            dlg._on_ui_scale_changed(i)
            self.assertAlmostEqual(_saved_ui_scale(dlg.repo), dlg.scale_combo.itemData(i))
        self.assertEqual(dlg.scale_combo.itemData(i), 2.0)

    def test_canvas_background_offers_every_color_darkest_first_and_keeps_saved_indexes(self):
        from negpy.desktop.view.canvas.toolbar import CANVAS_COLORS

        dlg = _dlg()
        combo = dlg.canvas_combo
        self.assertEqual([combo.itemText(i) for i in range(combo.count())], ["Black", "Dark Gray", "Mid Gray", "Light Gray", "White"])
        self.assertEqual(sorted(combo.itemData(i) for i in range(combo.count())), list(range(len(CANVAS_COLORS))))
        self.assertEqual(combo.currentData(), 2, "Mid Gray is the default")
        self.assertEqual(combo.itemData(combo.findText("White")), 3)

    def test_choosing_a_background_sets_that_index(self):
        dlg = _dlg()
        dlg.canvas_combo.setCurrentIndex(dlg.canvas_combo.findData(1))
        dlg.session.set_canvas_bg.assert_called_once_with(1)

    def test_photo_outline_defaults_off_and_goes_through_the_session(self):
        dlg = _dlg()
        self.assertFalse(dlg.canvas_outline_box.isChecked())
        dlg.canvas_outline_box.setChecked(True)
        dlg.session.set_canvas_outline.assert_called_once_with(True)

    def test_film_strip_scrollbar_defaults_on_and_goes_through_the_session(self):
        dlg = _dlg()
        self.assertTrue(dlg.strip_scrollbar_box.isChecked())
        dlg.strip_scrollbar_box.setChecked(False)
        dlg.session.set_film_strip_scrollbar.assert_called_once_with(False)

    def test_analysis_below_defaults_off_and_goes_through_the_session(self):
        dlg = _dlg()
        self.assertFalse(dlg.analysis_below_box.isChecked())
        dlg.analysis_below_box.setChecked(True)
        dlg.session.set_analysis_below.assert_called_once_with(True)

    def test_automatic_thumbnail_updates_default_off_and_go_through_the_session(self):
        dlg = _dlg()
        self.assertFalse(dlg.auto_thumbnails_box.isChecked())
        dlg.auto_thumbnails_box.setChecked(True)
        dlg.session.set_auto_thumbnail_refresh.assert_called_once_with(True)

    def test_automatic_roll_average_defaults_on_and_goes_through_the_session(self):
        dlg = _dlg()
        self.assertTrue(dlg.auto_roll_average_box.isChecked())
        dlg.auto_roll_average_box.setChecked(False)
        dlg.session.set_auto_roll_average.assert_called_once_with(False)

    def test_color_vision_offers_every_palette_and_sets_it(self):
        from negpy.desktop.view.styles.color_vision import PALETTES

        dlg = _dlg()
        self.assertEqual([dlg.vision_combo.itemData(i) for i in range(dlg.vision_combo.count())], [p.key for p in PALETTES])
        dlg.vision_combo.setCurrentIndex(2)
        dlg.session.set_color_vision.assert_called_once_with(PALETTES[2].key)

    def test_view_toggles_go_through_the_session(self):
        dlg = _dlg()
        dlg.sticky_zoom_box.setChecked(not dlg.sticky_zoom_box.isChecked())
        dlg.session.set_sticky_zoom.assert_called_once()

    def test_sticky_settings_box_reflects_state_and_toggles_through_the_session(self):
        dlg = _dlg()
        self.assertTrue(dlg.sticky_settings_box.isChecked())
        self.assertTrue(dlg._persistent_settings_button.isEnabled())

        dlg.sticky_settings_box.setChecked(False)
        dlg.session.set_sticky_settings_enabled.assert_called_once_with(False)
        self.assertFalse(dlg._persistent_settings_button.isEnabled())

    def test_sticky_settings_box_opens_unchecked_when_disabled(self):
        controller = FakeController(FakeRepo())
        controller.session.state.sticky_settings_enabled = False
        dlg = PreferencesDialog(controller, None)
        self.assertFalse(dlg.sticky_settings_box.isChecked())
        self.assertFalse(dlg._persistent_settings_button.isEnabled())

    def test_the_cache_limit_is_shown_in_mb_and_stored_in_bytes(self):
        dlg = _dlg()
        dlg._spins["preview_cache_max_bytes"].setValue(256)
        self.assertEqual(dlg.repo.data["preview_cache_max_bytes"], 256 * 1024 * 1024)

    def test_a_plain_number_row_is_stored_as_it_reads(self):
        dlg = _dlg()
        dlg._spins["render_memo_max_entries"].setValue(12)
        self.assertEqual(dlg.repo.data["render_memo_max_entries"], 12)

    def test_semantic_search_box_reflects_state(self):
        controller = FakeController(FakeRepo())
        controller.session.state.semantic_search_enabled = True
        with patch("negpy.desktop.view.widgets.preferences_dialog.semantic_model.clip_model_ready", return_value=True):
            dlg = PreferencesDialog(controller, None)
        self.assertTrue(dlg.semantic_box.isChecked())

    def test_turning_it_on_with_the_model_ready_skips_the_download_dialog(self):
        with patch("negpy.desktop.view.widgets.preferences_dialog.semantic_model.clip_model_ready", return_value=True):
            dlg = _dlg()
            with patch("negpy.desktop.view.widgets.preferences_dialog.ClipDownloadDialog") as dialog_cls:
                dlg.semantic_box.setChecked(True)
        dialog_cls.assert_not_called()
        dlg.session.set_semantic_search_enabled.assert_called_once_with(True)

    def test_turning_it_on_without_the_model_prompts_a_download(self):
        with patch("negpy.desktop.view.widgets.preferences_dialog.semantic_model.clip_model_ready", return_value=False):
            dlg = _dlg()
            with patch("negpy.desktop.view.widgets.preferences_dialog.ClipDownloadDialog") as dialog_cls:
                dialog_cls.return_value.exec.return_value = QDialog.DialogCode.Accepted
                dlg.semantic_box.setChecked(True)
        dialog_cls.return_value.exec.assert_called_once_with()
        dlg.session.set_semantic_search_enabled.assert_called_once_with(True)

    def test_cancelling_the_download_leaves_the_box_unchecked_and_the_preference_off(self):
        with patch("negpy.desktop.view.widgets.preferences_dialog.semantic_model.clip_model_ready", return_value=False):
            dlg = _dlg()
            with patch("negpy.desktop.view.widgets.preferences_dialog.ClipDownloadDialog") as dialog_cls:
                dialog_cls.return_value.exec.return_value = QDialog.DialogCode.Rejected
                dlg.semantic_box.setChecked(True)
        self.assertFalse(dlg.semantic_box.isChecked())
        dlg.session.set_semantic_search_enabled.assert_not_called()

    def test_each_model_feature_has_its_download_note_right_below_until_the_model_is_here(self):
        for clip_ready, orient_ready, white_ready in itertools.product((False, True), repeat=3):
            with (
                self.subTest(clip=clip_ready, orient=orient_ready, white=white_ready),
                patch(f"{_MODULE}.semantic_model.clip_model_ready", return_value=clip_ready),
                patch(f"{_MODULE}.orient_model_available", return_value=orient_ready),
                patch(f"{_MODULE}.white_model.white_model_ready", return_value=white_ready),
            ):
                dlg = _dlg()
                grid = dlg.semantic_box.parentWidget().layout()
                self.assertIs(dlg.auto_orient_box.parentWidget().layout(), grid)
                for box, ready, size in (
                    (dlg.semantic_box, clip_ready, "150 MB"),
                    (dlg.auto_orient_box, orient_ready, "43 MB"),
                    (dlg.auto_wb_box, white_ready, "579 MB"),
                ):
                    row, column, _, _ = grid.getItemPosition(grid.indexOf(box))
                    below = grid.itemAtPosition(row + 1, column).widget()
                    self.assertEqual(below.isHidden(), ready)
                    self.assertIn(size, below.text())

    def test_auto_orient_asks_for_its_model_and_stays_off_without_it(self):
        for ready, answer, on in (
            (True, None, True),
            (False, QDialog.DialogCode.Accepted, True),
            (False, QDialog.DialogCode.Rejected, False),
        ):
            controller = FakeController(FakeRepo())
            controller.session.state.auto_orient_new = False
            with (
                self.subTest(ready=ready, answer=answer),
                patch(f"{_MODULE}.orient_model_available", return_value=ready),
                patch(f"{_MODULE}.OrientDownloadDialog") as dialog_cls,
            ):
                dialog_cls.return_value.exec.return_value = answer
                dlg = PreferencesDialog(controller, None)
                dlg.auto_orient_box.setChecked(True)
                self.assertEqual(dialog_cls.called, not ready)
                self.assertEqual(dlg.auto_orient_box.isChecked(), on)
                self.assertEqual(controller.session.set_auto_orient_new.call_args_list[-1:], [call(True)] if on else [call(False)])

    def test_auto_white_balance_asks_for_its_model_and_stays_off_without_it(self):
        for ready, answer, on in (
            (True, None, True),
            (False, QDialog.DialogCode.Accepted, True),
            (False, QDialog.DialogCode.Rejected, False),
        ):
            controller = FakeController(FakeRepo())
            controller.session.state.auto_wb_new = False
            with (
                self.subTest(ready=ready, answer=answer),
                patch(f"{_MODULE}.white_model.white_model_ready", return_value=ready),
                patch(f"{_MODULE}.WhiteDownloadDialog") as dialog_cls,
            ):
                dialog_cls.return_value.exec.return_value = answer
                dlg = PreferencesDialog(controller, None)
                dlg.auto_wb_box.setChecked(True)
                self.assertEqual(dialog_cls.called, not ready)
                self.assertEqual(dlg.auto_wb_box.isChecked(), on)
                self.assertEqual(controller.session.set_auto_wb_new.call_args_list[-1:], [call(True)] if on else [call(False)])
                self.assertEqual(dlg._white_hint.isHidden(), on)

    def test_the_auto_orient_model_combo_opens_on_the_model_in_use(self):
        for name in ("full", "lite"):
            with self.subTest(name), patch.object(APP_CONFIG, "orient_model", name):
                self.assertEqual(_dlg().orient_model_combo.currentData(), name)

    def test_choosing_an_auto_orient_model_fetches_a_missing_one_and_keeps_the_old_one_without_it(self):
        accepted, rejected = QDialog.DialogCode.Accepted, QDialog.DialogCode.Rejected
        for here, answer, used in (
            ({"full", "lite"}, None, "lite"),
            ({"full"}, accepted, "lite"),
            (set(), accepted, "lite"),
            ({"lite"}, None, "lite"),
            ({"full"}, rejected, "full"),
            (set(), rejected, "full"),
        ):
            here = set(here)

            def fetch(*_args, model, **_kw):
                here.update({model} if answer == accepted else ())
                return MagicMock(exec=lambda: answer)

            with (
                self.subTest(here=set(here), answer=answer),
                patch.object(APP_CONFIG, "orient_model", "full"),
                patch(f"{_MODULE}.orient_model_available", side_effect=lambda model=None: (model or APP_CONFIG.orient_model) in here),
                patch(f"{_MODULE}.OrientDownloadDialog", side_effect=fetch) as dialog_cls,
            ):
                dlg = _dlg()
                dlg.orient_model_combo.setCurrentIndex(dlg.orient_model_combo.findData("lite"))
                self.assertEqual([c.kwargs["model"] for c in dialog_cls.call_args_list], [] if answer is None else ["lite"])
                self.assertEqual((APP_CONFIG.orient_model, dlg.orient_model_combo.currentData()), (used, used))
                self.assertEqual(dlg.repo.data.get("orient_model"), "lite" if used == "lite" else None)
                self.assertEqual(dlg._orient_hint.isHidden(), used in here)

    def test_the_auto_orient_download_note_goes_once_its_box_fetched_the_model(self):
        here = []
        with (
            patch(f"{_MODULE}.orient_model_available", side_effect=lambda model=None: bool(here)),
            patch(f"{_MODULE}.OrientDownloadDialog") as dialog_cls,
        ):
            dialog_cls.return_value.exec.side_effect = lambda: here.append(1) or QDialog.DialogCode.Accepted
            controller = FakeController(FakeRepo())
            controller.session.state.auto_orient_new = False
            dlg = PreferencesDialog(controller, None)
            self.assertFalse(dlg._orient_hint.isHidden())
            dlg.auto_orient_box.setChecked(True)
        self.assertTrue(dlg._orient_hint.isHidden())

    def test_the_restart_hint_waits_for_a_startup_change(self):
        dlg = _dlg()
        self.assertTrue(dlg._restart_hint.isHidden())
        dlg.sticky_zoom_box.setChecked(not dlg.sticky_zoom_box.isChecked())
        self.assertTrue(dlg._restart_hint.isHidden())
        dlg._spins["preview_render_size"].setValue(2048)
        self.assertFalse(dlg._restart_hint.isHidden())

    def test_a_row_override_toml_pins_stands_down(self):
        dlg = _dlg(pinned={"preview_render_size"})
        pinned = dlg._spins["preview_render_size"]
        self.assertFalse(pinned.isEnabled())
        self.assertTrue(dlg._spins["render_memo_max_entries"].isEnabled())
        pinned.setValue(4096)
        self.assertNotIn("preview_render_size", dlg.repo.data)

    def test_texture_cap_defaults_to_hardware_choice(self):
        self.assertEqual(default_for("max_texture_size"), 0)

    def test_every_number_row_has_a_default_inside_its_range(self):
        for row in NUMBER_ROWS:
            with self.subTest(row.key):
                self.assertGreaterEqual(default_for(row.key) // row.scale, row.minimum)
                self.assertLessEqual(default_for(row.key) // row.scale, row.maximum)

    def test_a_small_machine_keeps_the_old_limit_with_half_of_ram_recommended(self):
        with patch(_RAM, return_value=8 * _GIB):
            dlg = _dlg()
        spin, hint = dlg._spins["preview_cache_max_bytes"], dlg._hints["preview_cache_max_bytes"]
        self.assertEqual(spin.maximum(), 32768)
        self.assertIn("Recommended up to 4096 MB", hint.text())
        self.assertEqual(hint.property("hint"), "muted")

    def test_a_value_above_the_recommendation_turns_the_hint_amber(self):
        with patch(_RAM, return_value=8 * _GIB):
            dlg = _dlg()
        spin, hint = dlg._spins["preview_cache_max_bytes"], dlg._hints["preview_cache_max_bytes"]
        spin.setValue(5000)
        self.assertEqual(hint.property("hint"), "warning")
        self.assertIn("Above the recommended 4096 MB", hint.text())
        self.assertEqual(dlg.repo.data["preview_cache_max_bytes"], 5000 * 1024 * 1024)
        spin.setValue(3000)
        self.assertEqual(hint.property("hint"), "muted")

    def test_the_texture_cap_can_go_high_with_no_recommendation_or_warning(self):
        with patch(_RAM, return_value=8 * _GIB):
            dlg = _dlg()
        spin, hint = dlg._spins["max_texture_size"], dlg._hints["max_texture_size"]
        self.assertEqual(spin.maximum(), 65536)
        spin.setValue(65536)
        self.assertNotIn("ecommended", hint.text())
        self.assertEqual(hint.property("hint"), "muted")
        self.assertEqual(dlg.repo.data["max_texture_size"], 65536)

    def test_a_stored_value_above_the_ceiling_still_shows_as_an_advisory(self):
        from negpy.desktop.view.widgets import preferences_dialog as module

        with patch(_RAM, return_value=8 * _GIB), patch.object(module.APP_CONFIG, "preview_cache_max_bytes", 40 * _GIB):
            dlg = _dlg()
        spin, hint = dlg._spins["preview_cache_max_bytes"], dlg._hints["preview_cache_max_bytes"]
        self.assertEqual(spin.value(), 40960)
        self.assertEqual(spin.maximum(), 40960)
        self.assertEqual(hint.property("hint"), "warning")

    def test_raising_preview_size_in_the_dialog_resizes_the_other_rows(self):
        with patch(_RAM, return_value=8 * _GIB):
            dlg = _dlg()
        hint = dlg._hints["render_memo_max_entries"]
        self.assertIn("Recommended up to 104 frames", hint.text())
        dlg._spins["preview_render_size"].setValue(8192)
        self.assertIn("Above the recommended 4 frames", hint.text())
        self.assertEqual(hint.property("hint"), "warning")

    def test_ram_unknown_shows_no_recommendation(self):
        with patch(_RAM, return_value=None):
            dlg = _dlg()
        for key, hint in dlg._hints.items():
            with self.subTest(key):
                self.assertNotIn("Recommended up to", hint.text())
        self.assertEqual(dlg._spins["preview_cache_max_bytes"].maximum(), 32768)


_RAM = "negpy.desktop.view.widgets.preferences_dialog.total_system_memory_bytes"
_GIB = 1024**3
_ROWS = {row.key: row for row in NUMBER_ROWS}


class TestRowRecommendationAndCeiling(unittest.TestCase):
    """A row's recommendation and ceiling come from the Machine; the static maximum is the fallback."""

    def test_ram_unknown_recommends_nothing_and_keeps_the_static_maxima(self):
        machine = Machine(None, 61_005_568, 1600)
        for key, row in _ROWS.items():
            with self.subTest(key):
                self.assertIsNone(row_recommendation(row, machine))
                self.assertEqual(row_ceiling(row, machine), row.maximum)

    def test_the_ceiling_is_the_whole_of_ram_on_a_large_machine(self):
        machine = Machine(128 * _GIB, 61_005_568, 1600)
        self.assertEqual(row_recommendation(_ROWS["preview_cache_max_bytes"], machine), 65536)
        self.assertEqual(row_ceiling(_ROWS["preview_cache_max_bytes"], machine), 131072)
        self.assertEqual(row_recommendation(_ROWS["preview_cache_max_full_res_entries"], machine), 40)
        self.assertEqual(row_ceiling(_ROWS["preview_cache_max_full_res_entries"], machine), 80)

    def test_the_ceiling_never_falls_below_the_static_maximum(self):
        machine = Machine(4 * _GIB, 61_005_568, 8192)
        for key, row in _ROWS.items():
            with self.subTest(key):
                self.assertGreaterEqual(row_ceiling(row, machine), row.maximum)

    def test_no_open_frame_recommends_nothing_for_hq_buffers(self):
        row = _ROWS["preview_cache_max_full_res_entries"]
        machine = Machine(128 * _GIB, 0, 1600)
        self.assertIsNone(row_recommendation(row, machine))
        self.assertEqual(row_ceiling(row, machine), row.maximum)


if __name__ == "__main__":
    unittest.main()
