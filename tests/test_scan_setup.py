import sys
import unittest
from dataclasses import replace
from unittest.mock import MagicMock, patch

from PyQt6.QtWidgets import QApplication

from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager
from negpy.desktop.view.sidebar.scan_setup import ScanSetupSidebar, resolved_rig
from negpy.domain.models import WorkspaceConfig
from negpy.features.flatfield.models import FlatFieldConfig
from negpy.features.process.models import ProcessMode, scan_setup_rig, scan_setup_values, with_process_mode
from negpy.services.assets import scan_setup as scan_setups
from negpy.services.rendering.preview_manager import PreviewManager

if not QApplication.instance():
    _app = QApplication(sys.argv)


class TestScanSetupValues(unittest.TestCase):
    def test_camera_white_light_is_the_only_as_shot_wb_decode(self):
        self.assertEqual(scan_setup_values("camera", "white"), (False, "neutral"))

    def test_camera_narrowband(self):
        self.assertEqual(scan_setup_values("camera", "narrowband"), (True, "pakon"))

    def test_scanner_white_light(self):
        self.assertEqual(scan_setup_values("scanner", "white"), (True, "neutral"))

    def test_scanner_narrowband(self):
        self.assertEqual(scan_setup_values("scanner", "narrowband"), (True, "pakon"))


class TestScanSetupRig(unittest.TestCase):
    def test_auto_decodes_as_a_camera(self):
        self.assertEqual(scan_setup_values("auto", "white"), (False, "neutral"))
        self.assertEqual(scan_setup_values("auto", "narrowband"), (True, "pakon"))

    def test_nothing_saved_reads_auto_under_white_light(self):
        self.assertEqual(scan_setup_rig(None), ("auto", "white"))
        self.assertEqual(scan_setup_rig({"capture": "drum", "light": 3}), ("auto", "white"))
        self.assertEqual(scan_setup_rig({"capture": "scanner", "light": "narrowband"}), ("scanner", "narrowband"))


def _setup_controller(setup=None, default_light="white", scan_source="camera", **state):
    """A card controller whose open frame has *setup*, a (capture, light) pair or a ScanSetup; None for no frame."""
    controller = MagicMock()
    controller.state = AppState()
    for key, value in state.items():
        setattr(controller.state, key, value)
    if isinstance(setup, dict):
        setup = (setup["capture"], setup["light"])
    if isinstance(setup, tuple):
        setup = scan_setups.rig(*setup, scan_setups.ORIGIN_PICKED)
    controller.session.current_scan_setup.return_value = setup
    controller.session.repo.get_global_setting.side_effect = lambda key, default=None: (
        {"light": default_light} if key == "scan_setup" else scan_source if key == "scan_source" else default
    )
    controller.active_diptych.return_value = None
    controller.rgb_scan_mode_for_roll.return_value = False
    return controller


class TestScanSetupCard(unittest.TestCase):
    def test_shows_the_frames_setup_and_applies_a_change(self):
        controller = _setup_controller(("scanner", "white"))
        card = ScanSetupSidebar(controller)
        card.sync_ui()
        self.assertEqual((card.capture_btn.currentData(), card.light_btn.currentData()), ("scanner", "white"))

        card.light_btn.setCurrentIndex(card.light_btn.findData("narrowband"))
        controller.apply_scan_setup.assert_called_once_with(None, "narrowband", None)

    def test_a_capture_read_from_the_file_says_so_until_picked(self):
        read = scan_setups.rig("scanner", "white", scan_setups.ORIGIN_FILE)
        card = ScanSetupSidebar(_setup_controller(read, current_file_hash="h"))
        card.sync_ui()
        self.assertEqual(card.capture_btn.currentData(), "scanner")
        self.assertIn("Not a camera RAW", card.hint.text())

        card = ScanSetupSidebar(_setup_controller(("scanner", "white"), current_file_hash="h"))
        card.sync_ui()
        self.assertNotIn("camera RAW", card.hint.text())

    def test_a_capture_pick_keeps_the_light_and_resets_white_balance(self):
        controller = _setup_controller(("camera", "narrowband"), current_file_hash="h")
        card = ScanSetupSidebar(controller)
        card.sync_ui()
        card.capture_btn.setCurrentIndex(card.capture_btn.findData("scanner"))
        controller.apply_scan_setup.assert_called_with("scanner", None, None)

    def test_white_balance_shows_for_a_camera_and_keeps_the_rig(self):
        controller = _setup_controller(("camera", "white"), current_file_hash="h")
        card = ScanSetupSidebar(controller)
        card.sync_ui()
        self.assertFalse(card.linear_raw_btn.isHidden())
        self.assertEqual(card.linear_raw_btn.currentData(), False)
        card.linear_raw_btn.setCurrentIndex(card.linear_raw_btn.findData(True))
        controller.apply_scan_setup.assert_called_with(None, None, True)

        card = ScanSetupSidebar(_setup_controller(("scanner", "white"), current_file_hash="h"))
        card.sync_ui()
        self.assertTrue(card.linear_raw_btn.isHidden())
        self.assertTrue(card.wb_header.isHidden())

    def test_no_frame_open_sets_up_the_next_scan(self):
        controller = _setup_controller(None, default_light="narrowband")
        card = ScanSetupSidebar(controller)
        picked = []
        card.capture_picked.connect(picked.append)
        card.sync_ui()
        self.assertTrue(card.capture_btn.isEnabled())
        self.assertTrue(card.linear_raw_btn.isHidden())
        self.assertEqual((card.capture_btn.currentData(), card.light_btn.currentData()), ("camera", "narrowband"))
        self.assertIn("next scan", card.hint.text())
        card.light_btn.setCurrentIndex(card.light_btn.findData("white"))
        controller.apply_scan_setup.assert_called_once_with(None, "white", None)
        card.capture_btn.setCurrentIndex(card.capture_btn.findData("scanner"))
        self.assertEqual(picked, ["scanner"])

    def test_no_frame_open_reads_the_scan_tabs_source(self):
        card = ScanSetupSidebar(_setup_controller(None, scan_source="film"))
        card.sync_ui()
        self.assertEqual(card.capture_btn.currentData(), "scanner")
        self.assertIn("Epson", card.hint.text())

    def test_bw_from_a_color_negative_keeps_the_light(self):
        controller = _setup_controller({"capture": "scanner", "light": "narrowband"})
        config = controller.state.config
        controller.state.config = replace(config, process=replace(config.process, process_mode=ProcessMode.BW, source_color=True))
        card = ScanSetupSidebar(controller)
        card.sync_ui()
        self.assertFalse(card.light_btn.isHidden())
        self.assertIn("Coolscan", card.hint.text())

    def test_bw_hides_the_light_and_keeps_it(self):
        controller = _setup_controller({"capture": "scanner", "light": "narrowband"})
        config = controller.state.config
        controller.state.config = replace(config, process=replace(config.process, process_mode=ProcessMode.BW))
        card = ScanSetupSidebar(controller)
        card.sync_ui()
        self.assertTrue(card.light_btn.isHidden())
        self.assertEqual(card.light_btn.currentData(), "narrowband")
        self.assertNotIn("Coolscan", card.hint.text())

        controller.state.config = config
        card.sync_ui()
        self.assertFalse(card.light_btn.isHidden())

    def test_the_hint_says_what_the_setup_changes(self):
        card = ScanSetupSidebar(_setup_controller({"capture": "camera", "light": "narrowband"}))
        card.sync_ui()
        text = card.hint.text()
        for words in ("Scanlight", "Digital (Pakon)"):
            self.assertIn(words, text)

        card = ScanSetupSidebar(_setup_controller({"capture": "scanner", "light": "white"}))
        card.sync_ui()
        text = card.hint.text()
        for words in ("Epson", "Digital (Adobe RGB)"):
            self.assertIn(words, text)

    def test_the_stock_line_follows_where_the_setup_moves_the_stock(self):
        controller = _setup_controller({"capture": "scanner", "light": "narrowband"})
        config = controller.state.config
        card = ScanSetupSidebar(controller)
        controller.state.config = replace(config, process=replace(config.process, process_mode=ProcessMode.E6))
        card.sync_ui()
        self.assertNotIn("Prints on", card.hint.text())
        self.assertNotIn("Keeps the print stock", card.hint.text())
        controller.state.config = replace(config, exposure=replace(config.exposure, paper_profile="frontier"))
        card.sync_ui()
        self.assertIn("Keeps the print stock you picked.", card.hint.text())

    def test_the_summary_reads_the_setup_beside_its_fold(self):
        card = ScanSetupSidebar(_setup_controller(("camera", "narrowband"), current_file_hash="h"))
        card.sync_ui()
        self.assertEqual(card.summary.text(), "Camera · Narrowband Light · Camera WB")
        card = ScanSetupSidebar(_setup_controller(("scanner", "white"), current_file_hash="h"))
        card.sync_ui()
        self.assertEqual(card.summary.text(), "Film Scanner · White Light")

    def test_use_on_whole_roll_asks_first(self):
        files = [{"name": n, "path": n, "hash": n} for n in "ab"]
        controller = _setup_controller(("camera", "narrowband"), current_file_hash="a", uploaded_files=files, active_roll_id="r1")
        card = ScanSetupSidebar(controller)
        card.sync_ui()
        for answer in (False, True):
            controller.apply_scan_setup.reset_mock()
            with patch("negpy.desktop.view.sidebar.scan_setup.confirm_action", return_value=answer):
                card.whole_roll_btn.click()
            self.assertEqual(controller.apply_scan_setup.called, answer)
        controller.apply_scan_setup.assert_called_once_with("camera", "narrowband", False, whole_roll=True)

        controller.state.active_roll_id = None
        card.sync_ui()
        self.assertFalse(card.whole_roll_btn.isEnabled())

    def test_the_rig_is_the_open_frames(self):
        self.assertEqual(resolved_rig(_setup_controller(("scanner", "narrowband")).session), ("scanner", "narrowband"))
        self.assertEqual(resolved_rig(_setup_controller(None, default_light="narrowband").session), ("camera", "narrowband"))
        self.assertEqual(resolved_rig(_setup_controller(None, scan_source="film").session), ("scanner", "white"))


class TestRigCards(unittest.TestCase):
    def _panel(self, setup, **state):
        from negpy.desktop.view.sidebar.controls_panel import ControlsPanel

        controller = _setup_controller(setup, **state)
        panel = ControlsPanel(controller)
        panel._sync_all_sidebars()
        return panel

    def test_a_film_scanner_hides_the_camera_cards(self):
        panel = self._panel({"capture": "scanner", "light": "narrowband"})
        self.assertTrue(panel.demosaic_section.isHidden())
        self.assertTrue(panel.optics_section.isHidden())
        self.assertTrue(panel.trichrome_sidebar.isHidden())
        self.assertTrue(panel.sensor_sidebar.light_fold.content.isHidden())
        self.assertTrue(panel.sensor_sidebar.narrowband_fold.content.isHidden())
        self.assertFalse(panel.sensor_section.isHidden(), "crosstalk stays")

    def test_a_narrowband_camera_shows_everything(self):
        panel = self._panel({"capture": "camera", "light": "narrowband"})
        for widget in (panel.demosaic_section, panel.optics_section, panel.trichrome_sidebar):
            self.assertFalse(widget.isHidden())
        self.assertFalse(panel.sensor_sidebar.light_fold.content.isHidden())
        self.assertFalse(panel.sensor_sidebar.narrowband_fold.content.isHidden())

    def test_a_white_light_camera_hides_the_narrowband_rows(self):
        panel = self._panel({"capture": "camera", "light": "white"})
        self.assertFalse(panel.demosaic_section.isHidden())
        self.assertTrue(panel.trichrome_sidebar.isHidden())
        self.assertTrue(panel.sensor_sidebar.light_fold.content.isHidden())

    def test_a_setting_keeps_its_control_in_view(self):
        config = WorkspaceConfig()
        config = replace(config, process=replace(config.process, hue_trim=4.0))
        panel = self._panel({"capture": "scanner", "light": "white"}, config=config)
        self.assertFalse(panel.sensor_sidebar.light_fold.content.isHidden())

    def test_a_closed_rig_card_says_what_it_holds(self):
        plain = WorkspaceConfig()
        panel = self._panel({"capture": "camera", "light": "narrowband"}, config=plain)
        panel.controller.half_frame_mode_for_roll.return_value = False
        panel._sync_card_status()
        cards = (panel.assembly_section, panel.demosaic_section, panel.optics_section, panel.sensor_section)
        self.assertEqual([card._status.text() for card in cards], ["Off", "Auto", "Off", "Off"])

        panel.controller.half_frame_mode_for_roll.return_value = True
        panel.controller.state.config = replace(
            plain,
            process=replace(plain.process, demosaic_export="DHT", crosstalk_strength=0.5, hue_trim=4.0),
            geometry=replace(plain.geometry, distortion_k1=0.01),
            flatfield=FlatFieldConfig(apply=True, profile_id="ff-35"),
        )
        panel._sync_all_sidebars()
        self.assertEqual(
            [card._status.text() for card in cards], ["Half Frame", "Auto · DHT", "Lens · Flat Field", "Generic C41 0.50 · +4°"]
        )

    def test_roll_analysis_is_one_line_on_a_slide(self):
        negative = WorkspaceConfig()
        panel = self._panel({"capture": "camera", "light": "white"}, config=negative)
        self.assertTrue(panel.baseline_slide_hint.isHidden())
        self.assertFalse(panel.process_sidebar.baseline_bar.isHidden())
        self.assertFalse(panel.roll_sidebar.no_roll_hint.isHidden())

        panel.controller.state.config = replace(negative, process=replace(negative.process, process_mode=ProcessMode.E6))
        panel._sync_all_sidebars()
        self.assertFalse(panel.baseline_slide_hint.isHidden())
        for widget in (panel.process_sidebar.baseline_bar, panel.roll_sidebar, panel.roll_sidebar.no_roll_hint):
            self.assertTrue(widget.isHidden())

    def test_turning_off_flat_field_keeps_optics_in_view_on_that_frame(self):
        on = WorkspaceConfig(flatfield=FlatFieldConfig(apply=True, profile_id="ff-35"))
        panel = self._panel({"capture": "scanner", "light": "white"}, config=on, current_file_hash="a")
        self.assertFalse(panel.optics_section.isHidden())

        state = panel.controller.state
        state.config = replace(on, flatfield=replace(on.flatfield, apply=False))
        panel._sync_scan_setup()
        self.assertFalse(panel.optics_section.isHidden())

        state.current_file_hash = "b"
        panel._sync_scan_setup()
        self.assertTrue(panel.optics_section.isHidden())

    def test_a_frame_locked_on_flat_field_keeps_optics_in_view(self):
        panel = self._panel({"capture": "scanner", "light": "white"}, current_file_hash="a")
        self.assertTrue(panel.optics_section.isHidden())
        panel.controller.locked_roll_cards.return_value = {"flatfield"}
        panel._sync_scan_setup()
        self.assertFalse(panel.optics_section.isHidden())

    def test_turning_off_recovery_keeps_raw_decode_in_view_on_that_frame(self):
        base = WorkspaceConfig()
        on = replace(base, process=replace(base.process, highlight_reconstruction=2))
        panel = self._panel({"capture": "scanner", "light": "white"}, config=on, current_file_hash="a")
        self.assertFalse(panel.demosaic_section.isHidden())

        state = panel.controller.state
        state.config = base
        panel._sync_scan_setup()
        self.assertFalse(panel.demosaic_section.isHidden())

        state.current_file_hash = "b"
        panel._sync_scan_setup()
        self.assertTrue(panel.demosaic_section.isHidden())

    def test_bw_on_a_white_light_scanner_leaves_calibration_empty(self):
        config = with_process_mode(WorkspaceConfig(), ProcessMode.BW)
        panel = self._panel({"capture": "scanner", "light": "white"}, config=config)
        self.assertTrue(panel.sensor_section.isHidden())

    def test_fade_restoration_shows_only_on_a_slide(self):
        for mode, positive, shown in ((ProcessMode.E6, False, True), (ProcessMode.E6, True, True), (ProcessMode.C41, False, False)):
            base = with_process_mode(WorkspaceConfig(), mode)
            config = replace(base, process=replace(base.process, positive_source=positive))
            panel = self._panel({"capture": "scanner", "light": "white"}, config=config)
            self.assertIs(panel.fade_section.isHidden(), not shown, (mode, positive))


class TestApplyScanSetup(unittest.TestCase):
    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            self.controller = AppController(self.mock_session_manager)
        self.controller.load_file = MagicMock()

        state = self.mock_session_manager.state
        state.current_file_hash = "h1"
        state.current_file_path = "/a.dng"
        state.selected_file_idx = 0
        state.uploaded_files = [
            {"name": "a", "path": "/a.dng", "hash": "h1"},
            {"name": "b", "path": "/b.dng", "hash": "h2"},
            {"name": "c", "path": "/c.dng", "hash": "h3"},
        ]
        self.repo = self.mock_session_manager.repo
        self.repo.load_file_settings.side_effect = lambda h: WorkspaceConfig() if h == "h2" else None

    def tearDown(self):
        import gc

        for thread in [
            self.controller.render_thread,
            self.controller.export_thread,
            self.controller.thumb_thread,
            self.controller.norm_thread,
            self.controller.discovery_thread,
            self.controller.preview_load_thread,
            self.controller.prefetch_load_thread,
            self.controller.scan_thread,
        ]:
            if thread is not None and thread.isRunning():
                thread.quit()
                thread.wait()
        del self.controller
        gc.collect()

    def test_the_light_becomes_the_default_and_the_capture_is_not_saved(self):
        self.controller.apply_scan_setup("scanner", "narrowband")
        self.repo.save_global_setting.assert_any_call("scan_setup", {"light": "narrowband"})
        self.assertNotIn("last_linear_raw", [c.args[0] for c in self.repo.save_global_setting.call_args_list])

    def test_stores_the_pick_on_the_open_frame(self):
        self.controller.apply_scan_setup("camera", "narrowband")
        assets, setup = self.mock_session_manager.set_scan_setup.call_args.args
        self.assertEqual([a["hash"] for a in assets], ["h1"])
        self.assertEqual(setup, scan_setups.ScanSetup("camera", "narrowband", True, scan_setups.ORIGIN_PICKED))

    def test_a_white_balance_pick_keeps_the_rig(self):
        self.controller.apply_scan_setup("camera", "white", True)
        setup = self.mock_session_manager.set_scan_setup.call_args.args[1]
        self.assertEqual((setup.capture, setup.light, setup.linear_raw), ("camera", "white", True))
        self.assertTrue(self.mock_session_manager.update_config.call_args.args[0].process.linear_raw)

    def test_a_pick_on_several_frames_changes_only_the_picked_field(self):
        own = {
            "h1": scan_setups.rig("camera", "white", scan_setups.ORIGIN_PICKED),
            "h2": scan_setups.rig("camera", "narrowband", scan_setups.ORIGIN_PICKED),
            "h3": scan_setups.rig("scanner", "white", scan_setups.ORIGIN_FILE),
        }
        self.mock_session_manager.scan_setup_for.side_effect = lambda a: own[a["hash"]]
        pakon = with_process_mode(WorkspaceConfig(), ProcessMode.C41)
        pakon = replace(pakon, process=replace(pakon.process, linear_raw=True), exposure=replace(pakon.exposure, paper_profile="pakon"))
        self.repo.load_file_settings.side_effect = lambda h: pakon if h == "h2" else None
        self.mock_session_manager.state.selected_indices = [0, 1, 2]

        self.controller.apply_scan_setup(linear_raw=True)

        stored = {a["hash"]: c.args[1] for c in self.mock_session_manager.set_scan_setup.call_args_list for a in c.args[0]}
        self.assertEqual({h: (s.capture, s.light) for h, s in stored.items()}, {h: (s.capture, s.light) for h, s in own.items()})
        self.assertTrue(all(s.linear_raw for s in stored.values()))
        self.repo.save_file_settings.assert_not_called()
        self.assertNotIn("scan_setup", [c.args[0] for c in self.repo.save_global_setting.call_args_list])

    def test_the_selected_frames_and_their_other_halves_take_it(self):
        state = self.mock_session_manager.state
        state.uploaded_files.append({"name": "b2", "path": "/b.dng", "hash": "h2#2", "half": 2})
        state.selected_indices = [0, 1]
        self.controller.apply_scan_setup("scanner", "white")
        assets = self.mock_session_manager.set_scan_setup.call_args.args[0]
        self.assertEqual([a["hash"] for a in assets], ["h1", "h2", "h2#2"])

    def test_updates_the_open_frame(self):
        state = self.mock_session_manager.state
        state.config = replace(state.config, process=replace(state.config.process, linear_raw=True))
        self.controller.apply_scan_setup("camera", "white")
        config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertFalse(config.process.linear_raw)

    def _open_frame_paper(self, light, paper="neutral", mode=ProcessMode.C41):
        state = self.mock_session_manager.state
        state.config = with_process_mode(replace(state.config, exposure=replace(state.config.exposure, paper_profile=paper)), mode)
        self.controller.apply_scan_setup("camera", light)
        return self.mock_session_manager.update_config.call_args.args[0].exposure.paper_profile

    def test_narrowband_prints_the_open_frame_on_pakon_and_white_light_on_digital(self):
        self.assertEqual(self._open_frame_paper("narrowband"), "pakon")
        self.assertEqual(self._open_frame_paper("white", paper="pakon"), "neutral")

    def test_another_stock_or_film_mode_keeps_its_paper(self):
        self.assertEqual(self._open_frame_paper("narrowband", paper="kodak_supra_endura"), "kodak_supra_endura")
        self.assertEqual(self._open_frame_paper("narrowband", mode=ProcessMode.BW), "neutral")

    def test_the_carried_stock_is_left_alone(self):
        self.controller.apply_scan_setup("camera", "narrowband")
        self.assertNotIn("sticky_config", [c.args[0] for c in self.repo.save_global_setting.call_args_list])

    def test_linear_raw_flip_reloads_the_open_frame(self):
        self.controller.apply_scan_setup("scanner", "white")
        self.controller.load_file.assert_called_once_with("/a.dng")
        self.assertFalse(self.mock_session_manager.update_config.call_args.kwargs["render"])

    def test_unchanged_linear_raw_renders_without_reloading(self):
        self._open_frame_paper("white", paper="pakon")
        self.controller.load_file.assert_not_called()
        self.assertTrue(self.mock_session_manager.update_config.call_args.kwargs["render"])

    def test_a_new_stock_alone_keeps_the_frames_bounds(self):
        state = self.mock_session_manager.state
        state.config = replace(state.config, process=replace(state.config.process, linear_raw=True, local_floors=(0.1, 0.1, 0.1)))
        self._open_frame_paper("narrowband")
        self.assertEqual(self.mock_session_manager.update_config.call_args.args[0].process.local_floors, (0.1, 0.1, 0.1))

    def test_frames_the_setup_does_not_change_are_left_alone(self):
        self.controller.apply_scan_setup("camera", "white")
        self.mock_session_manager.update_config.assert_not_called()
        self.repo.save_file_settings.assert_not_called()
        self.mock_session_manager.push_external_history.assert_not_called()
        self.mock_session_manager.frames_edited_offscreen.emit.assert_not_called()

    def test_the_whole_roll_takes_it_whatever_is_selected(self):
        self.controller.apply_scan_setup("camera", "narrowband", True, whole_roll=True)
        stored = {a["hash"] for call in self.mock_session_manager.set_scan_setup.call_args_list for a in call.args[0]}
        self.assertEqual(stored, {f["hash"] for f in self.controller.state.uploaded_files})

    def test_frames_outside_the_selection_are_left_alone(self):
        self.controller.apply_scan_setup("scanner", "narrowband")
        self.repo.save_file_settings.assert_not_called()

    def test_rewrites_selected_frames_that_have_saved_edits(self):
        self.mock_session_manager.state.selected_indices = [0, 1, 2]
        self.controller.apply_scan_setup("scanner", "narrowband")
        self.repo.save_file_settings.assert_called_once()
        args, kwargs = self.repo.save_file_settings.call_args
        self.assertEqual(args[0], "h2")
        self.assertTrue(args[1].process.linear_raw)
        self.assertEqual(args[1].exposure.paper_profile, "pakon")
        self.assertEqual(kwargs["file_path"], "/b.dng")
        self.mock_session_manager.frames_edited_offscreen.emit.assert_called_once_with(["h2"])
        self.assertEqual(self.mock_session_manager.push_external_history.call_args.args[0], "h2")

    def test_an_open_frame_outside_the_selection_is_left_alone(self):
        self.mock_session_manager.state.selected_indices = [1, 2]
        self.controller.apply_scan_setup("scanner", "narrowband")
        self.mock_session_manager.update_config.assert_not_called()
        self.controller.load_file.assert_not_called()
        self.assertEqual(self.repo.save_file_settings.call_args.args[0], "h2")

    def test_no_open_frame_sets_only_the_default_light(self):
        state = self.mock_session_manager.state
        state.current_file_hash = ""
        state.current_file_path = ""
        state.uploaded_files = []
        self.controller.apply_scan_setup("camera", "narrowband")
        self.repo.save_global_setting.assert_called_once_with("scan_setup", {"light": "narrowband"})
        self.mock_session_manager.set_scan_setup.assert_not_called()
        self.mock_session_manager.update_config.assert_not_called()
        self.controller.load_file.assert_not_called()

    def test_no_roll_default_is_written(self):
        self.mock_session_manager.state.active_roll_id = "r1"
        with patch("negpy.desktop.controller.rolls.set_roll_defaults") as set_defaults:
            self.controller.apply_scan_setup("camera", "narrowband")
        set_defaults.assert_not_called()


def _to_mode(w, **process):
    cfg = w.state.config
    w.state.config = replace(cfg, process=replace(cfg.process, **process))
    w.sync_ui()


def _to_rgbscan(w, **rgbscan):
    cfg = w.state.config
    w.state.config = replace(cfg, rgbscan=replace(cfg.rgbscan, **rgbscan))
    w.sync_ui()


def _wb_sidebar(linear_raw=True):
    cfg = WorkspaceConfig()
    controller = _setup_controller(
        scan_setups.ScanSetup("camera", "white", linear_raw, scan_setups.ORIGIN_PICKED),
        config=replace(cfg, process=replace(cfg.process, linear_raw=linear_raw)),
        current_file_hash="h",
    )
    return ScanSetupSidebar(controller)


def _to_mode(w, **process):
    cfg = w.state.config
    w.state.config = replace(cfg, process=replace(cfg.process, **process))
    w.sync_ui()


def _to_rgbscan(w, **rgbscan):
    cfg = w.state.config
    w.state.config = replace(cfg, rgbscan=replace(cfg.rgbscan, **rgbscan))
    w.sync_ui()


def test_capture_row_stays_visible_and_greys_out_per_reason():
    """White Balance stays in view on a camera frame and grays out where it has no effect."""
    w = _wb_sidebar(linear_raw=True)
    w.sync_ui()
    assert w.linear_raw_btn.currentData() is True
    for widget in (w.wb_header, w.linear_raw_btn):
        assert not widget.isHidden()
        assert widget.isEnabled()
    assert w.wb_hint.isHidden()

    # Transparency transfer: Linear RAW is inert here.
    _to_mode(w, process_mode=ProcessMode.E6)
    for widget in (w.wb_header, w.linear_raw_btn):
        assert not widget.isHidden()
    assert not w.linear_raw_btn.isEnabled()
    assert not w.wb_hint.isHidden()

    # Positive decodes on the source's own profile, so Linear RAW decides the decode once more.
    _to_mode(w, positive_source=True)
    assert w.linear_raw_btn.isEnabled()
    assert not w.wb_hint.isHidden()

    _to_mode(w, process_mode=ProcessMode.C41)
    assert w.linear_raw_btn.isEnabled()
    assert w.wb_hint.isHidden()


def test_linear_raw_unlocks_on_the_transfer_with_positive_source_on():
    """Positive on the transfer makes effective_linear_raw read the stored flag again
    (see effective_linear_raw), so a stale Linear RAW left on from a real scan would
    silently defeat Positive's own decode. Must be live, not greyed, so the user can see
    and clear it — the old \"inert either way\" reasoning stopped being true."""
    w = _wb_sidebar(linear_raw=True)
    _to_mode(w, process_mode=ProcessMode.E6)
    assert not w.linear_raw_btn.isEnabled()

    _to_mode(w, positive_source=True)
    assert w.linear_raw_btn.isEnabled()
    assert w.linear_raw_btn.currentData() is True

    _to_mode(w, positive_source=False)
    assert not w.linear_raw_btn.isEnabled()


def test_linear_raw_locks_for_an_rgb_scan_triplet():
    """Every triplet exposure decodes neutral regardless of this choice (see
    tests/test_rgbscan_white_balance.py), so it locks rather than sitting live with no effect."""
    w = _wb_sidebar(linear_raw=True)
    w.sync_ui()
    assert w.linear_raw_btn.isEnabled()
    assert w.wb_hint.isHidden()

    _to_rgbscan(w, enabled=True, green_path="/x/g.arw", blue_path="/x/b.arw")
    assert w.linear_raw_btn.isEnabled() is False
    assert w.linear_raw_btn.currentData() is True  # the sticky value is still shown, just not editable
    assert not w.wb_hint.isHidden()

    _to_rgbscan(w, enabled=False)
    assert w.linear_raw_btn.isEnabled()
    assert w.wb_hint.isHidden()


def test_the_capture_choice_reaches_the_controller():
    """A White Balance pick keeps the frame's rig and goes through apply_scan_setup, never a roll default."""
    w = _wb_sidebar(linear_raw=False)
    w.sync_ui()
    assert w.linear_raw_btn.currentData() is False

    w.linear_raw_btn.setCurrentIndex(w.linear_raw_btn.findData(True))
    w.controller.apply_scan_setup.assert_called_with(None, None, True)
    w.controller.set_roll_default.assert_not_called()

    w.linear_raw_btn.setCurrentIndex(w.linear_raw_btn.findData(False))
    w.controller.apply_scan_setup.assert_called_with(None, None, False)


if __name__ == "__main__":
    unittest.main()
