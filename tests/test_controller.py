import itertools
import os
import sys
import tempfile
import unittest
from unittest.mock import ANY, MagicMock, patch, call
from dataclasses import replace
from types import SimpleNamespace

import numpy as np


from PIL import Image
from PyQt6.QtGui import QIcon, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from negpy.desktop.controller import AppController, BackgroundBaseline, _capture_import_key, _PendingCaptureImport
from negpy.desktop.session import DesktopSessionManager, AppState, ToolMode
from negpy.desktop.workers.export import ExportTask, resolve_export_target_path
from negpy.services.rendering.image_processor import ArmedCrop, MeterBox
from negpy.features.geometry.logic import autocrop_detection_key, flip_geometry_and_analysis, rotate_geometry_and_analysis
from negpy.domain.models import (
    ColorSpace,
    ExportConfig,
    ExportFormat,
    ExportPreset,
    ExportPresetOutputMode,
    ExportResolutionMode,
    WorkspaceConfig,
)
from negpy.features.geometry.models import GeometryConfig
from negpy.features.process.models import DemosaicMode
from negpy.infrastructure.scanners.params import ScanParams
from negpy.kernel.image.logic import apply_geometry_orientation
from negpy.services.assets import rolls
from negpy.services.assets.thumbnail_fingerprint import QUICK, placed, placed_orientation, read_mark, write_mark
from negpy.services.assets.thumbnails import asset_thumbnail_key, turn_placeholder
from negpy.services.rendering.preview_manager import PreviewManager

if not QApplication.instance():
    _app = QApplication(sys.argv)


def _slide_config(cfg):
    from negpy.features.process.models import ProcessMode

    return replace(cfg, process=replace(cfg.process, process_mode=ProcessMode.E6))


def _positive_slide_config(cfg):
    """A Positive frame, which only Slide can be."""
    cfg = _slide_config(cfg)
    return replace(
        cfg,
        process=replace(cfg.process, positive_source=True),
        exposure=replace(cfg.exposure, auto_exposure=False, auto_normalize_contrast=False),
    )


class TestAppController(unittest.TestCase):
    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()

        # Patch GPU-touching classes before AppController.__init__ so no real GPU is created
        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            mock_pm_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(self.mock_session_manager)

    def tearDown(self):
        import gc

        # Stop all background threads before the controller is GC'd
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

    def test_half_frame_profile_round_trip(self):
        self.controller.session.repo.get_global_setting.return_value = None
        self.assertIsNone(self.controller.half_frame_profile())

        self.controller.save_half_frame_profile([0.0, 0.0, 1.0, 1.0], 0.6, 0.02)
        args, _ = self.controller.session.repo.save_global_setting.call_args
        self.assertEqual(args[0], "half_frame_profile")
        self.assertEqual(args[1], {"crop_rect": [0.0, 0.0, 1.0, 1.0], "split_x": 0.6, "gutter_thickness": 0.02, "split_axis": "x"})

    def _bake_meters(self):
        from negpy.features.exposure.normalization import LogNegativeBounds

        return {
            "metered_anchor": 0.55,
            "textural_range": 1.1,
            "norm_density_range": 1.4,
            "shadow_point": 0.9,
            "highlight_point": 0.03,
            "final_bounds": LogNegativeBounds((0.2, 0.5, 0.8), (1.6, 1.9, 2.1)),
        }

    def test_baked_exposure_config_freezes_autos_to_shown_values(self):
        from negpy.desktop.auto_sliders import shown_values

        meters = self._bake_meters()
        cfg = self.controller.state.config
        baked = self.controller._baked_exposure_config(cfg, meters)
        self.assertIsNotNone(baked)
        self.assertFalse(baked.exposure.auto_exposure)
        self.assertFalse(baked.exposure.auto_normalize_contrast)
        shown = shown_values(cfg, meters)
        self.assertEqual(baked.exposure.density, shown["density"])
        self.assertEqual(baked.exposure.grade, shown["grade"])
        self.assertEqual(baked.exposure.highlight_hold, shown["highlight_hold"])
        self.assertEqual(baked.exposure.shadow_density, shown["shadow_density"])

    def test_baking_again_without_a_textured_highlight_drops_the_old_burn(self):
        baked = self.controller._baked_exposure_config(self.controller.state.config, self._bake_meters())
        self.assertGreater(baked.exposure.highlight_hold, 0.0)
        auto = replace(baked, exposure=replace(baked.exposure, auto_normalize_contrast=True))
        again = self.controller._baked_exposure_config(auto, {**self._bake_meters(), "highlight_point": None})
        self.assertFalse(again.exposure.auto_normalize_contrast)
        self.assertEqual(again.exposure.highlight_hold, 0.0)

    def test_a_frame_moved_to_another_tone_version_is_metered_again_for_a_bake(self):
        f = {"hash": "b", "path": "/tmp/b.jpg"}
        cfg = self.controller.state.config
        for kept, measured in ((1, 1), (2, 0), (None, 0)):
            self.controller.state.auto_meters = {"b": {**self._bake_meters(), "tone_version": kept}}
            with patch.object(self.controller, "_meter_file", return_value=self._bake_meters()) as meter:
                self.controller._frame_meters(f, cfg)
            self.assertEqual(meter.call_count, measured, kept)

    def test_baked_exposure_config_none_when_both_autos_off(self):
        cfg = replace(
            self.controller.state.config,
            exposure=replace(self.controller.state.config.exposure, auto_exposure=False, auto_normalize_contrast=False),
        )
        self.assertIsNone(self.controller._baked_exposure_config(cfg, self._bake_meters()))

    def test_baked_exposure_config_none_when_no_meters(self):
        self.assertIsNone(self.controller._baked_exposure_config(self.controller.state.config, {}))

    def test_baked_config_for_file_none_for_composites_and_forks(self):
        self.assertIsNone(self.controller._baked_config_for_file({"hash": "hdr1", "path": "/tmp/a.jpg", "hdr_paths": ["/tmp/b.jpg"]}))
        self.assertIsNone(self.controller._baked_config_for_file({"hash": "st1", "path": "/tmp/a.jpg", "stitch_paths": ["/tmp/b.jpg"]}))
        self.assertIsNone(self.controller._baked_config_for_file({"hash": "abc#roll:r1", "path": "/tmp/a.jpg"}))

    def test_bake_to_roll_bakes_active_frame_and_others(self):
        meters = self._bake_meters()
        self.controller.state.uploaded_files = [
            {"hash": "a", "path": "/tmp/a.jpg"},
            {"hash": "b", "path": "/tmp/b.jpg"},
        ]
        self.controller.state.current_file_hash = "a"
        self.controller.state.auto_meters = {"a": meters, "b": meters}
        self.controller.session.asset_model = MagicMock()
        self.controller.session.asset_model.visible_actual_indices_ordered.return_value = [0, 1]
        self.controller.apply_config = MagicMock()
        with patch("negpy.desktop.controller.load_or_promote", return_value=self.controller.state.config):
            self.controller.bake_auto_density_grade_to_roll()
        # active frame frozen into the live config via apply_config
        self.controller.apply_config.assert_called_once()
        active_baked = self.controller.apply_config.call_args.args[0]
        self.assertFalse(active_baked.exposure.auto_exposure)
        self.assertFalse(active_baked.exposure.auto_normalize_contrast)
        # the other frame frozen into the DB via save_file_settings
        self.controller.session.repo.save_file_settings.assert_called_once()
        save_args = self.controller.session.repo.save_file_settings.call_args
        self.assertEqual(save_args.args[0], "b")
        self.assertFalse(save_args.args[1].exposure.auto_exposure)
        self.assertFalse(save_args.args[1].exposure.auto_normalize_contrast)

    def test_bake_to_roll_meters_and_bakes_unviewed_frame(self):
        """A visible frame with no meters yet is metered on demand, then frozen, not skipped."""
        meters = self._bake_meters()
        self.controller.state.uploaded_files = [
            {"hash": "a", "path": "/tmp/a.jpg"},
            {"hash": "b", "path": "/tmp/b.jpg"},
        ]
        self.controller.state.current_file_hash = "a"
        self.controller.state.auto_meters = {"a": meters}
        self.controller.session.asset_model = MagicMock()
        self.controller.session.asset_model.visible_actual_indices_ordered.return_value = [0, 1]
        self.controller.apply_config = MagicMock()
        with (
            patch("negpy.desktop.controller.load_or_promote", return_value=self.controller.state.config),
            patch.object(self.controller, "_meter_file", return_value=meters) as meter_mock,
        ):
            self.controller.bake_auto_density_grade_to_roll()
        # the unviewed frame "b" was metered first, then frozen into the DB
        meter_mock.assert_called_once()
        self.assertEqual(meter_mock.call_args.args[0]["hash"], "b")
        self.controller.session.repo.save_file_settings.assert_called_once()
        save_args = self.controller.session.repo.save_file_settings.call_args
        self.assertEqual(save_args.args[0], "b")
        self.assertFalse(save_args.args[1].exposure.auto_exposure)
        self.assertFalse(save_args.args[1].exposure.auto_normalize_contrast)

    def _config_with_autos(self, *, density_on, grade_on, transfer=False):
        cfg = replace(
            self.controller.state.config,
            exposure=replace(self.controller.state.config.exposure, auto_exposure=density_on, auto_normalize_contrast=grade_on),
        )
        return _slide_config(cfg) if transfer else cfg

    def test_bake_for_export_reflects_current_frame_and_persists_others(self):
        # the open frame truth is the live config, so the bake writes it there, not DB-only
        meters = self._bake_meters()
        files = [
            {"hash": "a", "path": "/tmp/a.jpg"},
            {"hash": "b", "path": "/tmp/b.jpg"},
        ]
        self.controller.state.current_file_hash = "a"
        self.controller.state.auto_meters = {"a": meters, "b": meters}
        # update_config sets the live config and writes the current frame DB row (persist=True)
        self.controller.session.update_config.side_effect = lambda cfg, **_kw: setattr(self.controller.state, "config", cfg)
        with patch("negpy.desktop.controller.load_or_promote", return_value=self.controller.state.config):
            self.controller._bake_auto_density_grade_for_export(files)
        # the current frame is reflected into the live config and its DB row
        self.controller.session.update_config.assert_called_once()
        baked_a = self.controller.session.update_config.call_args.args[0]
        self.assertFalse(baked_a.exposure.auto_exposure)
        self.assertFalse(baked_a.exposure.auto_normalize_contrast)
        # the live config a frame move would save now holds the frozen values
        live = self.controller.state.config
        self.assertFalse(live.exposure.auto_exposure)
        self.assertFalse(live.exposure.auto_normalize_contrast)
        # the other frame is written to the DB only and leaves the live config untouched
        self.controller.session.repo.save_file_settings.assert_called_once()
        save_args = self.controller.session.repo.save_file_settings.call_args
        self.assertEqual(save_args.args[0], "b")
        self.assertFalse(save_args.args[1].exposure.auto_exposure)
        self.assertFalse(save_args.args[1].exposure.auto_normalize_contrast)

    def test_baked_exposure_config_print_density_only(self):
        from negpy.desktop.auto_sliders import shown_values

        meters = self._bake_meters()
        cfg = self._config_with_autos(density_on=True, grade_on=False)
        shown = shown_values(cfg, meters)
        baked = self.controller._baked_exposure_config(cfg, meters)
        self.assertEqual(baked.exposure.density, shown["density"])
        self.assertFalse(baked.exposure.auto_exposure)
        self.assertFalse(baked.exposure.auto_normalize_contrast)
        self.assertEqual(baked.exposure.grade, cfg.exposure.grade)
        self.assertEqual(baked.exposure.highlight_density, cfg.exposure.highlight_density)
        self.assertEqual(baked.exposure.shadow_density, cfg.exposure.shadow_density)

    def test_baked_exposure_config_print_grade_only(self):
        from negpy.desktop.auto_sliders import shown_values

        meters = self._bake_meters()
        cfg = self._config_with_autos(density_on=False, grade_on=True)
        shown = shown_values(cfg, meters)
        baked = self.controller._baked_exposure_config(cfg, meters)
        self.assertEqual(baked.exposure.grade, shown["grade"])
        self.assertEqual(baked.exposure.highlight_hold, shown["highlight_hold"])
        self.assertEqual(baked.exposure.shadow_density, shown["shadow_density"])
        self.assertFalse(baked.exposure.auto_normalize_contrast)
        self.assertFalse(baked.exposure.auto_exposure)
        self.assertEqual(baked.exposure.density, cfg.exposure.density)

    def test_baked_exposure_config_transfer_both_autos_on(self):
        from negpy.desktop.auto_sliders import shown_values

        meters = self._bake_meters()
        cfg = self._config_with_autos(density_on=True, grade_on=True, transfer=True)
        shown = shown_values(cfg, meters)
        baked = self.controller._baked_exposure_config(cfg, meters)
        self.assertEqual(baked.exposure.density, shown["density"])
        self.assertEqual(baked.exposure.grade, shown["grade"])
        self.assertEqual(baked.exposure.highlight_density, shown["highlight_density"])
        self.assertEqual(baked.exposure.shadow_density, shown["shadow_density"])
        self.assertFalse(baked.exposure.auto_exposure)
        self.assertFalse(baked.exposure.auto_normalize_contrast)

    def test_baked_exposure_config_transfer_density_only(self):
        from negpy.desktop.auto_sliders import shown_values

        meters = self._bake_meters()
        cfg = self._config_with_autos(density_on=True, grade_on=False, transfer=True)
        shown = shown_values(cfg, meters)
        baked = self.controller._baked_exposure_config(cfg, meters)
        self.assertEqual(baked.exposure.density, shown["density"])
        self.assertFalse(baked.exposure.auto_exposure)
        self.assertFalse(baked.exposure.auto_normalize_contrast)
        self.assertEqual(baked.exposure.grade, cfg.exposure.grade)
        self.assertEqual(baked.exposure.highlight_density, cfg.exposure.highlight_density)
        self.assertEqual(baked.exposure.shadow_density, cfg.exposure.shadow_density)

    def test_baked_exposure_config_transfer_grade_only(self):
        from negpy.desktop.auto_sliders import shown_values

        meters = self._bake_meters()
        cfg = self._config_with_autos(density_on=False, grade_on=True, transfer=True)
        shown = shown_values(cfg, meters)
        baked = self.controller._baked_exposure_config(cfg, meters)
        self.assertEqual(baked.exposure.grade, shown["grade"])
        self.assertEqual(baked.exposure.highlight_density, shown["highlight_density"])
        self.assertEqual(baked.exposure.shadow_density, shown["shadow_density"])
        self.assertFalse(baked.exposure.auto_normalize_contrast)
        self.assertFalse(baked.exposure.auto_exposure)
        self.assertEqual(baked.exposure.density, cfg.exposure.density)

    def test_baked_exposure_config_guard_missing_main_value_keeps_flag(self):
        # when an auto main value is absent from shown, its flag stays on
        cfg = self._config_with_autos(density_on=True, grade_on=True)
        with patch("negpy.desktop.controller.shown_values", return_value={"density": 0.5}):
            baked = self.controller._baked_exposure_config(cfg, self._bake_meters())
        self.assertIsNotNone(baked)
        self.assertEqual(baked.exposure.density, 0.5)
        self.assertFalse(baked.exposure.auto_exposure)
        # grade is absent from shown, so Auto Grade stays on with its original values
        self.assertTrue(baked.exposure.auto_normalize_contrast)
        self.assertEqual(baked.exposure.grade, cfg.exposure.grade)
        self.assertEqual(baked.exposure.highlight_density, cfg.exposure.highlight_density)
        self.assertEqual(baked.exposure.shadow_density, cfg.exposure.shadow_density)

    def test_baked_exposure_config_none_when_no_main_value_in_shown(self):
        cfg = self._config_with_autos(density_on=True, grade_on=True)
        with patch("negpy.desktop.controller.shown_values", return_value={}):
            self.assertIsNone(self.controller._baked_exposure_config(cfg, self._bake_meters()))

    def test_set_bake_on_export_persists_and_emits(self):
        self.controller.state.bake_on_export = False
        mock_slot = MagicMock()
        self.controller.bake_on_export_changed.connect(mock_slot)
        self.controller.set_bake_on_export(True)
        self.assertTrue(self.controller.state.bake_on_export)
        self.controller.session.repo.save_global_setting.assert_called_once_with("bake_on_export", True)
        mock_slot.assert_called_once_with(True)
        # a repeat with the same value is a no-op
        self.controller.session.repo.save_global_setting.reset_mock()
        mock_slot.reset_mock()
        self.controller.set_bake_on_export(True)
        self.controller.session.repo.save_global_setting.assert_not_called()
        mock_slot.assert_not_called()

    def test_keystone_solve_clears_lines_after_config_update(self):
        self.controller.state.active_tool = ToolMode.KEYSTONE_LINES
        self.controller.state.preview_raw = np.zeros((100, 120), dtype=np.float32)
        self.controller.request_render = MagicMock()
        self.mock_session_manager.update_config.side_effect = lambda config, **_kwargs: setattr(self.controller.state, "config", config)
        edges = {
            "left": ((0.1, 0.1), (0.1, 0.9)),
            "right": ((0.9, 0.1), (0.9, 0.9)),
            "top": ((0.1, 0.1), (0.9, 0.1)),
            "bottom": ((0.1, 0.9), (0.9, 0.9)),
        }
        cleared = []
        self.controller.keystone_lines_cleared.connect(
            lambda: cleared.append(
                (
                    self.controller.state.config.geometry.converge_v,
                    self.controller.state.config.geometry.converge_h,
                    dict(self.controller._keystone_lines),
                    self.controller.state.active_tool,
                )
            )
        )

        with patch("negpy.desktop.controller.solve_keystone_from_edges", return_value=(8.0, -6.0)):
            for edge, (point1, point2) in edges.items():
                self.controller.handle_keystone_line_marked(edge, *point1, *point2)

        self.assertEqual(cleared, [(8.0, -6.0, {}, ToolMode.KEYSTONE_LINES)])
        self.mock_session_manager.update_config.assert_called_once()
        reverts = [c for c in self.mock_session_manager.update_config.call_args_list if c.kwargs.get("persist")]
        self.assertEqual(len(reverts), 1)  # one undo step
        self.controller.request_render.assert_called_once_with()

    def test_auto_skew_writes_absolute_rotation_and_measured_keystone(self):
        from negpy.features.geometry.skew import FrameSkew

        geo = replace(self.controller.state.config.geometry, fine_rotation=4.0, converge_v=0.0, converge_h=2.5)
        self.controller.state.config = replace(self.controller.state.config, geometry=geo)
        self.controller.state.preview_raw = np.zeros((100, 120, 3), dtype=np.float32)
        self.controller.request_render = MagicMock()
        self.mock_session_manager.update_config.side_effect = lambda config, **_kwargs: setattr(self.controller.state, "config", config)
        measured = FrameSkew(fine_rotation=-1.25, converge_v=0.8, converge_h=None, confidence=0.9, lines=(), residual=0.0)

        with patch("negpy.features.geometry.skew.trusted_frame_skew", return_value=measured) as fit:
            self.controller.auto_skew_frame()

        fitted_on = fit.call_args.args[0]
        self.assertEqual(fitted_on.shape[:2], (100, 120))
        result = self.controller.state.config.geometry
        self.assertAlmostEqual(result.fine_rotation, -1.25)
        self.assertAlmostEqual(result.converge_v, 0.8)
        self.assertAlmostEqual(result.converge_h, 2.5)  # unmeasured: kept
        reverts = [c for c in self.mock_session_manager.update_config.call_args_list if c.kwargs.get("persist")]
        self.assertEqual(len(reverts), 1)  # one undo step
        self.controller.request_render.assert_called_once_with()

    def test_auto_skew_status_names_only_what_the_fit_measured(self):
        from negpy.features.geometry.skew import FrameSkew

        geo = replace(self.controller.state.config.geometry, converge_h=2.5)
        self.controller.state.config = replace(self.controller.state.config, geometry=geo)
        self.controller.state.preview_raw = np.zeros((100, 120, 3), dtype=np.float32)
        self.controller.request_render = MagicMock()
        self.controller.set_status = MagicMock()
        self.mock_session_manager.update_config.side_effect = lambda config, **_kwargs: setattr(self.controller.state, "config", config)
        measured = FrameSkew(fine_rotation=-1.25, converge_v=None, converge_h=None, confidence=0.9, lines=(), residual=0.0)

        with patch("negpy.features.geometry.skew.trusted_frame_skew", return_value=measured):
            self.controller.auto_skew_frame()

        message = self.controller.set_status.call_args.args[0]
        self.assertIn("Fine Rotation", message)
        self.assertNotIn("Tilt", message)
        self.assertNotIn("Swing", message)

    def test_auto_skew_without_a_frame_edge_changes_nothing(self):
        self.controller.state.preview_raw = np.zeros((100, 120, 3), dtype=np.float32)
        self.controller.request_render = MagicMock()
        self.controller.set_status = MagicMock()

        with patch("negpy.features.geometry.skew.trusted_frame_skew", return_value=None):
            self.controller.auto_skew_frame()

        self.mock_session_manager.update_config.assert_not_called()
        self.controller.request_render.assert_not_called()
        self.assertEqual(self.controller.set_status.call_args.args[2], "warning")

    def test_auto_skew_reports_no_adjustment_when_the_frame_already_sits_square(self):
        from negpy.features.geometry.skew import FrameSkew

        geo = replace(self.controller.state.config.geometry, fine_rotation=1.0)
        self.controller.state.config = replace(self.controller.state.config, geometry=geo)
        self.controller.state.preview_raw = np.zeros((100, 120, 3), dtype=np.float32)
        self.controller.request_render = MagicMock()
        self.controller.set_status = MagicMock()
        measured = FrameSkew(fine_rotation=1.01, converge_v=None, converge_h=None, confidence=0.9, lines=(), residual=0.0)

        with patch("negpy.features.geometry.skew.trusted_frame_skew", return_value=measured):
            self.controller.auto_skew_frame()

        self.mock_session_manager.update_config.assert_not_called()
        self.controller.request_render.assert_not_called()
        self.assertIn("already square", self.controller.set_status.call_args.args[0])

    def test_auto_skew_measures_the_flat_fielded_source(self):
        from negpy.features.geometry.skew import FrameSkew

        self.controller.state.preview_raw = np.zeros((100, 120, 3), dtype=np.float32)
        self.controller.request_render = MagicMock()
        flattened = np.full((100, 120, 3), 0.5, dtype=np.float32)
        measured = FrameSkew(fine_rotation=-1.0, converge_v=None, converge_h=None, confidence=0.9, lines=(), residual=0.0)

        with (
            patch("negpy.services.rendering.lens.apply_flatfield", return_value=flattened) as bake,
            patch("negpy.features.geometry.skew.trusted_frame_skew", return_value=measured) as fit,
        ):
            self.controller.auto_skew_frame()

        bake.assert_called_once()
        self.assertEqual(float(fit.call_args.args[0].mean()), 0.5)

    def test_auto_skew_cuts_the_flatfield_gain_to_the_active_half(self):
        self.controller.state.preview_raw = np.zeros((100, 60, 3), dtype=np.float32)
        self.controller.request_render = MagicMock()
        self.controller.set_status = MagicMock()
        half = (2, 0.5, None, 0.0, "x")

        with (
            patch.object(self.controller, "active_diptych", return_value=None),
            patch.object(self.controller, "_active_half", return_value=half),
            patch("negpy.services.rendering.lens.apply_flatfield", side_effect=lambda image, *_, **__: image) as bake,
            patch("negpy.features.geometry.skew.trusted_frame_skew", return_value=None),
        ):
            self.controller.auto_skew_frame()

        gain_crop = bake.call_args.args[2]
        self.assertEqual(gain_crop(np.zeros((100, 120, 3), dtype=np.float32)).shape, (100, 60, 3))

    def test_auto_skew_cuts_the_flatfield_gain_to_the_diptych_crop(self):
        self.controller.state.preview_raw = np.zeros((100, 60, 3), dtype=np.float32)
        self.controller.request_render = MagicMock()
        self.controller.set_status = MagicMock()
        dip = ({"split_x": 0.5, "crop_rect": (0.0, 0.0, 0.5, 1.0), "gutter_thickness": 0.0, "split_axis": "x"}, None)

        with (
            patch.object(self.controller, "active_diptych", return_value=dip),
            patch("negpy.services.rendering.lens.apply_flatfield", side_effect=lambda image, *_, **__: image) as bake,
            patch("negpy.features.geometry.skew.trusted_frame_skew", return_value=None),
        ):
            self.controller.auto_skew_frame()

        gain_crop = bake.call_args.args[2]
        self.assertEqual(gain_crop(np.zeros((100, 120, 3), dtype=np.float32)).shape, (100, 60, 3))

    def test_auto_skew_skips_the_flatfield_on_a_stitch(self):
        config = self.controller.state.config
        self.controller.state.config = replace(config, stitch=replace(config.stitch, stitch_enabled=True))
        self.controller.state.preview_raw = np.zeros((100, 120, 3), dtype=np.float32)
        self.controller.request_render = MagicMock()
        self.controller.set_status = MagicMock()

        with (
            patch("negpy.services.rendering.lens.apply_flatfield") as bake,
            patch("negpy.features.geometry.skew.trusted_frame_skew", return_value=None),
        ):
            self.controller.auto_skew_frame()

        bake.assert_not_called()

    def test_auto_skew_failure_reports_and_changes_nothing(self):
        self.controller.state.preview_raw = np.zeros((100, 120, 3), dtype=np.float32)
        self.controller.request_render = MagicMock()
        self.controller.set_status = MagicMock()

        with patch("negpy.features.geometry.skew.trusted_frame_skew", side_effect=RuntimeError("no LSD")):
            self.controller.auto_skew_frame()

        self.mock_session_manager.update_config.assert_not_called()
        self.controller.request_render.assert_not_called()
        self.assertEqual(self.controller.set_status.call_args.args[2], "warning")

    def test_keystone_solve_error_keeps_lines_and_does_not_emit_clear(self):
        self.controller.state.active_tool = ToolMode.KEYSTONE_LINES
        self.controller.state.preview_raw = np.zeros((100, 120), dtype=np.float32)
        self.controller.request_render = MagicMock()
        self.controller.set_status = MagicMock()
        edges = {
            "left": ((0.1, 0.1), (0.1, 0.9)),
            "right": ((0.9, 0.1), (0.9, 0.9)),
            "top": ((0.1, 0.1), (0.9, 0.1)),
            "bottom": ((0.1, 0.9), (0.9, 0.9)),
        }
        cleared = MagicMock()
        self.controller.keystone_lines_cleared.connect(cleared)

        with patch("negpy.desktop.controller.solve_keystone_from_edges", side_effect=ValueError("invalid edge")):
            for edge, (point1, point2) in edges.items():
                self.controller.handle_keystone_line_marked(edge, *point1, *point2)

        self.assertEqual(set(self.controller._keystone_lines), set(edges))
        self.assertEqual(self.controller.state.active_tool, ToolMode.KEYSTONE_LINES)
        cleared.assert_not_called()
        self.mock_session_manager.update_config.assert_not_called()
        self.controller.request_render.assert_not_called()
        self.controller.set_status.assert_called_once_with("invalid edge", 3000, "warning")

    def test_half_frame_override_round_trip(self):
        self.controller.session.repo.get_global_setting.return_value = None
        self.assertEqual(self.controller.half_frame_overrides(), {})
        self.assertIsNone(self.controller.half_frame_override("h1"))

        self.controller.save_half_frame_override("h1", [0.05, 0.0, 0.95, 1.0], 0.42, 0.01)
        args, _ = self.controller.session.repo.save_global_setting.call_args
        self.assertEqual(args[0], "half_frame_overrides")
        self.assertEqual(
            args[1], {"h1": {"crop_rect": [0.05, 0.0, 0.95, 1.0], "split_x": 0.42, "gutter_thickness": 0.01, "split_axis": "x"}}
        )

    def test_half_frame_override_saves_numpy_crop_values_as_floats(self):
        import numpy as np

        self.controller.session.repo.get_global_setting.return_value = None
        self.controller.save_half_frame_override("h1", (np.float32(0.25), 0.0, np.float32(0.75), 1.0), 0.5, 0.0)
        args, _ = self.controller.session.repo.save_global_setting.call_args
        self.assertTrue(all(type(v) is float for v in args[1]["h1"]["crop_rect"]))

    def test_half_frame_geometry_reads_a_crop_saved_as_strings(self):
        self.controller.session.repo.get_global_setting.side_effect = lambda key, default=None: (
            {"h1": {"crop_rect": ["0.25", 0.0, "0.75", 1.0], "split_x": 0.5, "gutter_thickness": 0.0}}
            if key == "half_frame_overrides"
            else None
        )
        geom = self.controller._half_frame_geometry_for("h1")
        self.assertEqual(geom.crop_rect, (0.25, 0.0, 0.75, 1.0))

    def test_clear_half_frame_override_only_writes_when_present(self):
        self.controller.session.repo.get_global_setting.return_value = {"h1": {"split_x": 0.4}}
        self.controller.clear_half_frame_override("h1")
        self.controller.session.repo.save_global_setting.assert_called_once_with("half_frame_overrides", {})

        self.controller.session.repo.save_global_setting.reset_mock()
        self.controller.session.repo.get_global_setting.return_value = {}
        self.controller.clear_half_frame_override("h2")
        self.controller.session.repo.save_global_setting.assert_not_called()

    def test_current_base_file_returns_the_base_hash_for_a_split_asset(self):
        """Both halves share one path, so matching by path alone would always return
        whichever comes first in the list -- never necessarily the active one -- and its
        own #1/#2 hash, which save_half_frame_override does not key by."""
        self.controller.state.uploaded_files = [
            {"path": "/tmp/scan.tif", "hash": "h1#1", "half": 1},
            {"path": "/tmp/scan.tif", "hash": "h1#2", "half": 2},
        ]
        self.controller.state.current_file_path = "/tmp/scan.tif"
        self.controller.state.current_file_hash = "h1#2"  # the active half, listed second

        self.assertEqual(self.controller.current_base_file(), ("/tmp/scan.tif", "h1"))

    def test_selected_base_hashes_dedupes_both_halves_and_drops_composites(self):
        self.controller.state.uploaded_files = [
            {"path": "/tmp/scan.tif", "hash": "h1#1", "half": 1},
            {"path": "/tmp/scan.tif", "hash": "h1#2", "half": 2},
            {"path": "/tmp/pano.tif", "hash": "hc", "stitch_paths": ("/tmp/a.tif",)},
        ]
        self.controller.state.selected_indices = [0, 1, 2]

        self.assertEqual(self.controller.selected_base_hashes(), ["h1"])

    def _patch_dialog(self, crop_rect=(0.1, 0.0, 0.9, 1.0), split_x=0.42, gutter=0.01, scope="current"):
        import numpy as np

        fake_img = np.zeros((4, 4, 3), dtype=np.uint8)
        decode_patch = patch("negpy.services.assets.thumbnails.decode_source_image", return_value=fake_img)
        decode_patch.start()
        self.addCleanup(decode_patch.stop)
        dialog_cls_patch = patch("negpy.desktop.view.widgets.half_frame_dialog.HalfFrameDialog")
        mock_dialog_cls = dialog_cls_patch.start()
        self.addCleanup(dialog_cls_patch.stop)
        mock_dialog = MagicMock()
        mock_dialog.exec.return_value = True
        mock_dialog.crop_rect.return_value = crop_rect
        mock_dialog.split_x.return_value = split_x
        mock_dialog.gutter_thickness.return_value = gutter
        mock_dialog.split_axis.return_value = "x"
        mock_dialog.scope.return_value = scope
        mock_dialog_cls.return_value = mock_dialog
        return mock_dialog_cls

    def test_open_half_frame_dialog_current_scope_saves_an_override_not_the_profile(self):
        self._patch_dialog(scope="current")
        self.controller.session.repo.get_global_setting.return_value = None
        self.controller.session.repo.load_file_settings.return_value = None
        result = self.controller.open_half_frame_dialog("/p/a.tif", "ha")

        self.assertEqual(result, {"crop_rect": [0.1, 0.0, 0.9, 1.0], "split_x": 0.42, "gutter_thickness": 0.01, "split_axis": "x"})
        saved = {c.args[0]: c.args[1] for c in self.controller.session.repo.save_global_setting.call_args_list}
        self.assertEqual(
            saved["half_frame_overrides"],
            {"ha": {"crop_rect": [0.1, 0.0, 0.9, 1.0], "split_x": 0.42, "gutter_thickness": 0.01, "split_axis": "x"}},
        )
        # The chosen scope is remembered as next time's default.
        self.assertEqual(saved["half_frame_apply_scope"], "current")

    def test_open_half_frame_dialog_all_scope_saves_the_profile(self):
        self._patch_dialog(crop_rect=(0.0, 0.0, 1.0, 1.0), split_x=0.5, gutter=0.0, scope="all")
        self.controller.session.repo.get_global_setting.return_value = None
        self.controller.session.repo.load_file_settings.return_value = None
        result = self.controller.open_half_frame_dialog("/p/a.tif", "ha")

        self.assertEqual(result, {"crop_rect": [0.0, 0.0, 1.0, 1.0], "split_x": 0.5, "gutter_thickness": 0.0, "split_axis": "x"})
        saved = {c.args[0]: c.args[1] for c in self.controller.session.repo.save_global_setting.call_args_list}
        self.assertEqual(
            saved["half_frame_profile"],
            {"crop_rect": [0.0, 0.0, 1.0, 1.0], "split_x": 0.5, "gutter_thickness": 0.0, "split_axis": "x"},
        )

    def test_open_half_frame_dialog_selected_scope_saves_an_override_on_each_hash(self):
        """Each save reads the settings store before writing, so a real repo (unlike
        a bare Mock) sees the prior hash's override still there for the next one."""
        self._patch_dialog(scope="selected")
        store: dict = {}
        self.controller.session.repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
        self.controller.session.repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)
        self.controller.session.repo.load_file_settings.return_value = None
        self.controller.open_half_frame_dialog("/p/a.tif", "ha", selected_hashes=["ha", "hb"])

        overrides = store["half_frame_overrides"]
        self.assertEqual(set(overrides), {"ha", "hb"})
        for entry in overrides.values():
            self.assertEqual(entry, {"crop_rect": [0.1, 0.0, 0.9, 1.0], "split_x": 0.42, "gutter_thickness": 0.01, "split_axis": "x"})

    def test_open_half_frame_dialog_seeds_the_editor_from_the_remembered_scope(self):
        """No explicit initial_scope: the editor opens on whatever scope Apply last used."""
        mock_dialog_cls = self._patch_dialog()
        self.controller.session.repo.get_global_setting.side_effect = (
            lambda key, default=None: "all" if key == "half_frame_apply_scope" else None
        )
        self.controller.session.repo.load_file_settings.return_value = None
        self.controller.open_half_frame_dialog("/p/a.tif", "ha")
        self.assertEqual(mock_dialog_cls.call_args.kwargs["initial_scope"], "all")

    def test_open_half_frame_dialog_initial_scope_overrides_the_remembered_one(self):
        """The per-frame context menu always starts at 'current', whatever was last used."""
        mock_dialog_cls = self._patch_dialog()
        self.controller.session.repo.get_global_setting.side_effect = (
            lambda key, default=None: "all" if key == "half_frame_apply_scope" else None
        )
        self.controller.session.repo.load_file_settings.return_value = None
        self.controller.open_half_frame_dialog("/p/a.tif", "ha", initial_scope="current")
        self.assertEqual(mock_dialog_cls.call_args.kwargs["initial_scope"], "current")

    def test_open_half_frame_dialog_remaps_existing_manual_edits(self):
        """A frame with heal strokes already saved: moving the split re-anchors them
        instead of leaving them pointing at the old, now-wrong, position."""
        from negpy.domain.models import WorkspaceConfig
        from negpy.features.retouch.models import RetouchConfig

        self._patch_dialog(crop_rect=(0.0, 0.0, 1.0, 1.0), split_x=0.6, gutter=0.0, scope="current")
        old_profile = {"crop_rect": [0.0, 0.0, 1.0, 1.0], "split_x": 0.5, "gutter_thickness": 0.0}
        self.controller.session.repo.get_global_setting.side_effect = (
            lambda key, default=None: old_profile if key == "half_frame_profile" else None
        )

        half1 = WorkspaceConfig(retouch=RetouchConfig(manual_heal_strokes=[([[0.5, 0.5]], 10.0, 0.0, 0.0)]))
        self.controller.session.repo.load_file_settings.side_effect = lambda h: half1 if h == "ha#1" else None

        self.controller.open_half_frame_dialog("/p/a.tif", "ha")

        save_call = next(c for c in self.controller.session.repo.save_file_settings.call_args_list if c.args[0] == "ha#1")
        updated = save_call.args[1]
        # Old split 0.5, new split 0.6: half=1 local x=0.5 sat at the old gutter edge,
        # which the wider left half now places further along its own width.
        self.assertNotEqual(updated.retouch.manual_heal_strokes[0][0][0][0], 0.5)
        self.controller.session.push_external_history.assert_called_with("ha#1", half1, updated)

    def test_auto_detect_all_half_frame_splits_requests_one_path_per_file(self):
        """Off the GUI thread and deduped: a half-frame roll lists each file twice
        (one entry per half), a composite never wants its own split at all."""
        self.controller.session.state.uploaded_files = [
            {"path": "/p/a.tif", "hash": "ha#1"},
            {"path": "/p/a.tif", "hash": "ha#2"},
            {"path": "/p/b.tif", "hash": "hb"},
            {"path": "/p/c.tif", "hash": "hc", "green_path": "/p/g.tif", "blue_path": "/p/bl.tif"},
        ]
        requests = []
        self.controller.auto_detect_all_splits_requested.connect(lambda t: requests.append(t))
        self.controller.auto_detect_all_half_frame_splits()

        self.assertEqual(len(requests), 1)
        self.assertEqual(set(requests[0].paths), {"/p/a.tif", "/p/b.tif"})

    def test_auto_detect_all_half_frame_splits_no_op_with_nothing_loaded(self):
        self.controller.session.state.uploaded_files = []
        requests = []
        self.controller.auto_detect_all_splits_requested.connect(lambda t: requests.append(t))
        self.controller.auto_detect_all_half_frame_splits()
        self.assertEqual(requests, [])

    def test_on_splits_detected_saves_an_override_per_file_and_reloads(self):
        self.controller.session.state.uploaded_files = [
            {"path": "/p/a.tif", "hash": "ha#1"},
            {"path": "/p/a.tif", "hash": "ha#2"},
            {"path": "/p/b.tif", "hash": "hb#1"},
            {"path": "/p/b.tif", "hash": "hb#2"},
        ]
        store: dict = {}
        self.controller.session.repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
        self.controller.session.repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)
        self.controller.session.repo.load_file_settings.return_value = None
        self.controller.request_asset_discovery = MagicMock()

        self.controller._on_splits_detected({"/p/a.tif": (0.4, 0.02, (0.05, 0.05, 0.95, 0.95), "x"), "/p/b.tif": (0.6, 0.0, None, "y")})

        overrides = store["half_frame_overrides"]
        self.assertEqual(overrides["ha"]["split_x"], 0.4)
        self.assertEqual(overrides["ha"]["gutter_thickness"], 0.02)
        self.assertEqual(overrides["ha"]["crop_rect"], [0.05, 0.05, 0.95, 0.95])
        self.assertEqual(overrides["hb"]["split_x"], 0.6)
        self.assertEqual(overrides["hb"]["split_axis"], "y")
        # No crop detected for this file: falls back to the full frame, same as before.
        self.assertEqual(overrides["hb"]["crop_rect"], [0.0, 0.0, 1.0, 1.0])
        self.controller.request_asset_discovery.assert_called_once()

    def test_on_splits_detected_keeps_the_existing_crop_when_none_is_detected(self):
        self.controller.session.state.uploaded_files = [{"path": "/p/a.tif", "hash": "ha#1"}]
        store = {"half_frame_overrides": {"ha": {"crop_rect": [0.1, 0.1, 0.9, 0.9], "split_x": 0.5, "gutter_thickness": 0.0}}}
        self.controller.session.repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
        self.controller.session.repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)
        self.controller.session.repo.load_file_settings.return_value = None
        self.controller.request_asset_discovery = MagicMock()

        self.controller._on_splits_detected({"/p/a.tif": (0.4, 0.03, None, "x")})

        self.assertEqual(store["half_frame_overrides"]["ha"]["crop_rect"], [0.1, 0.1, 0.9, 0.9])
        self.assertEqual(store["half_frame_overrides"]["ha"]["split_x"], 0.4)
        self.assertEqual(store["half_frame_overrides"]["ha"]["gutter_thickness"], 0.03)

    def test_on_splits_detected_no_op_when_nothing_matches(self):
        self.controller.session.state.uploaded_files = [{"path": "/p/a.tif", "hash": "ha#1"}]
        self.controller.request_asset_discovery = MagicMock()
        self.controller._on_splits_detected({"/p/other.tif": (0.4, 0.0, None)})
        self.controller.session.repo.save_global_setting.assert_not_called()
        self.controller.request_asset_discovery.assert_not_called()

    def _fake_settings_store(self) -> dict:
        store: dict = {}
        self.controller.session.repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
        self.controller.session.repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)
        return store

    def test_half_frame_mode_for_roll_reads_that_rolls_own_entry(self):
        store = self._fake_settings_store()
        store["half_frame_mode_by_roll"] = {"r1": True, "r2": False}
        self.assertTrue(self.controller.half_frame_mode_for_roll("r1"))
        self.assertFalse(self.controller.half_frame_mode_for_roll("r2"))

    def test_half_frame_mode_for_roll_defaults_off_for_an_unseen_roll(self):
        self._fake_settings_store()
        self.assertFalse(self.controller.half_frame_mode_for_roll("new-roll"))

    def test_half_frame_mode_with_no_roll_is_this_sessions_choice_not_an_app_wide_flag(self):
        store = self._fake_settings_store()
        store["half_frame_mode"] = True
        self.controller.state.half_frame_loose = False
        self.assertFalse(self.controller.half_frame_mode_for_roll(None))
        self.controller.state.half_frame_loose = True
        self.assertTrue(self.controller.half_frame_mode_for_roll(None))

    def test_set_half_frame_mode_writes_the_active_rolls_own_entry(self):
        store = self._fake_settings_store()
        self.controller.state.active_roll_id = "r1"
        self.controller.session.state.uploaded_files = []
        self.controller.set_half_frame_mode(True)
        self.assertEqual(store["half_frame_mode_by_roll"], {"r1": True})
        self.assertNotIn("half_frame_mode", store)

    def test_set_half_frame_mode_with_no_roll_sets_the_session_choice(self):
        store = self._fake_settings_store()
        self.controller.state.active_roll_id = None
        self.controller.session.state.uploaded_files = []
        self.controller.set_half_frame_mode(True)
        self.assertTrue(self.controller.state.half_frame_loose)
        self.controller.session.persist_session.assert_called()
        self.assertNotIn("half_frame_mode", store)
        self.assertNotIn("half_frame_mode_by_roll", store)

    @patch("negpy.desktop.controller.os.path.isdir", new=lambda _path: True)
    def test_open_roll_emits_that_rolls_own_half_frame_state(self):
        store = self._fake_settings_store()
        store["half_frame_mode_by_roll"] = {"r1": True}
        with patch("negpy.desktop.controller.rolls") as mock_rolls:
            mock_rolls.roll_for_id.return_value = {"kind": "folder", "folder_path": "/p", "extra_paths": []}
            self.controller.request_asset_discovery = MagicMock()
            seen = []
            self.controller.half_frame_mode_changed.connect(seen.append)
            self.controller.open_roll("r1")
        self.assertEqual(seen, [True])
        self.assertEqual(self.controller.state.active_roll_id, "r1")

    def test_rgb_scan_mode_for_roll_reads_that_rolls_own_entry(self):
        store = self._fake_settings_store()
        store["rgbscan_mode"] = True
        store["rgbscan_mode_by_roll"] = {"r1": False, "r2": True}
        self.assertFalse(self.controller.rgb_scan_mode_for_roll("r1"))
        self.assertTrue(self.controller.rgb_scan_mode_for_roll("r2"))

    def test_rgb_scan_mode_for_roll_falls_back_to_the_last_mode_chosen(self):
        store = self._fake_settings_store()
        store["rgbscan_mode"] = True
        store["rgbscan_mode_by_roll"] = {"r1": False}
        self.assertTrue(self.controller.rgb_scan_mode_for_roll("new-roll"))
        self.assertTrue(self.controller.rgb_scan_mode_for_roll(None))

    def test_set_rgb_scan_mode_writes_the_active_rolls_entry_and_the_last_mode(self):
        store = self._fake_settings_store()
        store["rgbscan_mode_by_roll"] = {"r2": True}
        self.controller.state.active_roll_id = "r1"
        self.controller.session.state.uploaded_files = []
        self.controller.set_rgb_scan_mode(False)
        self.assertEqual(store["rgbscan_mode_by_roll"], {"r1": False, "r2": True})
        self.assertIs(store["rgbscan_mode"], False)

    def test_a_rolls_first_discovery_records_its_trichrome_mode(self):
        store = self._fake_settings_store()
        store["rgbscan_mode"] = True
        self.assertTrue(self.controller._rgb_scan_mode_for_discovery("r1"))
        self.assertEqual(store["rgbscan_mode_by_roll"], {"r1": True})
        store["rgbscan_mode"] = False
        self.assertTrue(self.controller._rgb_scan_mode_for_discovery("r1"))

    def test_discovery_with_no_roll_records_nothing(self):
        store = self._fake_settings_store()
        store["rgbscan_mode"] = True
        self.assertTrue(self.controller._rgb_scan_mode_for_discovery(None))
        self.assertNotIn("rgbscan_mode_by_roll", store)

    @patch("negpy.desktop.controller.os.path.isdir", new=lambda _path: True)
    def test_open_roll_emits_that_rolls_own_trichrome_mode(self):
        store = self._fake_settings_store()
        store["rgbscan_mode"] = True
        store["rgbscan_mode_by_roll"] = {"r1": False}
        with patch("negpy.desktop.controller.rolls") as mock_rolls:
            mock_rolls.roll_for_id.return_value = {"kind": "folder", "folder_path": "/p", "extra_paths": []}
            self.controller.request_asset_discovery = MagicMock()
            seen = []
            self.controller.rgb_scan_mode_changed.connect(seen.append)
            self.controller.open_roll("r1")
        self.assertEqual(seen, [False])

    def test_create_roll_from_session_seeds_the_new_rolls_half_frame_state(self):
        """Saving the current ad hoc session as a roll must not silently reset its
        toggle to off the next time that roll is opened."""
        store = self._fake_settings_store()
        self.controller.state.half_frame_loose = True
        self.controller.state.uploaded_files = [{"path": "/p/a.tif"}]
        synced = []
        self.controller.config_updated.connect(lambda: synced.append(self.controller.state.active_roll_id))
        with patch("negpy.desktop.controller.rolls") as mock_rolls:
            mock_rolls.create_virtual_roll.return_value = "new-roll"
            roll_id = self.controller.create_roll_from_session("My Roll")
        self.assertEqual(roll_id, "new-roll")
        self.assertEqual(synced, ["new-roll"], "the cards resync to show the new roll")
        self.assertEqual(store["half_frame_mode_by_roll"], {"new-roll": True})
        self.assertEqual(store["rgbscan_mode_by_roll"], {"new-roll": False})

    def test_busy_toast_is_taken_down_when_the_frame_lands(self):
        """A slow render step holds its toast open; the finished frame clears it, and a
        toast nobody claimed is left alone."""
        msgs = []
        self.controller.status_message_requested.connect(lambda text, *_: msgs.append(text))

        self.controller._on_render_busy("removing IR dust")
        self.assertEqual(msgs, ["removing IR dust"])
        self.controller._clear_busy_toast()
        self.assertEqual(msgs, ["removing IR dust", ""])

        self.controller._clear_busy_toast()
        self.assertEqual(len(msgs), 2, "nothing pending — an unrelated toast stays up")

    def test_export_failure_does_not_blank_the_canvas(self):
        """An export, thumbnail or search failure names its job and leaves the shown frame
        alone; only a failed load of that frame may clear the canvas."""
        msgs = []
        cleared = []
        self.controller.status_message_requested.connect(lambda text, _ms, kind: msgs.append((text, kind)))
        self.controller.load_failed.connect(lambda: cleared.append(True))

        self.controller._on_export_task_error("disk full")
        self.controller._on_library_search_error("permission denied")
        self.assertEqual(cleared, [])
        self.assertEqual(msgs[0], ("Export failed: disk full", "error"))
        self.assertEqual(msgs[1], ("Library search failed: permission denied", "error"))

        self.controller._on_render_error("decode boom")
        self.assertEqual(cleared, [True])
        self.assertEqual(msgs[-1], ("Failed to load file: decode boom", "error"))

    def test_load_file_emits_zoom_reset(self):
        """Test that loading a file normally resets the zoom."""
        mock_slot = MagicMock()
        self.controller.zoom_requested.connect(mock_slot)

        self.controller.load_file("dummy.dng")

        mock_slot.assert_called_once_with(1.0)
        self.assertFalse(self.controller.state.hq_preview)

    def test_load_file_tags_the_decode_with_the_current_generation(self):
        tasks = []
        self.controller.preview_load_requested.connect(tasks.append)

        self.controller.load_file("dummy.dng")

        self.assertEqual(tasks[-1].generation, self.controller._prefetch_gen)

    def test_a_frame_without_the_source_fact_asks_the_decode_to_measure_it(self):
        tasks = []
        self.controller.preview_load_requested.connect(tasks.append)

        self.controller.load_file("dummy.dng")

        self.assertTrue(tasks[-1].detect_source)

    def test_a_frame_with_the_source_fact_does_not_measure_it_again(self):
        tasks = []
        self.controller.preview_load_requested.connect(tasks.append)
        state = self.controller.state
        state.config = replace(state.config, process=replace(state.config.process, source_color=False))

        self.controller.load_file("dummy.dng")

        self.assertEqual(self.controller.state.config.process.source_color, False)
        self.assertFalse(tasks[-1].detect_source)

    def test_lens_toggles_keep_the_displayed_texture_during_reload(self):
        from negpy.infrastructure.gpu.resources import GPUTexture
        from negpy.features.lens.models import LensCorrections
        from negpy.services.rendering.lens import lens_decode_token

        self.controller.preview_load_requested.disconnect(self.controller.preview_load_worker.process)
        state = self.controller.state
        state.current_file_path = "scan.arw"
        self.controller._requested_file_path = state.current_file_path
        texture = MagicMock(spec=GPUTexture)
        state.last_metrics["base_positive"] = texture
        loading, released, cleanup, decode, zoom = (MagicMock() for _ in range(5))
        self.controller.loading_started.connect(loading)
        self.controller.gpu_textures_released.connect(released)
        self.controller._render_cleanup_requested.connect(cleanup)
        self.controller.preview_load_requested.connect(decode)
        self.controller.zoom_requested.connect(zoom)

        previous = LensCorrections()
        for corrections in (LensCorrections(True, False), LensCorrections(True, True), LensCorrections(False, True), LensCorrections()):
            state.config = replace(
                state.config,
                geometry=replace(
                    state.config.geometry, lens_distortion_from_metadata=corrections.distortion, lens_ca_from_metadata=corrections.ca
                ),
            )
            state.preview_lens_token = lens_decode_token(previous, state.config.flatfield)
            self.controller.request_render()
            task = decode.call_args.args[0]
            self.assertEqual(task.lens_corrections, corrections)
            self.assertFalse(task.use_splash)
            self.assertIs(cleanup.call_args.args[0], texture)
            previous = corrections

        loading.assert_not_called()
        released.assert_not_called()
        zoom.assert_not_called()
        texture.destroy.assert_not_called()

    def test_cpu_reload_keeps_preview_but_navigation_shows_loading(self):
        import numpy as np

        self.controller.preview_load_requested.disconnect(self.controller.preview_load_worker.process)
        self.controller._requested_file_path = "scan.arw"
        self.controller.state.last_metrics["base_positive"] = np.ones((4, 4, 3), dtype=np.float32)
        loading, decode, repaint = (MagicMock() for _ in range(3))
        self.controller.loading_started.connect(loading)
        self.controller.preview_load_requested.connect(decode)
        self.controller.image_updated.connect(repaint)

        for _ in range(2):
            self.controller.load_file("scan.arw", preserve_zoom=True)
            self.assertFalse(decode.call_args.args[0].use_splash)
        loading.assert_not_called()
        repaint.assert_not_called()

        self.controller.load_file("next.arw", preserve_zoom=True)
        loading.assert_called_once()
        self.assertTrue(decode.call_args.args[0].use_splash)

    def test_slow_reload_arms_the_spinner_late(self):
        """keep_preview suppresses the spinner so a fast reload doesn't flicker, but a
        reload still in flight past the backstop delay must show one — otherwise a slow
        decode looks identical to nothing happening."""
        from negpy.desktop.controller import _KEEP_PREVIEW_SPINNER_DELAY_MS
        import numpy as np

        self.controller.preview_load_requested.disconnect(self.controller.preview_load_worker.process)
        self.controller._requested_file_path = "scan.arw"
        self.controller.state.last_metrics["base_positive"] = np.ones((4, 4, 3), dtype=np.float32)
        loading = MagicMock()
        self.controller.loading_started.connect(loading)

        self.controller.load_file("scan.arw", preserve_zoom=True)
        loading.assert_not_called()

        QTest.qWait(_KEEP_PREVIEW_SPINNER_DELAY_MS + 100)
        loading.assert_called_once()

    def test_reload_that_finishes_before_the_backstop_never_shows_the_spinner(self):
        from negpy.desktop.controller import _KEEP_PREVIEW_SPINNER_DELAY_MS
        import numpy as np

        self.controller.preview_load_requested.disconnect(self.controller.preview_load_worker.process)
        self.controller._requested_file_path = "scan.arw"
        self.controller.state.last_metrics["base_positive"] = np.ones((4, 4, 3), dtype=np.float32)
        loading = MagicMock()
        self.controller.loading_started.connect(loading)

        self.controller.load_file("scan.arw", preserve_zoom=True)
        self.controller._foreground_preview_generation = None  # decode already landed

        QTest.qWait(_KEEP_PREVIEW_SPINNER_DELAY_MS + 100)
        loading.assert_not_called()

    def test_lens_toggle_repaints_live_cached_texture_before_decode(self):
        from negpy.infrastructure.gpu.resources import GPUTexture

        self.controller.preview_load_requested.disconnect(self.controller.preview_load_worker.process)
        state = self.controller.state
        state.current_file_path = "scan.arw"
        state.current_file_hash = "scan"
        state.uploaded_files = [{"path": "scan.arw", "hash": "scan"}]
        self.controller._requested_file_path = state.current_file_path
        cached, outgoing = MagicMock(spec=GPUTexture), MagicMock(spec=GPUTexture)
        self.controller._render_memo.store("scan", "off", {"base_positive": cached})
        state.last_metrics["base_positive"] = outgoing
        self.controller._last_render_identity = ("scan", "on", None)
        events = []
        self.controller.image_updated.connect(lambda: events.append(("paint", state.last_metrics["base_positive"])))
        self.controller.preview_load_requested.connect(lambda task: events.append(("decode", task.file_path)))

        with patch.object(self.controller, "_render_memo_key", return_value="off"):
            self.controller.load_file(state.current_file_path, preserve_zoom=True)

        self.assertEqual(events, [("paint", cached), ("decode", "scan.arw")])
        cached.destroy.assert_not_called()
        outgoing.destroy.assert_not_called()
        self.assertIs(self.controller._render_memo.get("scan", "on")["base_positive"], outgoing)

        stale_metrics = {"source_hash": "scan", "memo_key": "on", "base_positive": outgoing}
        metrics_available = MagicMock()
        self.controller.metrics_available.connect(metrics_available)
        self.controller._on_render_finished(outgoing, stale_metrics)
        self.controller._on_metrics_updated(stale_metrics)

        self.assertEqual(events, [("paint", cached), ("decode", "scan.arw")])
        self.assertIs(state.last_metrics["base_positive"], cached)
        metrics_available.assert_not_called()

    def test_a_render_from_before_a_photo_is_loaded_is_not_shown(self):
        """The load frees its texture. Back on the same photo, its key would fit again."""
        self.controller.preview_load_requested.disconnect(self.controller.preview_load_worker.process)
        self.controller.state.current_file_hash = "scan"
        before = {"source_hash": "scan", "turn_gen": self.controller._geometry_turn_gen}
        self.assertFalse(self.controller._renders_another_frame(before))
        self.controller.load_file("scan.arw")
        self.assertTrue(self.controller._renders_another_frame(before))

    def test_a_dropped_print_leaves_the_name_of_the_one_on_screen(self):
        """The photo is filed under it on the way out, and would open with an older picture."""
        self.controller.state.current_file_hash = "scan"
        for dropped, name in ((True, "on screen"), (False, "edit now")):
            self.controller._last_render_identity = ("scan", "on screen", None)
            bounds = SimpleNamespace(floors=(0.1, 0.1, 0.1), ceils=(0.9 + dropped, 0.9, 0.9))
            with patch.object(self.controller, "_render_memo_key", return_value="edit now"):
                self.controller._on_metrics_updated({"source_hash": "scan", "log_bounds": bounds, "dropped": dropped})
            self.assertEqual(self.controller._last_render_identity[1], name)

    def test_preview_load_defers_neighbor_prefetch_until_render_finishes(self):
        self.controller._requested_file_path = "/tmp/a.dng"
        self.controller.request_render = MagicMock()
        self.controller._schedule_prefetch_neighbors = MagicMock()

        self.controller._on_preview_loaded("/tmp/a.dng", object(), (10, 20), "", None, "")

        self.controller.request_render.assert_called_once_with()
        self.controller._schedule_prefetch_neighbors.assert_not_called()
        self.assertEqual(self.controller._neighbor_prefetch_generation, self.controller._prefetch_gen)

    def test_vram_capped_message_shown_when_the_setting_is_on(self):
        self.controller._requested_file_path = "scan.arw"
        self.controller.session.repo.get_global_setting.return_value = True
        self.controller.set_status = MagicMock()

        self.controller._on_hq_preview_vram_capped("scan.arw", 6144)

        self.controller.set_status.assert_called_once()

    def test_vram_capped_message_hidden_when_the_setting_is_off(self):
        """The status message is optional; the downsampling that triggered it (see
        preview_manager._load_from_open_raw) is not affected by this setting at all."""
        self.controller._requested_file_path = "scan.arw"
        self.controller.session.repo.get_global_setting.return_value = False
        self.controller.set_status = MagicMock()

        self.controller._on_hq_preview_vram_capped("scan.arw", 6144)

        self.controller.set_status.assert_not_called()

    def test_vram_capped_message_hidden_when_gpu_acceleration_is_off(self):
        """A CPU render never touches the capped GPU texture, so the message is moot."""
        self.controller._requested_file_path = "scan.arw"
        self.controller.state.gpu_enabled = False
        self.controller.session.repo.get_global_setting.return_value = True
        self.controller.set_status = MagicMock()

        self.controller._on_hq_preview_vram_capped("scan.arw", 6144)

        self.controller.set_status.assert_not_called()

    def test_foreground_render_queue_blocks_neighbor_prefetch(self):
        self.controller._foreground_preview_generation = None
        self.controller._neighbor_prefetch_generation = self.controller._prefetch_gen
        self.controller._is_rendering = True
        self.controller._pending_render_task = object()
        self.controller._schedule_prefetch_neighbors = MagicMock()

        self.controller._continue_background_work()

        self.controller._schedule_prefetch_neighbors.assert_not_called()

    def test_only_one_neighbor_prefetch_is_dispatched_at_a_time(self):
        first = MagicMock(generation=4)
        second = MagicMock(generation=4)
        controller = MagicMock()
        controller._foreground_work_active.return_value = False
        controller._prefetch_in_flight = []
        controller._prefetch_wave_tasks = []
        controller._neighbor_prefetch_queue = [first, second]

        AppController._start_next_neighbor_prefetch(controller)
        AppController._start_next_neighbor_prefetch(controller)

        controller.prefetch_load_requested.emit.assert_called_once_with(first)
        self.assertEqual(controller._neighbor_prefetch_queue, [second])

    def test_neighbor_prefetch_protects_the_selected_frame_cache_entry(self):
        self.controller.session.repo.load_file_settings.return_value = None
        self.controller._half_slice_for_asset = MagicMock(return_value=None)
        asset = {"path": "/tmp/neighbor.dng", "hash": "neighbor"}

        task = self.controller._neighbor_prefetch_task(asset, generation=4, protected_file_hashes=("selected",))

        self.assertIsNotNone(task)
        self.assertEqual(task.protected_file_hashes, ("selected",))

    def test_neighbor_prefetch_carries_the_config_for_its_base_read(self):
        from negpy.domain.models import WorkspaceConfig

        cfg = WorkspaceConfig()
        self.controller.session.repo.load_file_settings.return_value = None
        self.controller.session.config_for_asset = MagicMock(return_value=cfg)
        self.controller.film_base_for = MagicMock(return_value=None)
        self.controller._half_slice_for_asset = MagicMock(return_value=None)
        asset = {"path": "/tmp/neighbor.dng", "hash": "neighbor"}

        task = self.controller._neighbor_prefetch_task(asset, generation=4, protected_file_hashes=())
        self.assertIs(task.base_settings, cfg)

        self.controller.film_base_for.return_value = (-0.3, -0.3, -0.3)
        task = self.controller._neighbor_prefetch_task(asset, generation=4, protected_file_hashes=())
        self.assertIsNone(task.base_settings)

        self.controller.film_base_for.return_value = None
        self.controller._half_slice_for_asset.return_value = (1, 0.5, None, 0.0, "x")
        task = self.controller._neighbor_prefetch_task(asset, generation=4, protected_file_hashes=())
        self.assertIsNone(task.base_settings)

    def test_second_neighbor_prefetch_protects_the_first_neighbor(self):
        state = self.controller.state
        state.uploaded_files = [
            {"path": "/tmp/previous.dng", "hash": "previous"},
            {"path": "/tmp/selected.dng", "hash": "selected"},
            {"path": "/tmp/next.dng", "hash": "next"},
        ]
        state.selected_file_idx = 1
        self.controller._prefetch_gen = 4
        self.controller.session.repo.load_file_settings.return_value = None
        self.controller.session.asset_model = MagicMock()
        self.controller.session.asset_model.visible_actual_indices_ordered.return_value = [0, 1, 2]
        self.controller._half_slice_for_asset = MagicMock(return_value=None)
        self.controller._start_next_neighbor_prefetch = MagicMock()

        with patch("negpy.desktop.controller.GPUDevice.get", return_value=SimpleNamespace(is_integrated=False)):
            self.controller._prepare_neighbor_prefetch(4)

        first, second = self.controller._neighbor_prefetch_queue
        self.assertEqual(first.protected_file_hashes, ("selected",))
        self.assertEqual(second.protected_file_hashes, ("selected", "previous"))

    def test_hq_preview_without_a_spare_hq_slot_warms_no_neighbor(self):
        from negpy.kernel.system.config import APP_CONFIG

        state = self.controller.state
        state.uploaded_files = [
            {"path": "/tmp/previous.dng", "hash": "previous"},
            {"path": "/tmp/selected.dng", "hash": "selected"},
            {"path": "/tmp/next.dng", "hash": "next"},
        ]
        state.selected_file_idx = 1
        self.controller._prefetch_gen = 4
        self.controller.session.repo.load_file_settings.return_value = None
        self.controller.session.asset_model = MagicMock()
        self.controller.session.asset_model.visible_actual_indices_ordered.return_value = [0, 1, 2]
        self.controller._half_slice_for_asset = MagicMock(return_value=None)
        self.controller._start_next_neighbor_prefetch = MagicMock()

        with (
            patch("negpy.desktop.controller.GPUDevice.get", return_value=SimpleNamespace(is_integrated=False)),
            patch.object(APP_CONFIG, "preview_cache_max_full_res_entries", 2),
        ):
            state.hq_preview = True
            self.controller._prepare_neighbor_prefetch(4)
            self.assertEqual(self.controller._neighbor_prefetch_queue, [])
            self.controller._start_next_neighbor_prefetch.assert_called_once()

            state.hq_preview = False
            self.controller._prepare_neighbor_prefetch(4)
            self.assertEqual([t.file_hash for t in self.controller._neighbor_prefetch_queue], ["previous", "next"])
            self.assertFalse(any(t.full_resolution for t in self.controller._neighbor_prefetch_queue))

        with (
            patch("negpy.desktop.controller.GPUDevice.get", return_value=SimpleNamespace(is_integrated=False)),
            patch.object(APP_CONFIG, "preview_cache_max_full_res_entries", 3),
        ):
            state.hq_preview = True
            self.controller._prepare_neighbor_prefetch(4)
            self.assertEqual([t.file_hash for t in self.controller._neighbor_prefetch_queue], ["previous", "next"])
            self.assertTrue(all(t.full_resolution for t in self.controller._neighbor_prefetch_queue))

    def test_neighbor_prefetch_skips_a_diptych_whose_split_is_not_saved(self):
        from negpy.domain.models import WorkspaceConfig

        cfg = WorkspaceConfig()
        self.controller.session.repo.load_file_settings.return_value = None
        self.controller.session.config_for_asset = MagicMock(return_value=cfg)
        self.controller.film_base_for = MagicMock(return_value=None)
        self.controller._half_slice_for_asset = MagicMock(return_value=None)
        self.controller.diptych_pair = MagicMock(return_value=(cfg, cfg))
        self.controller.half_frame_override = MagicMock(return_value=None)
        self.controller.half_frame_profile = MagicMock(return_value=None)
        asset = {"path": "/tmp/diptych.dng", "hash": "dip", "diptych": True}

        with patch("negpy.services.assets.half_frame.detect_split_axis_for_file") as detect:
            self.assertIsNone(self.controller._neighbor_prefetch_task(asset, generation=4, protected_file_hashes=()))
            detect.assert_not_called()

            # With the roll's profile saved, the neighbor warms the half-0 slice the foreground reads.
            self.controller.half_frame_profile.return_value = {
                "crop_rect": [0.1, 0.0, 0.9, 1.0],
                "split_x": 0.4,
                "gutter_thickness": 0.05,
                "split_axis": "x",
            }
            task = self.controller._neighbor_prefetch_task(asset, generation=4, protected_file_hashes=())
            detect.assert_not_called()

        self.assertIsNotNone(task)
        info, _pair = self.controller._diptych_task(asset)
        self.assertEqual(task.half_slice, self.controller._half_slice_for_diptych(info))
        self.assertEqual(task.half_slice, (0, 0.4, (0.1, 0.0, 0.9, 1.0), 0.05, "x"))

    def test_neighbor_prefetch_admits_trichrome_triplets_and_skips_stitches(self):
        from dataclasses import replace
        from negpy.domain.models import WorkspaceConfig
        from negpy.features.rgbscan.models import RgbScanConfig

        rgb_cfg = RgbScanConfig(enabled=True, green_path="/tmp/g.arw", blue_path="/tmp/b.arw", align=True)
        cfg = replace(WorkspaceConfig(), rgbscan=rgb_cfg)
        self.controller.session.repo.load_file_settings.return_value = None
        self.controller.session.config_for_asset = MagicMock(return_value=cfg)
        self.controller.film_base_for = MagicMock(return_value=None)

        triplet = {"path": "/tmp/r.arw", "hash": "trip", "green_path": "/tmp/g.arw", "blue_path": "/tmp/b.arw"}
        task = self.controller._neighbor_prefetch_task(triplet, generation=2, protected_file_hashes=("sel",))
        self.assertIsNotNone(task)
        self.assertEqual(task.rgbscan, rgb_cfg)
        self.assertIsNone(task.half_slice)

        stitch = {"path": "/tmp/p1.arw", "hash": "st", "stitch_paths": ["/tmp/p1.arw", "/tmp/p2.arw"]}
        self.assertIsNone(self.controller._neighbor_prefetch_task(stitch, generation=2, protected_file_hashes=()))

        # Unvisited sticky-linear-raw triplet uses hydrated config's linear_raw so prefetch key matches foreground open.
        linear_cfg = replace(cfg, process=replace(cfg.process, linear_raw=True))
        self.controller.session.config_for_asset.return_value = linear_cfg
        linear_task = self.controller._neighbor_prefetch_task(triplet, generation=3, protected_file_hashes=("sel",))
        self.assertFalse(linear_task.use_camera_wb)

        # Overlapping prefetch generations completing out of order clear in-flight state cleanly.
        from negpy.desktop.workers.render import PreviewLoadTask

        t_gen1 = PreviewLoadTask(
            file_path="/tmp/g1.arw", workspace_color_space="Adobe RGB", use_camera_wb=True, generation=1, for_cache_warm=True
        )
        t_gen2 = PreviewLoadTask(
            file_path="/tmp/g2.arw", workspace_color_space="Adobe RGB", use_camera_wb=True, generation=2, for_cache_warm=True
        )
        self.controller._foreground_preview_generation = None
        self.controller._is_rendering = False
        self.controller._pending_render_task = None
        with patch("negpy.desktop.controller.PREFETCH_WORKERS", 2):
            self.controller._neighbor_prefetch_queue = [t_gen1]
            self.controller._start_next_neighbor_prefetch()
            self.controller._neighbor_prefetch_queue = [t_gen2]
            self.controller._start_next_neighbor_prefetch()
        self.controller._on_neighbor_prefetch_finished(2, "/tmp/g2.arw")
        self.assertEqual(self.controller._prefetch_in_flight, [(1, "/tmp/g1.arw", False)])
        self.controller._on_neighbor_prefetch_finished(1, "/tmp/g1.arw")
        self.assertEqual(self.controller._prefetch_in_flight, [])

    def test_render_does_not_wait_for_a_running_neighbor_prefetch(self):
        import numpy as np

        emitted = []
        self.controller.render_requested.connect(emitted.append)
        self.controller.state.preview_raw = np.zeros((4, 4, 3), dtype=np.float32)
        self.controller._prefetch_in_flight = [(self.controller._prefetch_gen, "/tmp/neighbor.arw", False)]

        self.controller.request_render()

        self.assertEqual(len(emitted), 1)
        self.assertTrue(self.controller._is_rendering)
        self.assertIsNone(self.controller._pending_render_task)

    def test_a_drag_reads_metrics_back_but_an_override_does_not(self):
        import numpy as np

        from negpy.domain.models import WorkspaceConfig

        emitted = []
        self.controller.render_requested.connect(emitted.append)
        self.controller.state.preview_raw = np.zeros((4, 4, 3), dtype=np.float32)

        self.controller.request_render(readback_metrics=False)
        self.controller._is_rendering = False
        self.controller.request_render(readback_metrics=False, config_override=WorkspaceConfig())

        drag, override = emitted
        self.assertTrue(drag.interactive)
        self.assertTrue(drag.readback_metrics)
        self.assertFalse(override.readback_metrics)

    def test_the_next_drag_frame_renders_while_the_panels_take_this_one(self):
        order = []
        self.controller.render_requested.connect(lambda task: order.append("render"))
        self.controller.image_updated.connect(lambda: order.append("panels"))
        state = self.controller.state
        state.preview_raw = np.zeros((4, 4, 3), dtype=np.float32)
        self.controller._update_thumbnail_from_state = MagicMock()

        def finish(metrics, *, drag=True):
            self.controller._is_rendering = True
            self.controller.request_render(readback_metrics=not drag)
            order.clear()
            self.controller._on_render_finished(None, metrics)
            self.assertIsNone(self.controller._pending_render_task)
            self.assertTrue(self.controller._is_rendering)
            return list(order)

        self.assertEqual(finish({"interactive": True}), ["render", "panels"])
        self.assertEqual(finish({}), ["panels", "render"])
        self.assertEqual(finish({"interactive": True}, drag=False), ["panels", "render"])
        state.compare_mode = True
        self.assertEqual(finish({"interactive": True}), ["panels", "render"])

    def test_stale_prefetch_finish_starts_the_next_queued_prefetch(self):
        from negpy.desktop.workers.render import PreviewLoadTask

        queued = PreviewLoadTask(
            file_path="/neighbor.dng",
            workspace_color_space="Adobe RGB",
            use_camera_wb=True,
            generation=5,
            for_cache_warm=True,
        )
        self.controller._neighbor_prefetch_queue = [queued]
        self.controller._prefetch_in_flight = [(3, "/abandoned.dng", False)]
        self.controller._prefetch_gen = 5  # the click that rebuilt the queue bumped it
        self.controller._foreground_preview_generation = None
        self.controller._is_rendering = False
        self.controller._pending_render_task = None
        emitted = []
        self.controller.prefetch_load_requested.connect(emitted.append)

        self.controller._on_neighbor_prefetch_finished(3, "/abandoned.dng")

        self.assertEqual(emitted, [queued])
        self.assertEqual(self.controller._prefetch_in_flight, [(5, "/neighbor.dng", False)])

    def test_decode_failure_badges_file_and_success_clears_it(self):
        self.mock_session_manager.asset_model = MagicMock()
        state = self.mock_session_manager.state
        state.uploaded_files = [{"name": "a.dng", "path": "/tmp/a.dng", "hash": "h1"}]

        self.controller._on_preview_load_failed("/tmp/a.dng", "decode boom")
        self.assertEqual(state.uploaded_files[0]["decode_failed"], "decode boom")

        # A later successful load clears the badge even when the frame is no longer
        # the requested one (the handler prefix runs before the early return).
        self.controller._requested_file_path = "/tmp/other.dng"
        self.controller._on_preview_loaded("/tmp/a.dng", None, (0, 0), "", None, "")
        self.assertNotIn("decode_failed", state.uploaded_files[0])

    def test_normalization_finished_uses_hydrated_base_not_active_edit(self):
        """P0-5 Variant A: a frame with no saved edits must take its per-asset hydrated
        config as the write base, never the active frame's crop/heals/local sections."""
        from negpy.domain.models import GeometryConfig, RetouchConfig

        state = self.mock_session_manager.state
        state.uploaded_files = [
            {"name": "a.dng", "path": "/tmp/a.dng", "hash": "hash1"},
            {"name": "b.dng", "path": "/tmp/b.dng", "hash": "hash2"},
        ]
        state.current_file_hash = "hash1"
        state.config = replace(
            WorkspaceConfig(),
            geometry=GeometryConfig(crop_rect=(0.1, 0.1, 0.9, 0.9)),
            retouch=RetouchConfig(manual_dust_spots=[(0.5, 0.5, 3)]),
        )
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()

        with patch.object(self.controller, "_end_batch"), patch.object(self.controller, "request_render"):
            self.controller._on_normalization_finished((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), [])

        saved = {c.args[0]: c.args[1] for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertIn("hash2", saved)
        self.assertIsNone(saved["hash2"].geometry.crop_rect)
        self.assertEqual(saved["hash2"].retouch.manual_dust_spots, [])
        # Baseline still broadcast onto the fresh frame.
        self.assertTrue(saved["hash2"].process.use_luma_average)
        self.mock_session_manager.config_for_asset.assert_any_call(state.uploaded_files[1])

    def test_write_edit_sidecars_uses_hydrated_base_not_active_edit(self):
        """A frame with no saved edit must get its own hydrated config written to its
        sidecar, never the active frame's edit (which load_or_promote would later promote
        into that file's persistent DB row)."""
        from negpy.domain.models import GeometryConfig

        state = self.mock_session_manager.state
        state.config = replace(state.config, geometry=GeometryConfig(crop_rect=(0.1, 0.1, 0.9, 0.9)))
        hydrated = WorkspaceConfig()
        self.mock_session_manager.config_for_asset.return_value = hydrated
        frame = {"name": "b.dng", "path": "/tmp/b.dng", "hash": "hash2"}

        with (
            patch("negpy.desktop.controller.load_or_promote", return_value=None),
            patch("negpy.desktop.controller.write_sidecar") as mock_write,
        ):
            written, failed, skipped = self.controller._write_edit_sidecars([frame])

        self.assertEqual((written, failed, skipped), (1, 0, 0))
        self.mock_session_manager.config_for_asset.assert_called_once_with(frame)
        params = mock_write.call_args.args[1]
        self.assertIs(params, hydrated)
        self.assertIsNone(params.geometry.crop_rect)

    def test_write_edit_sidecars_skips_forks_and_composites(self):
        """Their path is the shared frame's, so a sidecar there would replace that frame's edit."""
        frames = [
            {"name": "b.dng", "path": "/tmp/b.dng", "hash": "hash2#roll:r1"},
            {"name": "a.tif", "path": "/tmp/a.tif", "hash": "h#stitch", "stitch_paths": ["/tmp/a.tif", "/tmp/c.tif"]},
            {"name": "a.tif", "path": "/tmp/a.tif", "hash": "h#hdr", "hdr_paths": ["/tmp/a.tif", "/tmp/d.tif"]},
        ]
        with (
            patch("negpy.desktop.controller.load_or_promote", return_value=None) as mock_load,
            patch("negpy.desktop.controller.write_sidecar") as mock_write,
        ):
            result = self.controller._write_edit_sidecars(frames)

        self.assertEqual(result, (0, 0, 3))
        mock_load.assert_not_called()
        mock_write.assert_not_called()

    def test_discovery_promotes_sidecars_before_adding_files(self):
        state = self.mock_session_manager.state
        state.uploaded_files = []
        order = []
        self.mock_session_manager.add_files.side_effect = lambda *_a, **_k: order.append("add")
        self.mock_session_manager.asset_model = MagicMock()
        self.controller.generate_missing_thumbnails = MagicMock()
        discovered = [{"name": "a", "path": "/a.dng", "hash": "h1"}]

        with patch("negpy.desktop.controller.promote_sidecars", side_effect=lambda *_a: order.append("promote")) as mock_promote:
            self.controller._on_discovery_finished(discovered)

        mock_promote.assert_called_once_with(self.mock_session_manager.repo, discovered)
        self.assertEqual(order[:2], ["promote", "add"])

    def _wire_repo_store(self) -> dict:
        """Backs the mocked repo's global settings with a real dict, so a roll write
        is readable back through rolls.py's own read/write helpers. Also makes
        update_config actually write state.config, like the real session does
        (session.py's own update_config sets it synchronously) -- needed by anything
        that reads state.config right back after applying an edit, such as
        _lock_roll_card's own divergence check."""
        store: dict = {}
        self.controller.session.repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
        self.controller.session.repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)
        self.mock_session_manager.asset_model = MagicMock()
        state = self.mock_session_manager.state
        self.mock_session_manager.update_config.side_effect = lambda cfg, **kwargs: setattr(state, "config", cfg)
        return store

    def test_set_roll_default_with_no_active_roll_falls_back_to_a_per_frame_edit(self):
        state = self.mock_session_manager.state
        state.active_roll_id = None
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"

        self.controller.set_roll_default("sensor", hue_trim=2.5)

        cfg, kwargs = self.mock_session_manager.update_config.call_args
        self.assertEqual(cfg[0].process.hue_trim, 2.5)
        self.assertTrue(kwargs["persist"])

    def test_set_roll_default_locks_the_card_the_instant_it_changes(self):
        """Editing is a plain per-frame write now -- the roll's shared defaults are
        never touched here, only by apply_roll_cards_to_roll()."""
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"

        self.controller.set_roll_default("sensor", hue_trim=2.5)

        self.assertEqual(rolls.roll_defaults(self.controller.session.repo, roll_id), {})
        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, "h1"), {"sensor"})
        cfg, kwargs = self.mock_session_manager.update_config.call_args
        self.assertEqual(cfg[0].process.hue_trim, 2.5)
        self.assertTrue(kwargs["persist"])

    def test_a_raw_decode_edited_back_to_the_rolls_decode_unlocks(self):
        from negpy.services.assets import rolls

        self._wire_repo_store()
        repo = self.controller.session.repo
        roll_id = rolls.create_virtual_roll(repo, "Portra", [])
        rolls.set_roll_defaults(repo, roll_id, highlight_reconstruction=2)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"
        state.current_file_path = "/a.dng"
        state.selected_file_idx = 0
        state.config = replace(state.config, process=replace(state.config.process, highlight_reconstruction=2))

        self.controller.set_roll_default("demosaic", highlight_reconstruction=0)
        self.assertEqual(rolls.frame_override_cards(repo, roll_id, "h1"), {"demosaic"})
        self.controller.set_roll_default("demosaic", highlight_reconstruction=2)

        self.assertEqual(rolls.frame_override_cards(repo, roll_id, "h1"), set())

    def _frame_in_empty_roll(self) -> str:
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"
        state.selected_file_idx = 0
        state.config = replace(state.config, process=replace(state.config.process, linear_raw=True))
        return roll_id

    def test_an_edit_back_on_a_roll_with_no_value_for_the_card_unlocks(self):
        from negpy.services.assets import rolls

        roll_id = self._frame_in_empty_roll()
        repo = self.controller.session.repo

        self.controller.set_roll_default("demosaic", demosaic_export=DemosaicMode.DCB)
        self.assertEqual(rolls.frame_override_cards(repo, roll_id, "h1"), {"demosaic"})
        self.controller.set_roll_default("demosaic", highlight_reconstruction=3)
        self.controller.set_roll_default("demosaic", demosaic_export=DemosaicMode.AUTO)
        self.assertEqual(rolls.frame_override_cards(repo, roll_id, "h1"), {"demosaic"})
        self.controller.set_roll_default("demosaic", highlight_reconstruction=0)

        self.assertEqual(rolls.frame_override_cards(repo, roll_id, "h1"), set())

    def test_a_metadata_edit_back_on_a_roll_with_no_value_for_the_card_unlocks(self):
        from negpy.services.assets import rolls

        roll_id = self._frame_in_empty_roll()
        repo = self.controller.session.repo
        state = self.mock_session_manager.state

        def write_city(city: str) -> None:
            before = state.config
            state.config = replace(before, metadata=replace(before.metadata, location_city=city))
            self.controller.sync_metadata_card_locks(before)

        original = state.config.metadata.location_city
        write_city("Gdansk")
        self.assertEqual(rolls.frame_override_cards(repo, roll_id, "h1"), {"metadata_capture"})
        write_city(original)

        self.assertEqual(rolls.frame_override_cards(repo, roll_id, "h1"), set())

    def test_an_undone_push_gives_the_lock_its_baseline_back(self):
        from negpy.services.assets import rolls

        roll_id = self._frame_in_empty_roll()
        repo = self.controller.session.repo
        self.controller.set_roll_default("demosaic", demosaic_export=DemosaicMode.DCB)
        baselines = {"demosaic": rolls.frame_baseline(repo, roll_id, "h1", "demosaic")}
        snapshot = rolls.roll_fields_snapshot(repo, roll_id, rolls.card_fields("demosaic"))
        rolls.set_roll_defaults(repo, roll_id, **self.controller._card_values(self.mock_session_manager.state.config, "demosaic"))
        rolls.set_frame_override(repo, roll_id, "h1", "demosaic", False)

        self.controller._restore_roll_push(roll_id, "h1", baselines, snapshot)
        self.controller.set_roll_default("demosaic", demosaic_export=DemosaicMode.AUTO)

        self.assertEqual(rolls.frame_override_cards(repo, roll_id, "h1"), set())

    def _slide_roll(self, count: int = 4) -> str:
        """An open roll of *count* slides, h1 open, and one negative."""
        from negpy.services.assets import rolls

        self._wire_repo_store()
        session = self.mock_session_manager
        state = session.state
        files = [{"name": f"s{i}.tif", "path": f"/r/s{i}.tif", "hash": f"h{i}"} for i in range(1, count + 1)]
        files.append({"name": "neg.tif", "path": "/r/neg.tif", "hash": "neg"})
        roll_id = rolls.create_virtual_roll(session.repo, "Slides", [f["path"] for f in files])
        state.active_roll_id = roll_id
        state.uploaded_files = files
        state.current_file_hash = "h1"
        state.selected_file_idx = 0
        state.selected_indices = [0]
        state.config = _slide_config(WorkspaceConfig())
        session.asset_model.visible_actual_indices_ordered.return_value = list(range(len(files)))
        session.config_for_asset.side_effect = lambda f: WorkspaceConfig() if f["hash"] == "neg" else state.config
        session.write_frame_fields.return_value = []
        return roll_id

    def test_estimate_roll_reads_the_slides_of_the_roll_and_no_negative(self):
        self._slide_roll()
        self.controller.fade_roll_requested.disconnect(self.controller.fade_roll_worker.process)
        tasks = []
        self.controller.fade_roll_requested.connect(tasks.append)

        self.controller.estimate_fade_roll()

        self.assertEqual([info["hash"] for info, _ in tasks[0].frames], ["h1", "h2", "h3", "h4"])
        self.assertEqual(self.controller._active_batch, "fade_roll")
        self.controller._on_batch_cancelled("fade_roll")

    def test_estimate_roll_with_under_three_slides_says_so_and_starts_nothing(self):
        self._slide_roll(count=2)
        hints = []
        self.controller.fade_roll_hint.connect(lambda *args: hints.append(args))

        self.controller.estimate_fade_roll()

        self.assertTrue(hints and hints[0][0])
        self.assertIsNone(self.controller._active_batch)

    def test_estimate_roll_gives_the_roll_its_values_and_no_crossover(self):
        from negpy.desktop.workers.fade_roll import FadeRollResult
        from negpy.features.process.fade_roll import CrossoverPick
        from negpy.services.assets import rolls

        roll_id = self._slide_roll()
        repo = self.controller.session.repo
        changes = dict(
            fade_ratio_r=0.8, fade_ratio_g=0.9, fade_ratio_b=0.7, fade_density_shift=0.0, fade_auto_red=False, fade_white_anchor=False
        )
        hints = []
        self.controller.fade_roll_hint.connect(lambda *args: hints.append(args))
        self.controller._active_batch = "fade_roll"
        self.controller._fade_roll_target = roll_id

        self.controller._on_fade_roll_finished(
            FadeRollResult(
                changes=changes,
                read=4,
                counted=3,
                outliers=["s4.tif"],
                unread=["s5.tif"],
                crossover=CrossoverPick("s2.tif", True),
            )
        )

        defaults = rolls.roll_defaults(repo, roll_id)
        self.assertEqual({k: defaults[k] for k in changes}, changes)
        self.assertNotIn("fade_crossover_table", defaults)
        others, section, written = self.mock_session_manager.write_frame_fields.call_args.args
        self.assertEqual(([f["hash"] for f in others], section, written), (["h2", "h3", "h4"], "process", changes))
        text, suggestion, details = hints[0]
        self.assertIn("3 of 5", text)
        self.assertIn("s2.tif", suggestion)
        self.assertIn("s4.tif", details)
        self.assertIn("s5.tif", details)
        self.assertEqual(
            self.controller.roll_survivals(), {k: v for k, v in changes.items() if k.startswith(("fade_ratio", "fade_density"))}
        )

    def test_estimate_roll_that_ends_on_another_roll_writes_nothing(self):
        from negpy.desktop.workers.fade_roll import FadeRollResult
        from negpy.services.assets import rolls

        roll_id = self._slide_roll()
        repo = self.controller.session.repo
        other = rolls.create_virtual_roll(repo, "Other", [])
        self.controller._active_batch = "fade_roll"
        self.controller._fade_roll_target = roll_id
        self.mock_session_manager.state.active_roll_id = other

        self.controller._on_fade_roll_finished(FadeRollResult(changes={"fade_ratio_g": 0.9}, read=4, counted=4))

        self.assertNotIn("fade_ratio_g", rolls.roll_defaults(repo, roll_id))
        self.assertNotIn("fade_ratio_g", rolls.roll_defaults(repo, other))
        self.assertIsNone(self.controller._active_batch)
        self.mock_session_manager.write_frame_fields.assert_not_called()

    def test_share_crossover_gives_the_roll_the_table_and_names_its_frame(self):
        from negpy.services.assets import rolls

        roll_id = self._slide_roll()
        repo = self.controller.session.repo
        state = self.mock_session_manager.state
        state.config = replace(state.config, process=replace(state.config.process, fade_crossover=0.6))
        table = tuple(0.01 * i for i in range(16))

        self.controller.share_crossover(table, "space")

        defaults = rolls.roll_defaults(repo, roll_id)
        self.assertEqual(tuple(defaults["fade_crossover_table"]), table)
        self.assertEqual((defaults["fade_crossover"], defaults["fade_crossover_space"]), (0.6, "space"))
        self.assertEqual(self.controller.roll_crossover_source(), "s1.tif")

    def test_set_roll_default_matches_a_tuple_the_store_read_back_as_a_list(self):
        """The roll store is JSON, so crosstalk_matrix comes back as a list. Picking the roll's
        own crosstalk matrix again must still read as matching the roll."""
        from dataclasses import replace

        from negpy.services.assets import rolls

        self._wire_repo_store()
        repo = self.controller.session.repo
        roll_id = rolls.create_virtual_roll(repo, "Velvia", [])
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"
        matrix = (1.0, -0.05, -0.02, -0.04, 1.0, -0.08, -0.01, -0.1, 1.0)
        state.config = replace(
            WorkspaceConfig(), process=replace(WorkspaceConfig().process, crosstalk_profile="Portra 400", crosstalk_matrix=matrix)
        )
        stored = {name: list(v) if isinstance(v, tuple) else v for name, v in self.controller._card_values(state.config, "sensor").items()}
        rolls.set_roll_defaults(repo, roll_id, **stored)

        self.controller.set_roll_default("sensor", crosstalk_profile="Portra 400", crosstalk_matrix=matrix)

        self.assertEqual(rolls.frame_override_cards(repo, roll_id, "h1"), set())

    def test_a_camera_raw_fade_card_matches_a_roll_that_holds_no_white(self):
        """The roll keeps no camera RAW white, so the frame's own white is no divergence."""
        from dataclasses import replace

        from negpy.services.assets import rolls

        self._wire_repo_store()
        repo = self.controller.session.repo
        roll_id = rolls.create_virtual_roll(repo, "Velvia", [])
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.nef", "path": "/a.nef", "hash": "h1"}]
        state.current_file_hash = "h1"
        white = dict(fade_white_r=-0.5, fade_white_g=-0.45, fade_white_b=-0.6, fade_white_space="abc123")
        state.config = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, fade_ratio_g=0.8, **white))
        rolls.set_roll_defaults(repo, roll_id, **self.controller._card_values(state.config, "fade"))
        self.assertNotIn("fade_white_r", rolls.roll_defaults(repo, roll_id))

        self.controller.set_roll_default("fade", fade_ratio_g=0.8)

        self.assertEqual(rolls.frame_override_cards(repo, roll_id, "h1"), set())

    def test_a_scanner_frames_own_white_locks_the_fade_card_on_a_roll_with_no_white(self):
        """A scanner white is the roll's to share, so a frame's own white is a divergence; a camera RAW's is not."""
        from dataclasses import replace

        from negpy.services.assets import rolls

        self._wire_repo_store()
        repo = self.controller.session.repo
        roll_id = rolls.create_virtual_roll(repo, "Velvia", [])
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.tif", "path": "/a.tif", "hash": "h1"}]
        state.current_file_hash = "h1"
        rolls.set_roll_defaults(repo, roll_id, fade_ratio_r=1.0, fade_ratio_g=0.8, fade_ratio_b=1.0, fade_white_anchor=True)
        white = dict(fade_white_r=-0.05, fade_white_g=-0.1, fade_white_b=-0.3)
        for space, locked in (("", {"fade"}), ("abc123", set())):
            rolls.set_frame_override(repo, roll_id, "h1", "fade", False)
            process = replace(WorkspaceConfig().process, fade_ratio_g=0.8, fade_white_anchor=True, fade_white_space=space)
            state.config = replace(WorkspaceConfig(), process=process)

            self.controller.set_roll_default("fade", **white)

            self.assertEqual(rolls.frame_override_cards(repo, roll_id, "h1"), locked, space)

    def test_set_roll_default_writes_the_cards_own_config_section(self):
        """The Lens Correction card edits GeometryConfig, not ProcessConfig."""
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"

        self.controller.set_roll_default("lens", distortion_k1=0.02)

        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, "h1"), {"lens"})
        cfg, _kwargs = self.mock_session_manager.update_config.call_args
        self.assertEqual(cfg[0].geometry.distortion_k1, 0.02)

    def test_setting_the_crop_ratio_is_the_frames_own_edit(self):
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"

        self.controller.set_crop_ratio("5:4")

        self.assertEqual(self.mock_session_manager.update_config.call_args[0][0].geometry.autocrop_ratio, "5:4")
        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, "h1"), set())

    def _roll_with_one_frame(self):
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"
        self.controller.request_render = MagicMock()
        return rolls, roll_id

    def test_auto_crop_on_or_off_persists_on_the_frame_alone(self):
        rolls, roll_id = self._roll_with_one_frame()

        self.controller.apply_auto_crop()

        args, kwargs = self.mock_session_manager.update_config.call_args
        self.assertTrue(kwargs["persist"])
        self.assertTrue(args[0].geometry.crop_from_auto)
        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, "h1"), set())

    def test_a_settled_auto_crop_edit_drops_the_frames_cached_bounds(self):
        """The crop feeds the meter, so a settled change to what auto crop looks for
        must re-meter; a mid-drag preview must not."""
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"
        state.config = replace(state.config, process=replace(state.config.process, local_floors=(0.1, 0.1, 0.1)))

        self.controller.set_crop_settings(persist=False, autocrop_offset=7)
        self.assertEqual(self.mock_session_manager.update_config.call_args[0][0].process.local_floors, (0.1, 0.1, 0.1))

        self.controller.set_crop_settings(autocrop_offset=9)
        self.assertEqual(self.mock_session_manager.update_config.call_args[0][0].process.local_floors, (0.0, 0.0, 0.0))

    def test_set_roll_default_mid_drag_never_locks(self):
        """persist=False (a slider mid-drag) previews on the active frame only -- the
        lock only follows the settled value."""
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"

        self.controller.set_roll_default("sensor", persist=False, hue_trim=2.5)

        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, "h1"), set())
        cfg, kwargs = self.mock_session_manager.update_config.call_args
        self.assertEqual(cfg[0].process.hue_trim, 2.5)
        self.assertFalse(kwargs["persist"])

    def test_set_roll_default_does_not_relock_an_already_locked_card(self):
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        rolls.set_frame_override(self.controller.session.repo, roll_id, "h1", "sensor", locked=True)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"

        self.controller.set_roll_default("sensor", hue_trim=2.5)

        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, "h1"), {"sensor"})
        cfg, kwargs = self.mock_session_manager.update_config.call_args
        self.assertEqual(cfg[0].process.hue_trim, 2.5)
        self.assertTrue(kwargs["persist"])

    def test_set_roll_default_unlocks_when_edited_back_to_the_rolls_own_value(self):
        """Editing a value away and then back to what the roll already says is not a
        divergence -- the card must not stay marked This Frame Only just because it
        was touched in between. "film" (3 fields) rather than "sensor" (9): every
        field in the card needs its own roll default before a match is possible, and
        this keeps the fixture to exactly the fields under test."""
        from negpy.features.process.models import ProcessMode
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        rolls.set_roll_defaults(
            self.controller.session.repo,
            roll_id,
            process_mode=ProcessMode.C41,
            positive_source=False,
            slide_bw=False,
            source_encoding="auto",
        )
        rolls.set_frame_override(self.controller.session.repo, roll_id, "h1", "film", locked=True)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"

        self.controller.set_roll_default(
            "film", process_mode=ProcessMode.C41, positive_source=False, slide_bw=False, source_encoding="auto"
        )

        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, "h1"), set())

    def test_set_roll_default_stays_locked_while_still_diverged(self):
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        rolls.set_roll_defaults(self.controller.session.repo, roll_id, hue_trim=1.0)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"

        self.controller.set_roll_default("sensor", hue_trim=2.5)

        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, "h1"), {"sensor"})

    def test_set_process_mode_unlocks_when_switched_back_to_the_rolls_own_mode(self):
        from negpy.features.process.models import ProcessMode
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        rolls.set_roll_defaults(
            self.controller.session.repo,
            roll_id,
            process_mode=ProcessMode.C41,
            positive_source=False,
            slide_bw=False,
            source_encoding="auto",
        )
        rolls.set_frame_override(self.controller.session.repo, roll_id, "h2", "film", locked=True)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.current_file_hash = "h2"

        self.controller.set_process_mode(ProcessMode.C41)

        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, "h2"), set())

    def test_set_positive_source_unlocks_when_switched_back_to_the_rolls_own_value(self):
        from negpy.features.process.models import ProcessMode
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        rolls.set_roll_defaults(
            self.controller.session.repo, roll_id, process_mode=ProcessMode.E6, positive_source=True, slide_bw=False, source_encoding="auto"
        )
        rolls.set_frame_override(self.controller.session.repo, roll_id, "h2", "film", locked=True)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.current_file_hash = "h2"
        state.config = _slide_config(self.mock_session_manager.state.config)

        self.controller.set_positive_source(True)

        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, "h2"), set())

    def test_diverged_roll_cards_lists_locked_cards_in_a_fixed_order(self):
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        rolls.set_frame_override(self.controller.session.repo, roll_id, "h1", "process", locked=True)
        rolls.set_frame_override(self.controller.session.repo, roll_id, "h1", "sensor", locked=True)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.current_file_hash = "h1"

        self.assertEqual(self.controller.diverged_roll_cards(), ["sensor", "process"])

    def test_diverged_roll_cards_empty_without_an_active_roll(self):
        self._wire_repo_store()
        self.mock_session_manager.state.active_roll_id = None
        self.assertEqual(self.controller.diverged_roll_cards(), [])

    def test_apply_roll_card_pushes_only_that_card(self):
        """The card's own Roll button, not the Roll tab's Apply: another diverged card
        stays marked."""
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        for card in ("sensor", "lens"):
            rolls.set_frame_override(self.controller.session.repo, roll_id, "h1", card, locked=True)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"
        state.config = replace(state.config, process=replace(state.config.process, hue_trim=2.5))

        touched = self.controller.apply_roll_card("sensor")

        self.assertEqual(touched, 1)
        self.assertEqual(rolls.roll_defaults(self.controller.session.repo, roll_id)["hue_trim"], 2.5)
        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, "h1"), {"lens"})

    def test_undo_apply_to_roll_restores_the_roll_and_the_lock(self):
        from negpy.services.assets import rolls

        self._wire_repo_store()
        repo = self.controller.session.repo
        roll_id = rolls.create_virtual_roll(repo, "Portra", [])
        rolls.set_roll_defaults(repo, roll_id, hue_trim=1.0)
        rolls.set_frame_override(repo, roll_id, "h1", "sensor", locked=True)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": f"{h}.dng", "path": f"/{h}.dng", "hash": h} for h in ("h1", "h2")]
        state.current_file_hash = "h1"
        state.stale_thumbnails = set()
        state.config = replace(state.config, process=replace(state.config.process, hue_trim=2.5))
        before = rolls.roll_defaults(repo, roll_id)

        self._record_batches()
        self.controller.apply_roll_card("sensor")
        batch = self.mock_session_manager.last_batch
        self.assertEqual(batch.label, "Apply to Roll")
        state.stale_thumbnails.clear()
        rolls.set_roll_defaults(repo, roll_id, analysis_buffer=0.2)  # another card, written after the push
        batch.roll_undo()

        self.assertEqual(rolls.roll_defaults(repo, roll_id), {**before, "analysis_buffer": 0.2})
        self.assertEqual(rolls.frame_override_cards(repo, roll_id, "h1"), {"sensor"})
        self.assertEqual(state.stale_thumbnails, {asset_thumbnail_key(state.uploaded_files[1])})

    def test_undo_apply_to_roll_drops_a_field_the_roll_never_had(self):
        from negpy.services.assets import rolls

        self._wire_repo_store()
        repo = self.controller.session.repo
        roll_id = rolls.create_virtual_roll(repo, "Portra", [])
        rolls.set_frame_override(repo, roll_id, "h1", "lens", locked=True)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"

        self._record_batches()
        self.controller.apply_roll_card("lens")
        self.mock_session_manager.last_batch.roll_undo()

        self.assertEqual(rolls.roll_defaults(repo, roll_id), {})

    def _record_batches(self) -> None:
        """The real batch recorder on the mocked session."""
        import types

        from negpy.desktop.session import DesktopSessionManager

        session = self.mock_session_manager
        session._batch = None
        session.last_batch = None
        session.recording_batch = types.MethodType(DesktopSessionManager.recording_batch, session)

    def test_a_film_push_out_of_bw_restores_chroma_on_the_roll(self):
        from negpy.features.process.models import ProcessMode, with_process_mode
        from negpy.services.assets import rolls

        self._wire_repo_store()
        repo = self.controller.session.repo
        roll_id = rolls.create_virtual_roll(repo, "Portra", [])
        gray = replace(WorkspaceConfig(), lab=replace(WorkspaceConfig().lab, saturation=0.0))
        saved = {h: gray for h in ("h1", "h2", "h3", "h4")}
        repo.load_file_settings.side_effect = saved.get
        repo.save_file_settings.side_effect = lambda h, cfg, **kw: saved.__setitem__(h, cfg)
        self.mock_session_manager.config_for_asset.side_effect = lambda f: rolls.resolve_roll_config(
            repo, roll_id, f["hash"], saved[f["hash"]]
        )
        rolls.set_frame_override(repo, roll_id, "h4", "film", locked=True)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": f"{h}.dng", "path": f"/{h}.dng", "hash": h} for h in saved]
        state.current_file_hash = "h1"
        state.stale_thumbnails = set()

        def push(mode):
            state.config = with_process_mode(state.config, mode)
            rolls.set_frame_override(repo, roll_id, "h1", "film", locked=True)
            self.controller.apply_roll_card("film")

        state.config = gray
        push(ProcessMode.BW)
        self.assertEqual({h: c.lab.saturation for h, c in saved.items()}, dict.fromkeys(saved, 0.0))
        push(ProcessMode.C41)
        self.assertEqual({h: c.lab.saturation for h, c in saved.items()}, {"h1": 0.0, "h2": 1.0, "h3": 1.0, "h4": 0.0})

    def test_apply_roll_card_refreshes_the_thumbnails_of_frames_that_follow_the_roll(self):
        """A frame locked on the pushed card keeps its own value, so it is neither
        flagged stale nor re-rendered."""
        from negpy.services.assets import rolls

        self._wire_repo_store()
        repo = self.controller.session.repo
        roll_id = rolls.create_virtual_roll(repo, "Portra", [])
        rolls.set_frame_override(repo, roll_id, "h1", "sensor", locked=True)
        rolls.set_frame_override(repo, roll_id, "h3", "sensor", locked=True)
        rolls.set_frame_override(repo, roll_id, "h4", "lens", locked=True)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": f"{h}.dng", "path": f"/{h}.dng", "hash": h} for h in ("h1", "h2", "h3", "h4")]
        state.current_file_hash = "h1"
        state.stale_thumbnails = set()
        state.config = replace(state.config, process=replace(state.config.process, hue_trim=2.5))

        self.controller.apply_roll_card("sensor")

        self.mock_session_manager.frames_edited_offscreen.emit.assert_called_once_with(["h2", "h4"])
        self.assertEqual(state.stale_thumbnails, {asset_thumbnail_key(f) for f in state.uploaded_files if f["hash"] in ("h2", "h4")})

    def test_apply_roll_card_on_a_metadata_card_leaves_the_thumbnails_alone(self):
        from negpy.services.assets import rolls

        self._wire_repo_store()
        repo = self.controller.session.repo
        roll_id = rolls.create_virtual_roll(repo, "Portra", [])
        rolls.set_frame_override(repo, roll_id, "h1", "metadata_gear", locked=True)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": f"{h}.dng", "path": f"/{h}.dng", "hash": h} for h in ("h1", "h2")]
        state.current_file_hash = "h1"
        state.stale_thumbnails = set()

        self.assertEqual(self.controller.apply_roll_card("metadata_gear"), 1)
        self.mock_session_manager.frames_edited_offscreen.emit.assert_not_called()
        self.assertEqual(state.stale_thumbnails, set())

    def test_apply_roll_card_on_a_card_that_follows_the_roll_is_a_noop(self):
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"

        self.assertEqual(self.controller.apply_roll_card("sensor"), 0)
        self.assertEqual(rolls.roll_defaults(self.controller.session.repo, roll_id), {})

    def _roll_with_frame(self) -> str:
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.current_file_hash = "h1"
        state.selected_file_idx = 0
        return roll_id

    def test_reset_to_roll_unlocks_a_roll_card_and_takes_the_rolls_value(self):
        from negpy.services.assets import rolls

        roll_id = self._roll_with_frame()
        repo = self.controller.session.repo
        state = self.mock_session_manager.state
        rolls.set_roll_defaults(repo, roll_id, analysis_buffer=0.2)
        state.config = replace(state.config, process=replace(state.config.process, analysis_buffer=0.05))
        rolls.set_frame_override(repo, roll_id, "h1", "process", True)
        self.assertEqual(self.controller.roll_revert_cards(("process",)), {"process"})

        self.controller.revert_to_roll(("process",))

        self.assertEqual(state.config.process.analysis_buffer, 0.2)
        self.assertEqual(rolls.frame_override_cards(repo, roll_id, "h1"), set())
        self.assertEqual(self.controller.roll_revert_cards(("process",)), set())

    def test_reset_to_roll_on_film_mode_carries_the_modes_cast_removal(self):
        from negpy.features.process.models import ProcessMode, with_process_mode
        from negpy.services.assets import rolls

        roll_id = self._roll_with_frame()
        repo = self.controller.session.repo
        state = self.mock_session_manager.state
        rolls.set_roll_defaults(repo, roll_id, process_mode=ProcessMode.E6)
        rolls.set_frame_override(repo, roll_id, "h1", "film", True)
        before = state.config.exposure.cast_removal_strength
        expected = with_process_mode(state.config, ProcessMode.E6)

        self.controller.revert_to_roll(("film",))

        self.assertEqual(state.config.process.process_mode, ProcessMode.E6)
        self.assertEqual(state.config.exposure.cast_removal_strength, expected.exposure.cast_removal_strength)
        self.assertNotEqual(state.config.exposure.cast_removal_strength, before)

    def test_a_calibration_matrix_equal_to_the_rolls_does_not_lock(self):
        """A matrix read back from the roll store is nested lists; it still matches."""
        from negpy.services.assets import rolls

        roll_id = self._roll_with_frame()
        state = self.mock_session_manager.state
        matrix = ((1.0, 0.1, 0.0), (0.0, 1.0, 0.1), (0.1, 0.0, 1.0))
        state.config = replace(state.config, process=replace(state.config.process, crosstalk_matrix=matrix))
        stored = {name: getattr(state.config.process, name) for name in rolls.card_fields("sensor")}
        rolls.set_roll_defaults(self.controller.session.repo, roll_id, **{**stored, "crosstalk_matrix": [list(row) for row in matrix]})

        self.controller._lock_roll_card("sensor")

        self.assertNotIn("sensor", self.controller.locked_roll_cards())

    def test_resetting_several_cards_to_the_roll_is_one_edit(self):
        from negpy.services.assets import rolls

        roll_id = self._roll_with_frame()
        repo = self.controller.session.repo
        state = self.mock_session_manager.state
        rolls.set_roll_defaults(repo, roll_id, analysis_buffer=0.2, distortion_k1=0.05)
        rolls.set_frame_override(repo, roll_id, "h1", "process", True)
        rolls.set_frame_override(repo, roll_id, "h1", "lens", True)
        self.mock_session_manager.update_config.reset_mock()

        self.assertTrue(self.controller.can_revert_frame_to_roll())
        self.assertEqual(self.controller.revert_frame_to_roll(), 2)

        self.assertEqual(self.mock_session_manager.update_config.call_count, 1)
        self.assertEqual((state.config.process.analysis_buffer, state.config.geometry.distortion_k1), (0.2, 0.05))
        self.assertFalse(self.controller.can_revert_frame_to_roll())

    def test_a_card_reset_away_from_the_roll_locks_and_back_to_it_unlocks(self):
        """A card's Reset is an edit: a default unlike the roll's stays on reload."""
        from negpy.services.assets import rolls

        roll_id = self._roll_with_frame()
        repo = self.controller.session.repo
        rolls.set_roll_defaults(repo, roll_id, **self.controller._card_values(self.mock_session_manager.state.config, "process"))
        rolls.set_roll_defaults(repo, roll_id, analysis_buffer=0.2)

        self.controller.sync_roll_card_locks(("process",))
        self.assertIn("process", self.controller.locked_roll_cards())

        rolls.set_roll_defaults(repo, roll_id, analysis_buffer=self.mock_session_manager.state.config.process.analysis_buffer)
        self.controller.sync_roll_card_locks(("process",))
        self.assertNotIn("process", self.controller.locked_roll_cards())

    def test_a_roll_push_counts_the_frames_that_keep_their_own_value(self):
        from negpy.services.assets import rolls

        roll_id = self._roll_with_frame()
        repo = self.controller.session.repo
        state = self.mock_session_manager.state
        state.uploaded_files = state.uploaded_files + [{"name": "b.dng", "path": "/b.dng", "hash": "h2"}]
        rolls.set_frame_override(repo, roll_id, "h1", "process", True)
        rolls.set_frame_override(repo, roll_id, "h2", "process", True)
        self.controller.set_status = MagicMock()

        self.controller.apply_roll_card("process")

        self.assertEqual(self.controller.set_status.call_args[0][0], "Applied to the roll: Metering. Frames that keep their own value: 1")

    def test_measure_alone_keeps_the_frame_off_the_rolls_average(self):
        """With the roll on its average, Measure Alone locks the Roll Analysis card, or the
        roll's Use Average would come back on the next load."""
        from negpy.services.assets import rolls

        roll_id = self._roll_with_frame()
        rolls.set_roll_defaults(
            self.controller.session.repo, roll_id, use_luma_average=True, use_color_average=True, use_cast_average=False
        )
        state = self.mock_session_manager.state
        state.selected_indices = []
        state.config = replace(state.config, process=replace(state.config.process, use_luma_average=True, use_color_average=True))

        self.controller.reanalyze_selection()

        self.assertIn("baseline", self.controller.locked_roll_cards())

    def test_nothing_to_reset_to_the_roll(self):
        from negpy.services.assets import rolls

        roll_id = self._roll_with_frame()
        rolls.set_frame_override(self.controller.session.repo, roll_id, "h1", "process", True)
        self.mock_session_manager.update_config.reset_mock()

        # A locked card the roll holds no value for, and a frame card with no record.
        self.assertEqual(self.controller.roll_revert_cards(("process", "tone")), set())
        self.assertEqual(self.controller.revert_to_roll(("process", "tone")), 0)
        self.mock_session_manager.update_config.assert_not_called()

        self.mock_session_manager.state.active_roll_id = None
        self.assertEqual(self.controller.roll_revert_cards(("process", "tone")), set())

    def test_a_metadata_reset_to_the_roll_does_not_render(self):
        from negpy.services.assets import rolls

        roll_id = self._roll_with_frame()
        repo = self.controller.session.repo
        state = self.mock_session_manager.state
        rolls.set_roll_defaults(repo, roll_id, exposure_override="1/125 f/8")
        rolls.set_frame_override(repo, roll_id, "h1", "metadata_exposure", True)

        self.controller.revert_to_roll(("metadata_exposure",))

        self.assertEqual(state.config.metadata.exposure_override, "1/125 f/8")
        self.assertFalse(self.mock_session_manager.update_config.call_args.kwargs["render"])

    def test_locking_a_card_seeds_the_frames_own_row_then_sets_the_flag(self):
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        rolls.set_roll_defaults(self.controller.session.repo, roll_id, hue_trim=2.5)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.uploaded_files = [{"name": "a.dng", "path": "/a.dng", "hash": "h1"}]
        state.selected_file_idx = 0
        state.current_file_hash = "h1"
        state.config = rolls.resolve_roll_config(self.controller.session.repo, roll_id, "h1", state.config)

        self.controller.set_roll_card_locked("sensor", locked=True)

        cfg, kwargs = self.mock_session_manager.update_config.call_args
        self.assertEqual(cfg[0].process.hue_trim, 2.5)
        self.assertTrue(kwargs["persist"])
        self.assertFalse(kwargs["render"])
        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, "h1"), {"sensor"})

    def test_unlocking_a_card_reverts_to_the_rolls_current_value(self):
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        rolls.set_roll_defaults(self.controller.session.repo, roll_id, hue_trim=9.0)
        rolls.set_frame_override(self.controller.session.repo, roll_id, "h1", "sensor", locked=True)
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        asset = {"name": "a.dng", "path": "/a.dng", "hash": "h1"}
        state.uploaded_files = [asset]
        state.selected_file_idx = 0
        state.current_file_hash = "h1"
        self.mock_session_manager.config_for_asset.return_value = replace(state.config, process=replace(state.config.process, hue_trim=9.0))

        self.controller.set_roll_card_locked("sensor", locked=False)

        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, "h1"), set())
        self.mock_session_manager.config_for_asset.assert_called_once_with(asset)
        cfg, kwargs = self.mock_session_manager.update_config.call_args
        self.assertEqual(cfg[0].process.hue_trim, 9.0)
        self.assertFalse(kwargs["persist"])

    def test_roll_lock_state_is_keyed_on_the_unforked_hash(self):
        """A locked card is about this physical frame's relationship to the roll, not
        its current edit identity -- it must read the same locked whether the frame is
        showing its forked edit or the shared one."""
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.current_file_hash = rolls.roll_edit_hash("h1", roll_id)

        self.controller.set_roll_card_locked("sensor", locked=True)

        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, "h1"), {"sensor"})
        self.assertTrue(self.controller.roll_card_locked("sensor"))

    def test_switching_film_mode_on_a_roll_with_no_frame_loaded(self):
        """A lock belongs to a physical frame. An active roll holding no loaded frame
        still reaches every card edit, so the settle must find nothing to lock rather
        than key a lock on a missing hash."""
        from negpy.services.assets import rolls

        self._wire_repo_store()
        roll_id = rolls.create_virtual_roll(self.controller.session.repo, "Portra", [])
        state = self.mock_session_manager.state
        state.active_roll_id = roll_id
        state.current_file_hash = None

        self.controller.set_process_mode("c41")
        self.controller.set_roll_default("sensor", hue_trim=4.0)

        self.assertEqual(rolls.frame_override_cards(self.controller.session.repo, roll_id, ""), set())

    def test_thumbnail_miss_does_not_mark_source_unreadable(self):
        from PIL import Image

        from negpy.services.assets.thumbnails import asset_thumbnail_key

        self.mock_session_manager.asset_model = MagicMock()
        state = self.mock_session_manager.state
        state.uploaded_files = [
            {"name": "bad.dng", "path": "/tmp/bad.dng", "hash": "h1"},
            {"name": "good.dng", "path": "/tmp/good.dng", "hash": "h2"},
        ]
        keys = [asset_thumbnail_key(f) for f in state.uploaded_files]
        self.controller._apply_thumbnails({keys[1]: Image.new("RGB", (4, 4))})

        self.assertNotIn("decode_failed", state.uploaded_files[0])
        self.assertNotIn("decode_failed", state.uploaded_files[1])

    def test_a_thumbnail_that_cannot_decode_does_not_badge_its_source(self):
        """A PIL image decodes lazily, so a truncated cache entry raises on the UI
        thread, inside a Qt slot, where an exception ends the process."""
        from PIL import Image

        from negpy.services.assets.thumbnails import asset_thumbnail_key

        self.mock_session_manager.asset_model = MagicMock()
        state = self.mock_session_manager.state
        state.uploaded_files = [{"name": "cut.dng", "path": "/tmp/cut.dng", "hash": "h1"}]
        key = asset_thumbnail_key(state.uploaded_files[0])
        broken = MagicMock(spec=Image.Image, info={})
        broken.convert.side_effect = OSError("broken data stream when reading image file")
        self.controller._apply_thumbnails({key: broken})

        self.assertNotIn(key, state.thumbnails)
        self.assertNotIn("decode_failed", state.uploaded_files[0])

    def test_thumbnail_updates_do_not_badge_other_frames(self):
        from PIL import Image

        self.mock_session_manager.asset_model = MagicMock()
        state = self.mock_session_manager.state
        state.uploaded_files = [
            {"name": "a.dng", "path": "/tmp/a.dng", "hash": "h1"},
            {"name": "b.dng", "path": "/tmp/b.dng", "hash": "h2"},
        ]
        img = Image.new("RGB", (4, 4))
        self.controller._apply_thumbnails({"h1": img, "h2": img})
        self.assertNotIn("decode_failed", state.uploaded_files[0])

        # A second, narrower result must not badge frames absent from it.
        self.controller._apply_thumbnails({"h1": img})
        self.assertNotIn("decode_failed", state.uploaded_files[1])

    def test_batch_thumbnail_does_not_clobber_rendered(self):
        """A frame that already rendered on the canvas keeps its (correct, inverted)
        thumbnail even if the slower batch decode finishes afterward."""
        from PIL import Image

        self.mock_session_manager.asset_model = MagicMock()
        state = self.mock_session_manager.state
        state.uploaded_files = [{"name": "a.dng", "path": "/tmp/a.dng", "hash": "h1"}]
        rendered = Image.new("RGB", (4, 4), (255, 0, 0))
        placeholder = Image.new("RGB", (4, 4), (0, 255, 0))
        self.controller._on_rendered_thumbnail({"h1": rendered})
        self.controller._apply_thumbnails({"h1": placeholder})

        self.assertEqual(state.thumbnails["h1"].pixmap(4, 4).toImage().pixelColor(0, 0).red(), 255)

    def test_rendered_thumbnail_keys_by_asset_identity_not_filename(self):
        """Thumbnails are keyed by asset identity, so two same-named files in different
        folders can't overwrite each other, and an RGB-scan triplet's merged thumbnail
        lands under its own key rather than the red exposure's (issue #575)."""
        import numpy as np
        from negpy.features.rgbscan.models import RgbScanConfig
        from dataclasses import replace as dc_replace

        state = self.mock_session_manager.state
        state.uploaded_files = [
            {
                "name": "_DSC1316 (RGB)",
                "path": "/tmp/_DSC1316.NEF",
                "hash": "h1",
                "green_path": "/tmp/_DSC1317.NEF",
                "blue_path": "/tmp/_DSC1318.NEF",
            }
        ]
        state.selected_file_idx = 0
        state.current_file_path = "/tmp/_DSC1316.NEF"
        state.current_file_hash = "h1"
        state.config = dc_replace(
            state.config, rgbscan=RgbScanConfig(enabled=True, green_path="/tmp/_DSC1317.NEF", blue_path="/tmp/_DSC1318.NEF")
        )
        state.last_metrics = {"base_positive": np.zeros((2, 2, 3), dtype=np.float32), "source_hash": "h1"}

        captured = {}
        self.controller.thumbnail_update_requested.connect(lambda task: captured.setdefault("task", task))
        self.controller._update_thumbnail_from_state(persist=False)

        from negpy.services.assets.thumbnails import thumbnail_cache_key

        self.assertEqual(captured["task"].file_hash, thumbnail_cache_key("h1", is_triplet=True))
        self.assertNotEqual(captured["task"].file_hash, thumbnail_cache_key("h1", is_triplet=False))

    def test_capture_worker_cancelled_is_forwarded(self):
        cancelled = MagicMock()
        self.controller.capture_cancelled.connect(cancelled)

        self.controller.capture_worker.cancelled.emit()

        cancelled.assert_called_once_with()

    def test_scan_worker_cancelled_is_forwarded(self):
        cancelled = MagicMock()
        self.controller.scan_cancelled.connect(cancelled)

        self.controller.scan_worker.cancelled.emit()

        cancelled.assert_called_once_with()

    def test_start_scan_prepares_worker_before_emitting_signals(self):
        from negpy.desktop.workers.scan_worker import ScanRequest

        events: list[object] = []
        request = ScanRequest(
            device_id="coolscan3:test",
            params=ScanParams(dpi=4_000, depth=16, capture_ir=False),
            output_folder="/tmp",
            filename_pattern='scan-{{ "%03d" % seq }}',
            output_format="TIFF",
        )
        controller = SimpleNamespace(
            scan_worker=SimpleNamespace(prepare_scan=lambda: events.append("prepare")),
            scan_started=SimpleNamespace(emit=lambda: events.append("started")),
            scan_requested=SimpleNamespace(emit=lambda value: events.append(("request", value))),
        )

        AppController.start_scan(controller, request)

        self.assertEqual(events, ["prepare", "started", ("request", request)])

    def test_start_roll_preview_prepares_worker_and_emits_preview_only(self):
        from negpy.desktop.workers.scan_worker import RollPreviewRequest

        events: list[object] = []
        request = RollPreviewRequest(device=SimpleNamespace(id="coolscan3:test"), slots=(1, 2), dpi=500)
        controller = SimpleNamespace(
            scan_worker=SimpleNamespace(prepare_scan=lambda: events.append("prepare")),
            scan_started=SimpleNamespace(emit=lambda: events.append("started")),
            scan_roll_preview_requested=SimpleNamespace(emit=lambda value: events.append(("preview", value))),
        )

        AppController.start_roll_preview(controller, request)

        # No "started": a preview must not flip the main scan UI into scanning state.
        self.assertEqual(events, ["prepare", ("preview", request)])

    def test_thumbnail_refreshes_on_config_changed_settle(self):
        """Filmstrip thumbnail is re-captured on every settled render whose config
        differs from the last capture (covers in-place edits and reset), but not on a
        repeat settle with the same config object."""
        from negpy.domain.models import WorkspaceConfig

        self.controller._update_thumbnail_from_state = MagicMock()
        self.controller._pending_render_task = None
        self.controller._thumb_config = None

        cfg = WorkspaceConfig()
        self.controller.state.config = cfg
        self.controller._on_render_finished(None, {})
        self.assertEqual(self.controller._update_thumbnail_from_state.call_count, 1)
        self.controller._update_thumbnail_from_state.assert_called_with(persist=False)

        # Same config object -> no redundant refresh.
        self.controller._on_render_finished(None, {})
        self.assertEqual(self.controller._update_thumbnail_from_state.call_count, 1)

        self.controller.state.config = replace(cfg, exposure=replace(cfg.exposure, density=1.0))
        self.controller._on_render_finished(None, {})
        self.assertEqual(self.controller._update_thumbnail_from_state.call_count, 2)

    def test_thumbnail_not_refreshed_while_pending_or_ephemeral(self):
        """Don't capture a premature frame while a newer render is queued, nor the
        low-quality splash (ephemeral) render."""
        import numpy as np

        from negpy.domain.models import WorkspaceConfig
        from negpy.desktop.workers.render import RenderTask

        self.controller._update_thumbnail_from_state = MagicMock()
        self.controller._thumb_config = None
        self.controller.state.config = WorkspaceConfig()

        self.controller._pending_render_task = RenderTask(
            buffer=np.zeros((1, 1, 3), np.float32),
            config=WorkspaceConfig(),
            source_hash="x",
            preview_size=1.0,
        )
        self.controller._on_render_finished(None, {})
        self.controller._update_thumbnail_from_state.assert_not_called()

        self.controller._pending_render_task = None
        self.controller._on_render_finished(None, {"ephemeral": True})
        self.controller._update_thumbnail_from_state.assert_not_called()

    def test_render_of_a_frame_the_user_left_is_dropped(self):
        """Switching files mid-render leaves that render in flight. When it lands it must
        not repaint the canvas nor overwrite the new frame's metrics."""
        import numpy as np

        state = self.controller.state
        state.current_file_path = "/tmp/B.NEF"
        state.current_file_hash = "hB"
        current = np.full((2, 2, 3), 0.5, dtype=np.float32)
        state.last_metrics = {"base_positive": current, "source_hash": "hB", "log_bounds": (0.1, 0.9)}

        repaints = []
        self.controller.image_updated.connect(lambda: repaints.append(1))
        self.controller._update_thumbnail_from_state = MagicMock()

        stale = {"base_positive": np.zeros((2, 2, 3), dtype=np.float32), "source_hash": "hA", "log_bounds": (0.4, 0.4)}
        self.controller._on_render_finished(None, stale)
        self.controller._on_metrics_updated(stale)

        self.assertEqual(repaints, [])
        self.assertIs(state.last_metrics["base_positive"], current)
        self.assertEqual(state.last_metrics["log_bounds"], (0.1, 0.9))
        self.controller._update_thumbnail_from_state.assert_not_called()

        # The queue still drains — a stale frame must not wedge the render loop.
        self.assertFalse(self.controller._is_rendering)

    def test_render_of_the_current_frame_still_lands(self):
        """The guard keys on the frame, not on staleness in general: the selected frame's
        render — and an unhashed preview's, which carries the 'preview' placeholder —
        repaint as before."""
        import numpy as np

        state = self.controller.state
        state.current_file_path = "/tmp/B.NEF"
        state.current_file_hash = "hB"

        repaints = []
        self.controller.image_updated.connect(lambda: repaints.append(1))
        self.controller._update_thumbnail_from_state = MagicMock()

        self.controller._on_render_finished(None, {"base_positive": np.zeros((2, 2, 3), np.float32), "source_hash": "hB"})
        self.assertEqual(len(repaints), 1)

        state.current_file_hash = None
        self.controller._on_render_finished(None, {"base_positive": np.zeros((2, 2, 3), np.float32), "source_hash": "preview"})
        self.assertEqual(len(repaints), 2)

        # A render with no identity at all (older callers) is not treated as stale.
        self.controller._on_render_finished(None, {})
        self.assertEqual(len(repaints), 3)

    def test_navigate_back_paint_carries_its_own_frames_identity(self):
        """The memo fast path paints the incoming frame's last render. Leaving the
        outgoing frame's hash beside those pixels files them under it on the next
        thumbnail refresh."""
        import numpy as np

        state = self.controller.state
        state.uploaded_files = [
            {"name": "a.dng", "path": "/tmp/a.dng", "hash": "hA"},
            {"name": "b.dng", "path": "/tmp/b.dng", "hash": "hB"},
        ]
        state.current_file_path = "/tmp/a.dng"
        state.current_file_hash = "hA"
        state.last_metrics = {"source_hash": "hA", "crop_preview_full": True, "rotation_view": True}

        cached = np.zeros((2, 2, 3), dtype=np.float32)
        self.controller._render_memo.store("hB", self.controller._render_memo_key(), {"base_positive": cached, "content_rect": None})

        self.controller.load_file("/tmp/b.dng")

        self.assertIs(state.last_metrics["base_positive"], cached)
        self.assertEqual(state.last_metrics["source_hash"], "hB")
        self.assertFalse(state.last_metrics["crop_preview_full"] or state.last_metrics["rotation_view"])

    def test_pending_render_is_dispatched_after_a_dropped_frame(self):
        """A render queued behind the stale one must still be started."""
        import numpy as np

        from negpy.desktop.workers.render import RenderTask

        state = self.controller.state
        state.current_file_hash = "hB"
        queued = RenderTask(
            buffer=np.zeros((1, 1, 3), np.float32),
            config=WorkspaceConfig(),
            source_hash="hB",
            preview_size=1.0,
        )
        self.controller._pending_render_task = queued

        dispatched = []
        self.controller.render_requested.connect(dispatched.append)
        self.controller._on_render_finished(None, {"source_hash": "hA"})

        self.assertEqual(dispatched, [queued])
        self.assertIsNone(self.controller._pending_render_task)
        self.assertTrue(self.controller._is_rendering)

    def test_proof_active_gated_by_toggle(self):
        """proof_active() is False unless the soft-proof toggle is on, even with an
        export color space set (which always resolves an output profile)."""
        self.controller.state.soft_proof_enabled = False
        self.assertFalse(self.controller.proof_active())
        self.controller.state.soft_proof_enabled = True
        # An export color space resolves an effective output profile → proof active.
        self.assertTrue(self.controller.proof_active())

    def test_gray_proof_profile_names_a_gray_proof_on_a_color_frame(self):
        from negpy.domain.models import ColorSpace
        from negpy.features.process.models import ProcessMode, with_process_mode

        state = self.controller.state
        state.soft_proof_enabled = True
        state.proof_icc_path = None
        gray = ColorSpace.GREYSCALE.value
        state.config = replace(state.config, export=replace(state.config.export, export_color_space=gray))
        self.assertEqual(self.controller.gray_proof_profile(), gray)

        state.config = with_process_mode(state.config, ProcessMode.BW)
        self.assertEqual(self.controller.gray_proof_profile(), "")
        state.config = with_process_mode(state.config, ProcessMode.C41)
        state.soft_proof_enabled = False
        self.assertEqual(self.controller.gray_proof_profile(), "")
        state.soft_proof_enabled = True
        state.config = replace(state.config, export=replace(state.config.export, export_color_space=ColorSpace.SRGB.value))
        self.assertEqual(self.controller.gray_proof_profile(), "")

    def test_effective_input_icc(self):
        """The explicit Input ICC, else None."""
        self.assertIsNone(self.controller.effective_input_icc())
        self.controller.state.icc_input_path = "/custom.icc"
        self.assertEqual(self.controller.effective_input_icc(), "/custom.icc")

    def test_effective_cam_xyz_stands_in_for_an_active_input_icc(self):
        """An active Input ICC supplies its own primaries rotation, so the camera's own
        must come out as identity — but the decode still needs the white-balance fold
        (#991), which nulling cam_xyz outright would also have dropped."""
        import numpy as np

        from negpy.features.process.capture_color import camera_to_working_matrix

        state = self.controller.state
        matrix = [[0.7, -0.1, -0.07], [-0.56, 1.34, 0.24], [-0.15, 0.22, 0.73]]
        wb = [1.9, 1.0, 1.6]
        state.preview_cam_xyz = matrix
        state.preview_camera_wb = wb

        cam_xyz, camera_wb = self.controller._effective_cam_xyz()
        self.assertEqual(cam_xyz, matrix)
        self.assertEqual(camera_wb, wb)

        state.icc_input_path = "/custom.icc"
        cam_xyz, camera_wb = self.controller._effective_cam_xyz()
        self.assertNotEqual(cam_xyz, matrix)
        self.assertEqual(camera_wb, wb)
        np.testing.assert_allclose(camera_to_working_matrix(cam_xyz, wb), np.diag(np.array(wb) / wb[1]), atol=1e-5)

    def _export_icc_input(self):
        state = self.controller.state
        state.current_file_path = "/tmp/shot.dng"
        state.current_file_hash = "h1"
        state.flat_output = True
        state.config = replace(
            state.config,
            export=replace(state.config.export, output_mode=ExportPresetOutputMode.SAME_AS_SOURCE, export_path="/tmp"),
        )
        self.controller._run_export_tasks = MagicMock()
        self.controller.request_export()
        self.controller._run_export_tasks.assert_called_once()
        (tasks,), _ = self.controller._run_export_tasks.call_args
        return tasks[0].export_settings.icc_input_path

    def test_a_flat_export_carries_the_explicit_input_icc(self):
        self.assertIsNone(self._export_icc_input())
        self.controller.state.icc_input_path = "/custom.icc"
        self.assertEqual(self._export_icc_input(), "/custom.icc")

    def test_load_file_preserve_zoom(self):
        """Test that load_file with preserve_zoom=True skips resetting zoom."""
        mock_slot = MagicMock()
        self.controller.zoom_requested.connect(mock_slot)

        self.controller.load_file("dummy.dng", preserve_zoom=True)

        mock_slot.assert_not_called()

    def test_file_selected_navigation_resets_zoom_by_default(self):
        """Switching images via session.file_selected resets zoom unless sticky_zoom is on."""
        self.controller.state.sticky_zoom = False
        mock_slot = MagicMock()
        self.controller.zoom_requested.connect(mock_slot)

        self.controller._on_file_selected_load("dummy.dng")

        mock_slot.assert_called_once_with(1.0)

    def test_file_selected_navigation_preserves_zoom_when_sticky(self):
        """With sticky_zoom on, switching images must not reset the zoom level."""
        self.controller.state.sticky_zoom = True
        mock_slot = MagicMock()
        self.controller.zoom_requested.connect(mock_slot)

        self.controller._on_file_selected_load("dummy.dng")

        mock_slot.assert_not_called()

    def test_toggle_hq_preview_preserves_zoom(self):
        """Test that toggling HQ mode persists via session and preserves zoom."""
        self.controller.state.current_file_path = "dummy.dng"

        mock_slot = MagicMock()
        self.controller.zoom_requested.connect(mock_slot)

        self.controller.toggle_hq_preview()

        # Persistence delegated to session
        self.mock_session_manager.set_hq_preview.assert_called_once_with(True)

        # Zoom should NOT be reset
        mock_slot.assert_not_called()

    def test_toggle_hq_preview_does_not_file_the_frame_on_screen(self):
        """No key asks for it again, and an HQ frame would hold hundreds of MB until others push it out."""
        from negpy.infrastructure.gpu.resources import GPUTexture

        self.controller.state.current_file_path = "dummy.dng"
        self.controller.state.last_metrics["base_positive"] = shown = MagicMock(spec=GPUTexture)
        self.controller._last_render_identity = ("hash", "key", None)
        self.controller.toggle_hq_preview()
        self.assertIsNone(self.controller._render_memo.get("hash", "key"))
        self.assertIs(self.controller._spared_texture, shown)

    def test_a_rendered_thumbnail_redraws_the_zoom_map(self):
        self.controller.canvas = MagicMock()
        self.controller.session.asset_model = MagicMock()
        self.controller._on_rendered_thumbnail({"key": None})
        self.controller.canvas.refresh_navigator.assert_called_once_with()

    def test_preview_loaded_updates_state_and_emits_signal(self):
        """Successful preview loads should publish dimensions before rendering starts."""
        mock_slot = MagicMock()
        self.controller.preview_loaded.connect(mock_slot)
        self.controller.request_render = MagicMock()
        self.controller._requested_file_path = "dummy.dng"

        raw = object()
        dims = (1234, 5678)

        self.controller._on_preview_loaded("dummy.dng", raw, dims, "", None, "")

        self.assertIs(self.controller.state.preview_raw, raw)
        self.assertEqual(self.controller.state.original_res, dims)
        self.assertEqual(self.controller.state.current_file_path, "dummy.dng")
        self.assertFalse(self.controller.state.has_ir)
        self.assertIsNone(self.controller.state.preview_ir)
        mock_slot.assert_called_once_with()
        self.controller.request_render.assert_called_once_with()

    def test_the_measured_source_fact_is_stored_and_keeps_the_saved_mode(self):
        from negpy.features.process.logic import FilmReading
        from negpy.features.process.models import ProcessMode

        self.controller.request_render = MagicMock()
        self.controller._requested_file_path = "dummy.dng"
        state = self.controller.state
        state.config = replace(state.config, process=replace(state.config.process, process_mode=ProcessMode.BW))
        state.is_dirty = False

        self.controller._on_preview_loaded(
            "dummy.dng", object(), (10, 20), "", None, "", None, None, None, FilmReading(ProcessMode.C41, True)
        )

        self.assertIs(state.config.process.source_color, True)
        self.assertEqual(state.config.process.process_mode, ProcessMode.BW)
        self.assertTrue(state.is_dirty)

    def _open_a_frame(self, steps: int = 0):
        state = self.controller.state
        state.uploaded_files = [{"name": "dummy.dng", "path": "dummy.dng", "hash": "h1"}]
        state.selected_file_idx, state.current_file_hash, state.max_history_index = 0, "h1", steps

    def _load_a_sure_slide(self, sure: bool = True, mode: str = "Transparency"):
        from negpy.features.process.logic import FilmReading
        from negpy.features.process.models import ProcessMode

        self.controller.request_render = MagicMock()
        self.controller.session.last_batch = None
        self.controller._requested_file_path = "dummy.dng"
        film = FilmReading(ProcessMode(mode), True, sure)
        self.controller._on_preview_loaded("dummy.dng", object(), (10, 20), "", None, "", None, None, None, film)

    def test_a_sure_reading_sets_the_film_mode_before_the_first_render(self):
        from negpy.features.process.models import ProcessMode

        state = self.controller.state
        self._open_a_frame()
        self._load_a_sure_slide(False)
        self.assertEqual(state.config.process.process_mode, ProcessMode.C41)
        seen = []
        self.controller.preview_loaded.connect(lambda: seen.append(state.config.process.process_mode))
        self._load_a_sure_slide()
        self.assertEqual(seen, [ProcessMode.E6])
        self.controller.request_render.assert_called_once_with()

    def test_a_film_is_read_until_the_frame_has_an_edit_or_a_mode(self):
        from negpy.features.process.models import ProcessMode

        tasks = []
        self.controller.preview_load_requested.connect(tasks.append)
        state = self.controller.state
        state.config = replace(state.config, process=replace(state.config.process, source_color=True))
        for steps, asks in ((0, True), (1, False)):
            self._open_a_frame(steps)
            self.controller.load_file("dummy.dng")
            self.assertEqual((tasks[-1].detect_film, tasks[-1].detect_source), (asks, False))
        self._load_a_sure_slide()
        self.assertEqual(state.config.process.process_mode, ProcessMode.C41)  # edited since the load began

    def test_a_scan_that_was_told_its_film_is_not_read_again(self):
        from negpy.features.process.models import ProcessMode

        tasks = []
        self.controller.preview_load_requested.connect(tasks.append)
        self._open_a_frame()
        self.controller.state.active_roll_id = "r1"
        with patch.object(self.controller, "_open_frame_roll", return_value="r1"), patch("negpy.desktop.controller.rolls") as store:
            store.film_read.return_value = None
            self.controller.load_file("dummy.dng")
            store.mark_film_read.assert_not_called()
            self.assertTrue(tasks[-1].detect_film)
            for told, marks in (({}, 0), ({"process_mode": ProcessMode.BW}, 1), ({"detect_mode": True}, 2)):
                self.controller._pending_capture_imports[_capture_import_key("dummy.dng")] = _PendingCaptureImport(**told)
                self.controller.load_file("dummy.dng")
                self.assertEqual(store.mark_film_read.call_args_list, [call(self.controller.session.repo, "r1")] * marks)

    def test_the_decode_orientation_reaches_the_render_for_the_flat_field(self):
        import numpy as np

        emitted = []
        self.controller.render_requested.connect(emitted.append)
        self.controller._requested_file_path = "turned.arw"
        raw = np.zeros((4, 6, 3), dtype=np.float32)

        self.controller._on_preview_loaded("turned.arw", raw, (4, 6), "", None, "", (None, None, None, "", 6))

        self.assertEqual(self.controller.state.preview_orientation, 6)
        self.assertEqual(emitted[-1].source_orientation, 6)

    def test_stale_preview_decode_is_dropped(self):
        """A decode that lands after the user switched files must not be applied —
        accepting it pairs the old buffer with the new file's hash and poisons the
        per-source analysis cache (green/red cast on the new file)."""
        self.controller.request_render = MagicMock()
        self.controller._requested_file_path = "current.dng"
        self.controller.state.preview_raw = None

        self.controller._on_preview_loaded("stale.dng", object(), (10, 20), "", None, "")

        self.assertIsNone(self.controller.state.preview_raw)
        self.controller.request_render.assert_not_called()

    def test_stale_lens_correction_decode_is_dropped(self):
        self.controller.request_render = MagicMock()
        self.controller._requested_file_path = "current.arw"
        state = self.controller.state
        state.config = replace(state.config, geometry=replace(state.config.geometry, lens_ca_from_metadata=True))
        current_raw = object()
        state.preview_raw = current_raw

        self.controller._on_preview_loaded("current.arw", object(), (10, 20), "", None, "", (None, None, None, ""))

        self.assertIs(state.preview_raw, current_raw)
        self.controller.request_render.assert_not_called()

    def test_apply_auto_crop_enables_auto_crop_and_clears_manual_rect(self):
        geometry = replace(self.controller.state.config.geometry, crop_rect=(0.1, 0.1, 0.9, 0.9), crop_from_auto=False)
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        self.controller.request_render = MagicMock()

        self.controller.apply_auto_crop()

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertTrue(saved_config.geometry.crop_from_auto)
        self.assertIsNone(saved_config.geometry.crop_rect)
        self.controller.request_render.assert_called_once_with()

    def test_reset_crop_disables_auto_crop_and_clears_manual_rect(self):
        geometry = replace(self.controller.state.config.geometry, crop_rect=(0.1, 0.1, 0.9, 0.9), crop_from_auto=True)
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        self.controller.request_render = MagicMock()

        self.controller.reset_crop()

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertFalse(saved_config.geometry.crop_from_auto)
        self.assertIsNone(saved_config.geometry.crop_rect)
        self.controller.request_render.assert_called_once_with()

    def test_set_crop_ratio_updates_config_when_no_manual_rect(self):
        self.controller.request_render = MagicMock()

        self.controller.set_crop_ratio("4:3")

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(saved_config.geometry.autocrop_ratio, "4:3")
        self.assertIsNone(saved_config.geometry.crop_rect)
        self.controller.request_render.assert_called_once_with()

    def test_set_crop_ratio_is_noop_when_unchanged(self):
        geometry = replace(self.controller.state.config.geometry, autocrop_ratio="3:2")
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        self.controller.request_render = MagicMock()

        self.controller.set_crop_ratio("3:2")

        self.mock_session_manager.update_config.assert_not_called()
        self.controller.request_render.assert_not_called()

    def test_crop_edits_show_no_spinner_with_no_frame_loaded(self):
        self.controller.request_render = MagicMock()
        loading = MagicMock()
        self.controller.loading_started.connect(loading)

        self.controller.set_crop_ratio("4:3")
        self.controller.apply_auto_crop()
        self.controller.reset_crop()

        loading.assert_not_called()
        self.assertEqual(self.controller.request_render.call_count, 3)

    def test_crop_edits_show_the_spinner_on_a_loaded_frame(self):
        self.controller.state.preview_raw = np.empty((8, 8, 3), dtype=np.float32)
        self.controller.request_render = MagicMock()
        loading = MagicMock()
        self.controller.loading_started.connect(loading)

        self.controller.set_crop_ratio("4:3")
        self.controller.apply_auto_crop()
        self.controller.reset_crop()

        self.assertEqual(loading.call_count, 3)

    def test_set_crop_ratio_preserves_metering_bounds(self):
        """A ratio change is a pure reframe and must not re-meter. Clearing the
        per-file bounds makes the next render re-analyze over the new (smaller) ROI,
        which lands on different per-channel floors/ceils — a visible color cast
        shift on the canvas from an operation that only changed the frame."""
        import numpy as np

        self.controller.state.preview_raw = np.empty((800, 1200, 3), dtype=np.float32)
        floors, ceils = (-2.3, -2.4, -2.8), (-1.3, -1.2, -1.6)
        config = replace(
            self.controller.state.config, process=replace(self.controller.state.config.process, local_floors=floors, local_ceils=ceils)
        )
        config = replace(config, geometry=replace(config.geometry, crop_rect=(0.15, 0.15, 0.85, 0.85)))
        self.controller.state.config = config
        self.controller.request_render = MagicMock()

        self.controller.set_crop_ratio("4:3")

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(saved_config.process.local_floors, floors)
        self.assertEqual(saved_config.process.local_ceils, ceils)
        self.assertTrue(saved_config.process.is_local_initialized)

    def test_set_crop_ratio_reshape_never_grows_the_box(self):
        """The no-re-meter rule above is only safe because the reshape shrinks within
        the existing footprint — a box that could grow might pull film rebate into the
        metered region, which is exactly what the bounds invalidation elsewhere guards."""
        import numpy as np

        self.controller.state.preview_raw = np.empty((800, 1200, 3), dtype=np.float32)
        rect = (0.15, 0.15, 0.85, 0.85)
        self.controller.state.config = replace(
            self.controller.state.config,
            geometry=replace(self.controller.state.config.geometry, crop_rect=rect),
        )
        self.controller.request_render = MagicMock()

        for ratio in ("1:1", "4:3", "16:9", "65:24", "5:4"):
            self.mock_session_manager.reset_mock()
            self.controller.state.config = replace(
                self.controller.state.config,
                geometry=replace(self.controller.state.config.geometry, autocrop_ratio="Free", crop_rect=rect),
            )
            self.controller.set_crop_ratio(ratio)
            nx1, ny1, nx2, ny2 = self.mock_session_manager.update_config.call_args.args[0].geometry.crop_rect
            self.assertGreaterEqual(nx1, rect[0] - 1e-6, f"{ratio}: box grew left")
            self.assertGreaterEqual(ny1, rect[1] - 1e-6, f"{ratio}: box grew up")
            self.assertLessEqual(nx2, rect[2] + 1e-6, f"{ratio}: box grew right")
            self.assertLessEqual(ny2, rect[3] + 1e-6, f"{ratio}: box grew down")

    def test_set_crop_ratio_reshapes_manual_rect_centered_pixel_aware(self):
        """Reshaping must use real pixel dimensions, not normalized fractions —
        a non-square display image means "1:1" in normalized space isn't actually
        square on screen, so the controller (which has the image shape) must do
        this, not the sidebar."""
        import numpy as np

        self.controller.state.preview_raw = np.empty((800, 1200, 3), dtype=np.float32)  # h=800, w=1200
        geometry = replace(self.controller.state.config.geometry, crop_rect=(0.25, 0.25, 0.75, 0.75))
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        self.controller.request_render = MagicMock()

        self.controller.set_crop_ratio("1:1")

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(saved_config.geometry.autocrop_ratio, "1:1")
        nx1, ny1, nx2, ny2 = saved_config.geometry.crop_rect
        # Center unchanged.
        self.assertAlmostEqual((nx1 + nx2) / 2, 0.5, places=3)
        self.assertAlmostEqual((ny1 + ny2) / 2, 0.5, places=3)
        # True pixel square: (nx2-nx1)*1200 == (ny2-ny1)*800.
        px_w = (nx2 - nx1) * 1200
        px_h = (ny2 - ny1) * 800
        self.assertAlmostEqual(px_w, px_h, delta=1.0)
        self.controller.request_render.assert_called_once_with()

    def test_set_crop_ratio_accounts_for_90_degree_rotation(self):
        import numpy as np

        # Source is landscape (h=800, w=1200); a 90 rotation makes the display
        # portrait (h=1200, w=800) — the reshape must use the rotated dims.
        self.controller.state.preview_raw = np.empty((800, 1200, 3), dtype=np.float32)
        geometry = replace(
            self.controller.state.config.geometry,
            rotation=1,
            crop_rect=(0.25, 0.25, 0.75, 0.75),
        )
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        self.controller.request_render = MagicMock()

        self.controller.set_crop_ratio("1:1")

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        nx1, ny1, nx2, ny2 = saved_config.geometry.crop_rect
        # Display dims after a 90 rotation: h=1200, w=800.
        px_w = (nx2 - nx1) * 800
        px_h = (ny2 - ny1) * 1200
        self.assertAlmostEqual(px_w, px_h, delta=1.0)

    def _export_task(self, path, overwrite=False):
        preset = ExportPreset(
            name="t",
            output_mode=ExportPresetOutputMode.ABSOLUTE,
            output_path=os.path.dirname(path),
            overwrite=overwrite,
        )
        return ExportTask(
            file_info={"name": os.path.basename(path), "path": path, "hash": "h"},
            params=WorkspaceConfig(),
            export_settings=preset,
        )

    def _set_export_overwrite(self, value):
        cfg = self.controller.state.config
        self.controller.state.config = replace(cfg, export=replace(cfg.export, overwrite=value))

    def test_export_overwrite_pref_on_skips_prompt_and_overwrites(self):
        self._set_export_overwrite(True)
        with tempfile.TemporaryDirectory() as d:
            task = self._export_task(os.path.join(d, "A.RAF"))
            open(resolve_export_target_path(task), "wb").close()
            self.controller._prompt_overwrite_conflicts = MagicMock()
            out = self.controller._resolve_export_conflicts([task])
            self.assertTrue(out[0].export_settings.overwrite)
            self.controller._prompt_overwrite_conflicts.assert_not_called()

    def test_export_conflict_overwrite_sets_flag_true(self):
        self._set_export_overwrite(False)
        with tempfile.TemporaryDirectory() as d:
            task = self._export_task(os.path.join(d, "A.RAF"))
            open(resolve_export_target_path(task), "wb").close()
            self.controller._prompt_overwrite_conflicts = MagicMock(return_value=(True, False))
            out = self.controller._resolve_export_conflicts([task])
            self.assertEqual(len(out), 1)
            self.assertTrue(out[0].export_settings.overwrite)

    def test_export_conflict_rename_sets_flag_false(self):
        self._set_export_overwrite(False)
        with tempfile.TemporaryDirectory() as d:
            task = self._export_task(os.path.join(d, "A.RAF"))
            open(resolve_export_target_path(task), "wb").close()
            self.controller._prompt_overwrite_conflicts = MagicMock(return_value=(False, False))
            out = self.controller._resolve_export_conflicts([task])
            self.assertFalse(out[0].export_settings.overwrite)

    def test_export_conflict_cancel_returns_none(self):
        self._set_export_overwrite(False)
        with tempfile.TemporaryDirectory() as d:
            task = self._export_task(os.path.join(d, "A.RAF"))
            open(resolve_export_target_path(task), "wb").close()
            self.controller._prompt_overwrite_conflicts = MagicMock(return_value=(None, False))
            self.assertIsNone(self.controller._resolve_export_conflicts([task]))

    def test_export_conflict_remember_persists_preference(self):
        self._set_export_overwrite(False)
        with tempfile.TemporaryDirectory() as d:
            task = self._export_task(os.path.join(d, "A.RAF"))
            open(resolve_export_target_path(task), "wb").close()
            self.controller._prompt_overwrite_conflicts = MagicMock(return_value=(True, True))
            self.controller._set_overwrite_preference = MagicMock()
            self.controller._resolve_export_conflicts([task])
            self.controller._set_overwrite_preference.assert_called_once_with(True)

    def test_export_no_conflict_passes_through_without_prompt(self):
        self._set_export_overwrite(False)
        with tempfile.TemporaryDirectory() as d:
            task = self._export_task(os.path.join(d, "A.RAF"))  # target not created
            self.controller._prompt_overwrite_conflicts = MagicMock()
            out = self.controller._resolve_export_conflicts([task])
            self.assertEqual(out, [task])
            self.controller._prompt_overwrite_conflicts.assert_not_called()

    def _armed_auto_crop(self, square: bool = True):
        geometry = replace(self.controller.state.config.geometry, crop_from_auto=True, crop_rect=None, autocrop_square=square)
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        return autocrop_detection_key(geometry)

    def test_freeze_stores_the_crop_the_render_detected(self):
        key = self._armed_auto_crop()
        metrics = {"autocrop_resolved": ArmedCrop((0.05, 0.04, 0.99, 0.98), key, None, False)}

        self.controller._freeze_resolved_auto_crop(metrics)

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(saved_config.geometry.crop_rect, (0.05, 0.04, 0.99, 0.98))
        self.assertEqual(saved_config.geometry.crop_detect_key, key)
        self.assertTrue(saved_config.geometry.crop_from_auto)

    def test_freeze_requests_no_render(self):
        """The rect is what was just painted, so re-rendering it would only cost a frame."""
        key = self._armed_auto_crop()
        self.controller._freeze_resolved_auto_crop({"autocrop_resolved": ArmedCrop((0.1, 0.1, 0.9, 0.9), key, None, False)})
        self.assertFalse(self.mock_session_manager.update_config.call_args.kwargs["render"])

    def test_freeze_drops_a_result_the_user_has_moved_past(self):
        """Ratio changed while the render was in flight: a render under the new one is
        already queued, and storing this rect would file it under the wrong detection."""
        self._armed_auto_crop()
        metrics = {"autocrop_resolved": ArmedCrop((0.05, 0.04, 0.99, 0.98), "stale-key", None, False)}

        self.controller._freeze_resolved_auto_crop(metrics)

        self.mock_session_manager.update_config.assert_not_called()

    def _meter_box(self, rect=(0.2, 0.17, 0.8, 0.83), geometry_key=None):
        geometry_key = geometry_key or autocrop_detection_key(self.controller.state.config.geometry)
        return MeterBox(rect, geometry_key + "|1.50", geometry_key)

    def test_meter_freeze_stores_the_rect_the_render_resolved(self):
        box = self._meter_box()
        self.controller._freeze_resolved_meter({"meter_resolved": box})

        call = self.mock_session_manager.update_config.call_args
        self.assertEqual((call.args[0].process.meter_rect, call.args[0].process.meter_key), (box.rect, box.key))
        self.assertFalse(call.kwargs["render"])
        self.assertFalse(call.kwargs["record_history"])

    def test_meter_freeze_drops_bounds_measured_without_the_box(self):
        """The render already metered inside the box; the stored bounds still hold the holder."""
        proc = replace(self.controller.state.config.process, local_floors=(-2.0, -2.1, -2.2), local_ceils=(-0.5, -0.6, -0.7))
        self.controller.state.config = replace(self.controller.state.config, process=proc)

        self.controller._freeze_resolved_meter({"meter_resolved": self._meter_box()})

        self.assertFalse(self.mock_session_manager.update_config.call_args.args[0].process.is_local_initialized)

    def test_meter_freeze_ignores_a_proxy_or_one_diptych_half(self):
        for flag in ("interactive", "ephemeral", "diptych"):
            self.controller._freeze_resolved_meter({"meter_resolved": self._meter_box(), flag: True})
        self.mock_session_manager.update_config.assert_not_called()

    def test_meter_freeze_drops_a_result_the_user_has_moved_past(self):
        self.controller._freeze_resolved_meter({"meter_resolved": self._meter_box(geometry_key="stale")})
        self.mock_session_manager.update_config.assert_not_called()

    def test_meter_freeze_skips_a_frame_cropped_since(self):
        box = self._meter_box()
        geometry = replace(self.controller.state.config.geometry, crop_rect=(0.1, 0.1, 0.9, 0.9))
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)

        self.controller._freeze_resolved_meter({"meter_resolved": box})

        self.mock_session_manager.update_config.assert_not_called()

    def test_freeze_stores_the_squared_angle_with_the_crop(self):
        """The crop was found on the squared frame: both save together, with no undo step of their own."""
        self._armed_auto_crop()
        squared = replace(self.controller.state.config.geometry, fine_rotation=1.2, converge_v=0.8, converge_h=0.0)
        key = autocrop_detection_key(squared)

        self.controller._freeze_resolved_auto_crop({"autocrop_resolved": ArmedCrop((0.05, 0.04, 0.99, 0.98), key, (1.2, 0.8, 0.0), True)})

        call = self.mock_session_manager.update_config.call_args
        geometry = call.args[0].geometry
        self.assertEqual((geometry.fine_rotation, geometry.converge_v, geometry.converge_h), (1.2, 0.8, 0.0))
        self.assertEqual((geometry.crop_rect, geometry.crop_detect_key), ((0.05, 0.04, 0.99, 0.98), key))
        self.assertTrue(geometry.autocrop_squared)
        self.assertFalse(call.kwargs["record_history"])

    def test_freeze_stores_the_squared_angle_when_no_crop_was_found(self):
        """Saved anyway, so the next render does not pay for the fit again."""
        self._armed_auto_crop()
        squared = replace(self.controller.state.config.geometry, fine_rotation=-0.6)

        self.controller._freeze_resolved_auto_crop(
            {"autocrop_resolved": ArmedCrop(None, autocrop_detection_key(squared), (-0.6, 0.0, 0.0), True)}
        )

        geometry = self.mock_session_manager.update_config.call_args.args[0].geometry
        self.assertEqual(geometry.fine_rotation, -0.6)
        self.assertIsNone(geometry.crop_rect)
        self.assertTrue(geometry.crop_from_auto)  # still armed for the crop

    def test_freeze_drops_a_squaring_when_the_frame_got_its_own_angle_meanwhile(self):
        self._armed_auto_crop()
        hand = replace(self.controller.state.config.geometry, fine_rotation=0.4)
        self.controller.state.config = replace(self.controller.state.config, geometry=hand)
        squared = replace(hand, fine_rotation=1.2)

        self.controller._freeze_resolved_auto_crop(
            {"autocrop_resolved": ArmedCrop((0.1, 0.1, 0.9, 0.9), autocrop_detection_key(squared), (1.2, 0.0, 0.0), False)}
        )

        self.mock_session_manager.update_config.assert_not_called()

    def test_freeze_marks_a_failed_squaring_so_it_runs_once(self):
        key = self._armed_auto_crop()
        self.controller._freeze_resolved_auto_crop({"autocrop_resolved": ArmedCrop(None, key, None, True)})
        geometry = self.mock_session_manager.update_config.call_args.args[0].geometry
        self.assertEqual((geometry.crop_rect, geometry.fine_rotation), (None, 0.0))
        self.assertTrue(geometry.autocrop_squared)

    def test_freeze_drops_a_squaring_once_square_was_turned_off(self):
        self._armed_auto_crop(square=False)
        squared = replace(self.controller.state.config.geometry, fine_rotation=1.2)
        self.controller._freeze_resolved_auto_crop(
            {"autocrop_resolved": ArmedCrop((0.1, 0.1, 0.9, 0.9), autocrop_detection_key(squared), (1.2, 0.0, 0.0), True)}
        )
        self.mock_session_manager.update_config.assert_not_called()

    def test_freeze_drops_a_squaring_once_another_render_squared_the_arm(self):
        self._armed_auto_crop()
        done = replace(self.controller.state.config.geometry, autocrop_squared=True)
        self.controller.state.config = replace(self.controller.state.config, geometry=done)
        squared = replace(done, fine_rotation=1.2)
        self.controller._freeze_resolved_auto_crop(
            {"autocrop_resolved": ArmedCrop((0.1, 0.1, 0.9, 0.9), autocrop_detection_key(squared), (1.2, 0.0, 0.0), True)}
        )
        self.mock_session_manager.update_config.assert_not_called()

    def test_freeze_ignores_a_render_of_a_manual_crop(self):
        geometry = replace(self.controller.state.config.geometry, crop_from_auto=False, crop_rect=(0.2, 0.2, 0.8, 0.8))
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)

        self.controller._freeze_resolved_auto_crop(
            {"autocrop_resolved": ArmedCrop((0.0, 0.0, 1.0, 1.0), autocrop_detection_key(geometry), None, False)}
        )

        self.mock_session_manager.update_config.assert_not_called()

    def test_apply_auto_crop_arms_without_a_rect(self):
        self.controller.request_render = MagicMock()
        self.controller.state.config = replace(
            self.controller.state.config,
            geometry=replace(self.controller.state.config.geometry, crop_rect=(0.2, 0.2, 0.8, 0.8)),
        )

        self.controller.apply_auto_crop()

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertTrue(saved_config.geometry.crop_from_auto)
        self.assertIsNone(saved_config.geometry.crop_rect)

    def test_crop_rect_changed_disables_auto_crop(self):
        geometry = replace(self.controller.state.config.geometry, crop_from_auto=True)
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        self.controller.state.active_tool = ToolMode.CROP_MANUAL
        self.controller.request_render = MagicMock()

        self.controller.handle_crop_rect_changed(0.2, 0.3, 0.8, 0.9, True)

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertFalse(saved_config.geometry.crop_from_auto)
        self.assertEqual(saved_config.geometry.crop_rect, (0.2, 0.3, 0.8, 0.9))
        self.controller.request_render.assert_called_once_with()

    def test_handle_crop_rect_changed_updates_rect(self):
        geometry = replace(self.controller.state.config.geometry, crop_rect=(0.2, 0.2, 0.6, 0.5))
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        self.controller.state.active_tool = ToolMode.CROP_MANUAL
        self.controller.request_render = MagicMock()

        self.controller.handle_crop_rect_changed(0.3, 0.25, 0.7, 0.55, True)

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(saved_config.geometry.crop_rect, (0.3, 0.25, 0.7, 0.55))
        self.controller.request_render.assert_called_once_with()

    def _apply_session_updates(self):
        def update(config, persist=False, render=True, record_history=True):
            self.controller.state.config = config

        self.mock_session_manager.update_config.side_effect = update
        self.controller.request_render = MagicMock()
        self.controller.state.current_file_hash = "h1"

    def test_esc_puts_back_the_crop_the_tool_opened_with(self):
        self._apply_session_updates()
        geometry = replace(self.controller.state.config.geometry, crop_rect=(0.1, 0.1, 0.9, 0.9), crop_from_auto=True, fine_rotation=0.5)
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        self.controller.set_active_tool(ToolMode.CROP_MANUAL)
        self.controller.handle_crop_rect_changed(0.2, 0.2, 0.6, 0.6, True)
        self.controller.handle_crop_rotation_changed(1.5, True)
        density = self.controller.state.config.exposure.density + 0.3
        self.controller.state.config = replace(
            self.controller.state.config, exposure=replace(self.controller.state.config.exposure, density=density)
        )
        self.mock_session_manager.update_config.reset_mock()

        self.controller.revert_active_tool()

        geo = self.controller.state.config.geometry
        self.assertEqual((geo.crop_rect, geo.crop_from_auto, geo.fine_rotation), ((0.1, 0.1, 0.9, 0.9), True, 0.5))
        self.assertEqual(self.controller.state.config.exposure.density, density)  # an edit outside the tool stays
        self.assertEqual(self.controller.state.active_tool, ToolMode.NONE)
        reverts = [c for c in self.mock_session_manager.update_config.call_args_list if c.kwargs.get("persist")]
        self.assertEqual(len(reverts), 1)  # one undo step

    def test_done_keeps_the_crop(self):
        self._apply_session_updates()
        self.controller.set_active_tool(ToolMode.CROP_MANUAL)
        self.controller.handle_crop_rect_changed(0.2, 0.2, 0.6, 0.6, True)

        self.controller.cancel_active_tool()

        self.assertEqual(self.controller.state.config.geometry.crop_rect, (0.2, 0.2, 0.6, 0.6))

    def test_esc_with_no_change_writes_nothing(self):
        self._apply_session_updates()
        self.controller.set_active_tool(ToolMode.CROP_MANUAL)
        self.mock_session_manager.update_config.reset_mock()

        self.controller.revert_active_tool()

        self.mock_session_manager.update_config.assert_not_called()
        self.assertEqual(self.controller.state.active_tool, ToolMode.NONE)

    def test_esc_puts_back_the_analysis_region(self):
        self._apply_session_updates()
        self.controller.set_active_tool(ToolMode.ANALYSIS_DRAW)
        self.controller.handle_analysis_rect_changed(0.2, 0.2, 0.6, 0.6, True)

        self.controller.revert_active_tool()

        self.assertIsNone(self.controller.state.config.process.analysis_rect)
        self.assertEqual(self.controller.state.active_tool, ToolMode.NONE)

    #: Rotate (+1 CCW, -1 CW) and flip ("h", "v") clicks, in order.
    _TURNS = (
        (-1,),
        (1,),
        ("h",),
        ("v",),
        (-1, -1),
        (-1, "h"),
        ("v", 1),
        (1, "h", 1, "v", -1),
        (-1, -1, -1, -1),
        ("h", "h"),
        ("h", "v", 1, 1),
    )

    @staticmethod
    def _turned(config, turns):
        """*config* after the toolbar's rotate and flip buttons."""
        for turn in turns:
            geo, rect = config.geometry, config.process.analysis_rect
            if turn in ("h", "v"):
                geo, rect = flip_geometry_and_analysis(geo, rect, turn == "h")
            else:
                geo, rect = rotate_geometry_and_analysis(geo, rect, turn)
            config = replace(config, geometry=geo, process=replace(config.process, analysis_rect=rect))
        return config

    def _assert_same_rect(self, actual, expected):
        self.assertIsNotNone(actual)
        np.testing.assert_allclose(actual, expected, atol=1e-9)

    def test_esc_puts_back_the_crop_in_the_turned_orientation(self):
        self._apply_session_updates()
        base = self.controller.state.config
        for start in ((), (1,), ("h",), (-1, "v")):
            for from_auto in (False, True):
                geometry = replace(
                    base.geometry, crop_rect=(0.2, 0.15, 0.8, 0.5), crop_from_auto=from_auto, fine_rotation=0.5, converge_v=2.0
                )
                entry = self._turned(replace(base, geometry=geometry), start)
                for turns in self._TURNS:
                    with self.subTest(start=start, from_auto=from_auto, turns=turns):
                        self.controller.state.config = entry
                        self.controller.set_active_tool(ToolMode.CROP_MANUAL)
                        self.controller.handle_crop_rect_changed(0.1, 0.1, 0.6, 0.7, True)
                        self.controller.handle_crop_rotation_changed(1.5, True)
                        self.controller.state.config = self._turned(self.controller.state.config, turns)

                        self.controller.revert_active_tool()

                        geo, expected = self.controller.state.config.geometry, self._turned(entry, turns).geometry
                        self._assert_same_rect(geo.crop_rect, expected.crop_rect)
                        self.assertEqual(replace(geo, crop_rect=None), replace(expected, crop_rect=None))

    def test_esc_after_rotate_cw_gives_the_turned_crop(self):
        self._apply_session_updates()
        geometry = replace(self.controller.state.config.geometry, crop_rect=(0.2, 0.15, 0.8, 0.5))
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        self.controller.set_active_tool(ToolMode.CROP_MANUAL)
        self.controller.state.config = self._turned(self.controller.state.config, (-1,))

        self.controller.revert_active_tool()

        self._assert_same_rect(self.controller.state.config.geometry.crop_rect, (0.5, 0.2, 0.85, 0.8))
        self.assertEqual(self.controller.state.config.geometry.rotation, 3)

    def test_esc_puts_back_the_analysis_region_in_the_turned_orientation(self):
        self._apply_session_updates()
        base = self.controller.state.config
        entry = replace(base, process=replace(base.process, analysis_rect=(0.2, 0.15, 0.8, 0.5)))
        for turns in self._TURNS:
            with self.subTest(turns=turns):
                self.controller.state.config = entry
                self.controller.set_active_tool(ToolMode.ANALYSIS_DRAW)
                self.controller.handle_analysis_rect_changed(0.1, 0.1, 0.6, 0.7, True)
                self.controller.state.config = self._turned(self.controller.state.config, turns)

                self.controller.revert_active_tool()

                expected = self._turned(entry, turns)
                self._assert_same_rect(self.controller.state.config.process.analysis_rect, expected.process.analysis_rect)
                self.assertEqual(self.controller.state.config.geometry, expected.geometry)

    def test_esc_after_only_a_turn_writes_nothing(self):
        """The crop and the region already turned with the frame, so Esc adds no undo step."""
        self._apply_session_updates()
        base = self.controller.state.config
        entry = replace(
            base,
            geometry=replace(base.geometry, crop_rect=(0.23, 0.17, 0.81, 0.53), fine_rotation=0.5),
            process=replace(base.process, analysis_rect=(0.23, 0.17, 0.81, 0.53)),
        )
        for tool in (ToolMode.CROP_MANUAL, ToolMode.ANALYSIS_DRAW):
            for turns in self._TURNS:
                with self.subTest(tool=tool, turns=turns):
                    self.controller.state.config = entry
                    self.controller.set_active_tool(tool)
                    self.controller.state.config = turned = self._turned(entry, turns)
                    self.mock_session_manager.update_config.reset_mock()

                    self.controller.revert_active_tool()

                    self.mock_session_manager.update_config.assert_not_called()
                    self.assertEqual(self.controller.state.config, turned)

    def test_esc_on_another_frame_puts_nothing_back(self):
        self._apply_session_updates()
        self.controller.set_active_tool(ToolMode.CROP_MANUAL)
        self.controller.handle_crop_rect_changed(0.2, 0.2, 0.6, 0.6, True)
        self.controller.state.current_file_hash = "h2"

        self.controller.revert_active_tool()

        self.assertEqual(self.controller.state.config.geometry.crop_rect, (0.2, 0.2, 0.6, 0.6))
        self.assertEqual(self.controller.state.active_tool, ToolMode.NONE)

    def test_handle_crop_rect_changed_noop_when_tool_inactive(self):
        geometry = replace(self.controller.state.config.geometry, crop_rect=None)
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        self.controller.state.active_tool = ToolMode.NONE
        self.controller.request_render = MagicMock()

        self.controller.handle_crop_rect_changed(0.1, 0.1, 0.5, 0.5, True)

        self.mock_session_manager.update_config.assert_not_called()
        self.controller.request_render.assert_not_called()

    def test_handle_crop_rect_changed_does_not_deactivate_tool(self):
        geometry = replace(self.controller.state.config.geometry, crop_rect=(0.2, 0.2, 0.6, 0.5))
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        self.controller.state.active_tool = ToolMode.CROP_MANUAL
        self.controller.request_render = MagicMock()

        self.controller.handle_crop_rect_changed(0.3, 0.25, 0.7, 0.55, True)

        self.assertEqual(self.controller.state.active_tool, ToolMode.CROP_MANUAL)

    def test_handle_crop_rect_changed_live_drag_does_not_persist(self):
        geometry = replace(self.controller.state.config.geometry, crop_rect=(0.2, 0.2, 0.6, 0.5))
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        self.controller.state.active_tool = ToolMode.CROP_MANUAL
        self.controller.request_render = MagicMock()

        self.controller.handle_crop_rect_changed(0.3, 0.25, 0.7, 0.55, False)

        self.assertEqual(self.mock_session_manager.update_config.call_args.kwargs.get("persist"), False)
        self.controller.request_render.assert_not_called()

    def test_crop_rect_live_update_keeps_negative_peek_until_release(self):
        self.controller.state.preview_raw = np.zeros((8, 8, 3), dtype=np.float32)
        self.controller.state.negative_peek = True
        self.controller.state.active_tool = ToolMode.CROP_MANUAL
        self.mock_session_manager.update_config.side_effect = lambda config, **_kwargs: setattr(self.controller.state, "config", config)
        painted: list = []
        self.controller.image_updated.connect(lambda: painted.append(True))
        self.controller.request_render = MagicMock()

        self.controller.handle_crop_rect_changed(0.2, 0.2, 0.8, 0.8, False)

        self.assertTrue(self.controller.state.negative_peek)
        self.assertFalse(self.controller._render_debounce.isActive())
        self.assertFalse(self.controller.request_render.called)
        self.assertFalse(painted)
        self.assertFalse(self.mock_session_manager.update_config.call_args.kwargs.get("render", True))

    def test_crop_rect_commit_ends_negative_peek(self):
        self.controller.state.preview_raw = np.zeros((8, 8, 3), dtype=np.float32)
        self.controller.state.negative_peek = True
        self.controller.state.active_tool = ToolMode.CROP_MANUAL
        self.mock_session_manager.update_config.side_effect = lambda config, **_kwargs: setattr(self.controller.state, "config", config)
        self.controller.request_render = MagicMock()

        self.controller.handle_crop_rect_changed(0.2, 0.2, 0.8, 0.8, True)

        self.assertFalse(self.controller.state.negative_peek)
        self.controller.request_render.assert_called_once_with()

    def test_straighten_completion_ends_negative_peek(self):
        self.controller.state.preview_raw = np.zeros((8, 8, 3), dtype=np.float32)
        self.controller.state.negative_peek = True
        self.controller.state.active_tool = ToolMode.STRAIGHTEN
        self.mock_session_manager.update_config.side_effect = lambda config, **_kwargs: setattr(self.controller.state, "config", config)
        self.controller.request_render = MagicMock()

        self.controller.handle_straighten_completed(5.0)

        self.assertFalse(self.controller.state.negative_peek)
        self.controller.request_render.assert_called_once_with()

    def test_handle_crop_rect_changed_defers_bounds_invalidation(self):
        """During drag the auto-exposure bounds are left untouched (only flagged dirty),
        so the base cache survives and the frame doesn't re-normalize each step."""
        process = replace(self.controller.state.config.process, local_floors=(0.1, 0.2, 0.3), lock_bounds=False)
        self.controller.state.config = replace(self.controller.state.config, process=process)
        self.controller.state.active_tool = ToolMode.CROP_MANUAL
        self.controller.request_render = MagicMock()

        self.controller.handle_crop_rect_changed(0.2, 0.3, 0.8, 0.9, True)

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(saved_config.process.local_floors, (0.1, 0.2, 0.3))
        self.assertTrue(self.controller._crop_bounds_dirty)

    def test_leaving_crop_tool_invalidates_bounds_once(self):
        """Closing the crop tool with a pending change recomputes bounds a single time."""
        process = replace(
            self.controller.state.config.process,
            local_floors=(0.1, 0.2, 0.3),
            local_ceils=(0.4, 0.5, 0.6),
            lock_bounds=False,
        )
        self.controller.state.config = replace(self.controller.state.config, process=process)
        self.controller.state.active_tool = ToolMode.CROP_MANUAL
        self.controller._crop_bounds_dirty = True
        self.controller.request_render = MagicMock()

        self.controller.set_active_tool(ToolMode.NONE)

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(saved_config.process.local_floors, (0.0, 0.0, 0.0))
        self.assertEqual(saved_config.process.local_ceils, (0.0, 0.0, 0.0))
        self.assertFalse(self.controller._crop_bounds_dirty)
        self.controller.request_render.assert_called_once()

    def test_apply_auto_crop_exits_manual_crop_tool(self):
        """Enabling autocrop while the manual crop tool is active deactivates the tool."""
        self.controller.state.active_tool = ToolMode.CROP_MANUAL
        self.controller.request_render = MagicMock()

        self.controller.apply_auto_crop()

        self.assertEqual(self.controller.state.active_tool, ToolMode.NONE)

    def _seed_two_masks(self):
        from negpy.features.local.models import LocalAdjustmentsConfig, LocalMask

        verts = ((0.1, 0.1), (0.9, 0.1), (0.5, 0.9))
        masks = (
            LocalMask(vertices=verts, stops=-0.3, feather=0.02),
            LocalMask(vertices=verts, stops=0.3, feather=0.02),
        )
        self.controller.state.config = replace(self.controller.state.config, local=LocalAdjustmentsConfig(masks=masks))
        # Hidden-mask state is keyed by the open file's hash; give the tests one.
        self.controller.state.current_file_hash = "hashA"

    def test_set_local_mask_inverted_flips_only_that_mask(self):
        self._seed_two_masks()
        self.controller.request_render = MagicMock()

        self.controller.set_local_mask_inverted(1, True)

        saved = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual([m.invert for m in saved.local.masks], [False, True])
        self.controller.request_render.assert_called_once()

    def test_set_local_mask_visible_toggles_hidden_set(self):
        self._seed_two_masks()
        self.controller.canvas = None  # tolerate no registered canvas
        self.controller.set_local_mask_visible(1, False)
        self.assertEqual(self.controller.state.local_hidden_masks, {1})
        self.controller.set_local_mask_visible(1, True)
        self.assertEqual(self.controller.state.local_hidden_masks, set())

    def test_hidden_masks_persist_per_file_hash(self):
        self._seed_two_masks()
        self.controller.canvas = None
        self.controller.state.current_file_hash = "hashA"
        self.controller.set_local_mask_visible(1, False)
        self.assertEqual(self.controller.state.local_hidden_masks_by_hash["hashA"], {1})

        # Simulate switching away: another file's set is independent.
        self.controller.state.current_file_hash = "hashB"
        self.controller.state.local_hidden_masks = set()
        self.controller.set_local_mask_visible(0, False)
        self.assertEqual(self.controller.state.local_hidden_masks_by_hash["hashB"], {0})
        self.assertEqual(self.controller.state.local_hidden_masks_by_hash["hashA"], {1})

    def test_hidden_masks_cleared_hash_is_pruned(self):
        self._seed_two_masks()
        self.controller.canvas = None
        self.controller.state.current_file_hash = "hashA"
        self.controller.set_local_mask_visible(1, False)
        self.controller.set_local_mask_visible(1, True)
        self.assertNotIn("hashA", self.controller.state.local_hidden_masks_by_hash)

    def test_hidden_masks_clamped_when_mask_count_shrinks(self):
        from negpy.features.local.models import LocalAdjustmentsConfig, LocalMask

        self._seed_two_masks()  # 2 masks under hashA
        self.controller.canvas = None
        self.controller.set_local_mask_visible(1, False)
        self.assertEqual(self.controller.state.local_hidden_masks, {1})

        # Simulate an undo/redo/jump that swaps in a config with fewer masks: the stored
        # index 1 now points past the end and must be dropped from the returned set.
        verts = ((0.1, 0.1), (0.9, 0.1), (0.5, 0.9))
        one_mask = (LocalMask(vertices=verts, stops=-0.3, feather=0.02),)
        self.controller.state.config = replace(self.controller.state.config, local=LocalAdjustmentsConfig(masks=one_mask))
        self.assertEqual(self.controller.state.local_hidden_masks, set())

    def test_delete_local_mask_confirmed_remaps_view_indices(self):
        self._seed_two_masks()
        self.controller.request_render = MagicMock()
        self.controller.state.local_selected_mask = 1
        self.controller.state.local_hidden_masks = {1}

        with patch("negpy.desktop.view.confirm.confirm_delete_mask", return_value=True):
            self.controller.delete_local_mask(0)

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(len(saved_config.local.masks), 1)
        self.assertEqual(self.controller.state.local_selected_mask, 0)
        self.assertEqual(self.controller.state.local_hidden_masks, {0})

    def test_delete_local_mask_cancelled_is_noop(self):
        self._seed_two_masks()
        self.controller.request_render = MagicMock()
        self.mock_session_manager.update_config.reset_mock()

        with patch("negpy.desktop.view.confirm.confirm_delete_mask", return_value=False):
            self.controller.delete_local_mask(0)

        self.mock_session_manager.update_config.assert_not_called()

    def test_lasso_completion_adds_mask_and_exits_draw_mode(self):
        import numpy as np

        self.controller.state.active_tool = ToolMode.LOCAL_DRAW
        self.controller.state.last_metrics["uv_grid"] = np.zeros((2, 2, 2), dtype=np.float32)
        self.controller.request_render = MagicMock()

        self.controller.handle_local_mask_created("polygon", [(0.1, 0.1), (0.9, 0.1), (0.5, 0.9)])

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(len(saved_config.local.masks), 1)
        self.assertEqual(self.controller.state.active_tool, ToolMode.NONE)

    def test_a_card_edge_mask_needs_only_two_points(self):
        import numpy as np

        from negpy.features.local.models import MaskShape

        self.controller.state.active_tool = ToolMode.LOCAL_GRADIENT
        self.controller.state.last_metrics["uv_grid"] = np.zeros((2, 2, 2), dtype=np.float32)
        self.controller.request_render = MagicMock()

        self.controller.handle_local_mask_created("gradient", [(0.1, 0.1), (0.9, 0.9)])

        saved_config = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(len(saved_config.local.masks), 1)
        self.assertEqual(saved_config.local.masks[0].shape, MaskShape.GRADIENT)


class TestBatchExportFiltering(unittest.TestCase):
    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.side_effect = (
            lambda f: self.mock_session_manager.repo.load_file_settings(f["hash"]) or WorkspaceConfig()
        )

        self.mock_session_manager.state.uploaded_files = [
            {"name": "IMG_0001.cr2", "path": "/tmp/IMG_0001.cr2", "hash": "h1"},
            {"name": "IMG_0002.cr2", "path": "/tmp/IMG_0002.cr2", "hash": "h2"},
            {"name": "scan.tif", "path": "/tmp/scan.tif", "hash": "h3"},
        ]

        self.visible_indices = [0, 1, 2]
        self.mock_session_manager.asset_model = MagicMock()
        self.mock_session_manager.asset_model.visible_actual_indices_ordered.side_effect = lambda: list(self.visible_indices)

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            mock_pm_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(self.mock_session_manager)

        self.controller._ensure_valid_export_path = MagicMock(return_value="/tmp/out")
        self.controller._run_export_tasks = MagicMock()
        self.controller._confirm_bulk_export = MagicMock(return_value=True)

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

    def _captured_tasks(self):
        self.controller._run_export_tasks.assert_called_once()
        return self.controller._run_export_tasks.call_args.args[0]

    def test_export_all_with_no_filter(self):
        self.visible_indices = [0, 1, 2]
        self.controller.request_batch_export()
        tasks = self._captured_tasks()
        self.assertEqual([t.file_info["name"] for t in tasks], ["IMG_0001.cr2", "IMG_0002.cr2", "scan.tif"])

    def test_export_all_respects_filter(self):
        self.visible_indices = [0, 1]  # only IMG_*
        self.controller.request_batch_export()
        tasks = self._captured_tasks()
        self.assertEqual([t.file_info["name"] for t in tasks], ["IMG_0001.cr2", "IMG_0002.cr2"])

    def test_export_all_zero_matches_does_not_dispatch(self):
        self.visible_indices = []
        self.controller.request_batch_export()
        self.controller._run_export_tasks.assert_not_called()

    def test_export_all_preserves_display_order(self):
        self.visible_indices = [2, 0]  # reversed visible order from sort+filter
        self.controller.request_batch_export()
        tasks = self._captured_tasks()
        self.assertEqual([t.file_info["name"] for t in tasks], ["scan.tif", "IMG_0001.cr2"])

    def test_export_all_applies_current_export_to_all(self):
        self.visible_indices = [0, 1]
        self.controller.state.config = replace(
            self.controller.state.config,
            export=replace(self.controller.state.config.export, export_path="/orig"),
        )
        self.controller.request_batch_export()
        tasks = self._captured_tasks()
        for t in tasks:
            self.assertEqual(t.params.export.export_path, "/tmp/out")

    def test_batch_export_ignores_stale_per_file_export_settings(self):
        """A frame's saved export block never overrides the panel (issue #750: batch
        exports came out at the stale 2000px target while the panel said Original)."""
        self.visible_indices = [0, 1]
        session_export = replace(
            self.controller.state.config.export,
            export_resolution_mode=ExportResolutionMode.ORIGINAL.value,
            jpeg_quality=90,
        )
        self.controller.state.config = replace(self.controller.state.config, export=session_export)

        stale_export = replace(
            session_export,
            output_mode=ExportPresetOutputMode.SAME_AS_SOURCE,
            export_path="/stale/default",
            output_subfolder="old_sub",
            export_fmt=ExportFormat.PNG,
            export_color_space=ColorSpace.ADOBE_RGB.value,
            export_resolution_mode=ExportResolutionMode.TARGET_PX.value,
            export_target_long_edge_px=2000,
            paper_aspect_ratio="1:1",
            export_print_size=10.0,
            export_dpi=150,
            jpeg_quality=50,
            filename_pattern="{{ original_name }}_stale",
        )
        stale_config = replace(self.controller.state.config, export=stale_export)
        self.mock_session_manager.repo.load_file_settings.return_value = stale_config
        self.controller.request_batch_export()
        tasks = self._captured_tasks()
        self.assertEqual(len(tasks), 2)
        for t in tasks:
            for field in (
                "output_mode",
                "output_subfolder",
                "export_fmt",
                "export_color_space",
                "export_resolution_mode",
                "export_target_long_edge_px",
                "paper_aspect_ratio",
                "export_print_size",
                "export_dpi",
                "jpeg_quality",
                "filename_pattern",
            ):
                self.assertEqual(getattr(t.params.export, field), getattr(session_export, field), field)
                self.assertEqual(getattr(t.export_settings, field), getattr(session_export, field), field)
            # export_path is validated by _ensure_valid_export_path (mocked to /tmp/out)
            self.assertEqual(t.params.export.export_path, "/tmp/out")

    def test_composite_frames_export_beside_a_half_frame(self):
        """An HDR or stitched composite hash ends in "#hdr"/"#stitch". The sibling
        lookup read that suffix as a half index, and int("hdr") stopped the batch
        before any frame was written."""
        from negpy.features.hdr.models import hdr_hash
        from negpy.features.stitch.models import stitch_hash

        self.mock_session_manager.state.uploaded_files = [
            {"name": "bracket", "path": "/tmp/_DSC1722.NEF", "hash": hdr_hash(["h1", "h2"])},
            {"name": "panorama", "path": "/tmp/_DSC1730.NEF", "hash": stitch_hash(["h3", "h4"])},
            {"name": "left half", "path": "/tmp/scan.tif", "hash": "h5#1"},
        ]
        self.visible_indices = [0, 1, 2]
        self.controller.request_batch_export()
        tasks = self._captured_tasks()
        self.assertEqual([t.file_info["name"] for t in tasks], ["bracket", "panorama", "left half"])


class TestLinearOutputExportCurrentFile(unittest.TestCase):
    """Regression: exporting Linear Output for the *current* file (files=None) must
    reuse its full asset dict, not a bare {path, name, hash} — otherwise
    resolve_asset_rgbscan sees no green_path/blue_path and silently strips the RGB-scan
    triplet, so only the primary (red) narrowband exposure gets exported."""

    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.side_effect = (
            lambda f: self.mock_session_manager.repo.load_file_settings(f["hash"]) or WorkspaceConfig()
        )

        self.mock_session_manager.state.uploaded_files = [
            {
                "name": "IMG_0001_R.cr2",
                "path": "/tmp/IMG_0001_R.cr2",
                "hash": "h1",
                "green_path": "/tmp/IMG_0001_G.cr2",
                "blue_path": "/tmp/IMG_0001_B.cr2",
            }
        ]
        self.mock_session_manager.state.current_file_path = "/tmp/IMG_0001_R.cr2"
        self.mock_session_manager.state.current_file_hash = "h1"

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            mock_pm_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(self.mock_session_manager)

        self.controller.state.current_file_path = "/tmp/IMG_0001_R.cr2"
        self.controller.state.current_file_hash = "h1"
        self.controller._ensure_valid_export_path = MagicMock(return_value="/tmp/out")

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

    def test_current_file_triplet_survives_linear_export(self):
        # The write itself now runs in the export worker, so the triplet has to survive
        # into the dispatched task rather than into a direct call.
        files = [f for f in self.controller.state.uploaded_files]
        tasks = self.controller._linear_output_tasks(files, "/tmp/out")

        self.assertEqual(len(tasks), 1)
        rgbscan = tasks[0].options["rgbscan"]
        self.assertTrue(rgbscan.enabled)
        self.assertEqual(rgbscan.green_path, "/tmp/IMG_0001_G.cr2")
        self.assertEqual(rgbscan.blue_path, "/tmp/IMG_0001_B.cr2")


class TestLinearOutputDestination(unittest.TestCase):
    """Regression (#859): Linear Output built its own destination — always the absolute
    export path, always `<stem>_linear` — instead of the Export panel's destination rules.
    Selecting "Same as source" or a filename template did nothing under the Linear intent."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.source = os.path.join(self.tmp.name, "src", "IMG_0001.dng")
        os.makedirs(os.path.dirname(self.source))
        open(self.source, "w").close()

        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.file_info = {"name": "IMG_0001.dng", "path": self.source, "hash": "h1"}
        self.mock_session_manager.state.uploaded_files = [self.file_info]

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            mock_pm_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(self.mock_session_manager)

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
        self.tmp.cleanup()

    def _set_export(self, **kwargs):
        state = self.controller.state
        state.config = replace(state.config, export=replace(state.config.export, **kwargs))

    def _out_path(self, export_path="/abs/out"):
        tasks = self.controller._linear_output_tasks([self.file_info], export_path)
        self.assertEqual(len(tasks), 1)
        return tasks[0].out_path

    def test_same_as_source_writes_beside_the_source(self):
        self._set_export(output_mode=ExportPresetOutputMode.SAME_AS_SOURCE)
        self.assertEqual(self._out_path(), os.path.join(os.path.dirname(self.source), "IMG_0001_linear.tiff"))

    def test_subfolder_of_source_writes_into_the_subfolder(self):
        self._set_export(output_mode=ExportPresetOutputMode.SUBFOLDER_OF_SOURCE, output_subfolder="linear")
        expected = os.path.join(os.path.dirname(self.source), "linear", "IMG_0001_linear.tiff")
        self.assertEqual(self._out_path(), expected)

    def test_absolute_writes_to_the_export_path(self):
        self._set_export(output_mode=ExportPresetOutputMode.ABSOLUTE)
        self.assertEqual(self._out_path(), os.path.join("/abs/out", "IMG_0001_linear.tiff"))

    def test_filename_template_is_honoured_and_keeps_the_linear_suffix(self):
        # The suffix is not cosmetic: without it, "same as source" plus the default pattern
        # writes the dump over the source file it was decoded from.
        self._set_export(
            output_mode=ExportPresetOutputMode.ABSOLUTE,
            filename_pattern="{{ original_name }}_{{ format }}",
        )
        self.assertEqual(self._out_path(), os.path.join("/abs/out", "IMG_0001_TIFF_linear.tiff"))

    def test_format_variable_names_the_linear_format_not_the_print_one(self):
        self.controller.state.linear_format = "jxl"
        self._set_export(
            output_mode=ExportPresetOutputMode.ABSOLUTE,
            export_fmt=ExportFormat.JPEG,
            filename_pattern="{{ original_name }}_{{ format }}",
        )
        self.assertEqual(self._out_path(), os.path.join("/abs/out", "IMG_0001_JXL_linear.jxl"))

    def test_existing_file_is_renamed_unless_overwrite_is_set(self):
        out_dir = os.path.dirname(self.source)
        open(os.path.join(out_dir, "IMG_0001_linear.tiff"), "w").close()

        self._set_export(output_mode=ExportPresetOutputMode.SAME_AS_SOURCE, overwrite=False)
        self.assertEqual(self._out_path(), os.path.join(out_dir, "IMG_0001_linear_2.tiff"))

        self._set_export(overwrite=True)
        self.assertEqual(self._out_path(), os.path.join(out_dir, "IMG_0001_linear.tiff"))

    def test_unset_export_path_does_not_cancel_a_source_relative_export(self):
        # `not export_path` used to abort here: the source-relative modes never read the
        # path, so an empty one made Export do nothing at all, without a message.
        self._set_export(output_mode=ExportPresetOutputMode.SAME_AS_SOURCE, export_path="")
        self.assertEqual(self.controller._ensure_valid_export_path(), "")


class TestPresetExportCurrentFileTriplet(unittest.TestCase):
    """Regression: request_preset_export() (the "Export Presets" button's current-file
    scope) built a bare {path, name, hash} dict for every call, unconditionally — never
    looking up uploaded_files at all. Same failure mode as the Linear Output current-file
    bug: resolve_asset_rgbscan/resolve_asset_stitch see no green_path/blue_path and reset
    the triplet, so a preset export of the current file silently used only the primary
    (red) narrowband exposure instead of the merged RGB."""

    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.side_effect = (
            lambda f: self.mock_session_manager.repo.load_file_settings(f["hash"]) or WorkspaceConfig()
        )

        self.mock_session_manager.state.uploaded_files = [
            {
                "name": "IMG_0001_R.cr2",
                "path": "/tmp/IMG_0001_R.cr2",
                "hash": "h1",
                "green_path": "/tmp/IMG_0001_G.cr2",
                "blue_path": "/tmp/IMG_0001_B.cr2",
            }
        ]
        self.mock_session_manager.state.current_file_path = "/tmp/IMG_0001_R.cr2"
        self.mock_session_manager.state.current_file_hash = "h1"
        self.mock_session_manager.state.export_presets = [
            ExportPreset(name="JPEG", enabled=True, export_fmt=ExportFormat.JPEG),
        ]

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            mock_pm_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(self.mock_session_manager)

        self.controller.state.current_file_path = "/tmp/IMG_0001_R.cr2"
        self.controller.state.current_file_hash = "h1"
        self.controller._validate_preset_paths = MagicMock(return_value=True)
        self.controller._run_export_tasks = MagicMock()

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

    def test_current_file_triplet_survives_preset_export(self):
        self.controller.request_preset_export()

        self.controller._run_export_tasks.assert_called_once()
        tasks = self.controller._run_export_tasks.call_args.args[0]
        self.assertEqual(len(tasks), 1)
        rgbscan = tasks[0].params.rgbscan
        self.assertTrue(rgbscan.enabled)
        self.assertEqual(rgbscan.green_path, "/tmp/IMG_0001_G.cr2")
        self.assertEqual(rgbscan.blue_path, "/tmp/IMG_0001_B.cr2")


class TestPresetBatchExport(unittest.TestCase):
    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.side_effect = (
            lambda f: self.mock_session_manager.repo.load_file_settings(f["hash"]) or WorkspaceConfig()
        )

        self.mock_session_manager.state.uploaded_files = [
            {"name": "IMG_0001.cr2", "path": "/tmp/IMG_0001.cr2", "hash": "h1"},
            {"name": "IMG_0002.cr2", "path": "/tmp/IMG_0002.cr2", "hash": "h2"},
            {"name": "scan.tif", "path": "/tmp/scan.tif", "hash": "h3"},
        ]
        self.mock_session_manager.state.export_presets = [
            ExportPreset(name="JPEG", enabled=True, export_fmt=ExportFormat.JPEG),
            ExportPreset(name="TIFF", enabled=True, export_fmt=ExportFormat.TIFF),
        ]

        self.visible_indices = [0, 1, 2]
        self.mock_session_manager.asset_model = MagicMock()
        self.mock_session_manager.asset_model.visible_actual_indices_ordered.side_effect = lambda: list(self.visible_indices)

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            mock_pm_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(self.mock_session_manager)

        self.controller._validate_preset_paths = MagicMock(return_value=True)
        self.controller._run_export_tasks = MagicMock()
        self.controller._confirm_unopened_frames = MagicMock(return_value=True)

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

    def _captured_tasks(self):
        self.controller._run_export_tasks.assert_called_once()
        return self.controller._run_export_tasks.call_args.args[0]

    @patch("negpy.desktop.controller.QMessageBox.question")
    def test_preset_batch_export_respects_filter(self, mock_question):
        from PyQt6.QtWidgets import QMessageBox

        mock_question.return_value = QMessageBox.StandardButton.Yes
        self.visible_indices = [0, 1]
        self.controller.request_preset_batch_export()
        tasks = self._captured_tasks()
        self.assertEqual(len(tasks), 4)
        self.assertEqual([t.file_info["name"] for t in tasks], ["IMG_0001.cr2"] * 2 + ["IMG_0002.cr2"] * 2)

    @patch("negpy.desktop.controller.QMessageBox.question")
    def test_preset_batch_export_zero_visible_does_not_dispatch(self, mock_question):
        self.visible_indices = []
        self.controller.request_preset_batch_export()
        self.controller._run_export_tasks.assert_not_called()
        mock_question.assert_not_called()

    @patch("negpy.desktop.controller.QMessageBox.question")
    def test_preset_batch_export_cancel_does_not_dispatch(self, mock_question):
        from PyQt6.QtWidgets import QMessageBox

        mock_question.return_value = QMessageBox.StandardButton.Cancel
        self.controller.request_preset_batch_export()
        self.controller._run_export_tasks.assert_not_called()

    @patch("negpy.desktop.controller.QMessageBox.question")
    def test_preset_batch_export_confirmation_message(self, mock_question):
        from PyQt6.QtWidgets import QMessageBox

        mock_question.return_value = QMessageBox.StandardButton.Yes
        self.visible_indices = [0, 1, 2]
        self.controller.request_preset_batch_export()
        mock_question.assert_called_once()
        message = mock_question.call_args.args[2]
        self.assertIn("3 frames", message)
        self.assertIn("2 presets", message)
        self.assertIn("6 files", message)


class TestPresetExportSelected(unittest.TestCase):
    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.state.current_file_path = "/tmp/IMG_0002.cr2"
        self.mock_session_manager.state.current_file_hash = "h2"

        self.mock_session_manager.state.uploaded_files = [
            {"name": "IMG_0001.cr2", "path": "/tmp/IMG_0001.cr2", "hash": "h1"},
            {"name": "IMG_0002.cr2", "path": "/tmp/IMG_0002.cr2", "hash": "h2"},
            {"name": "scan.tif", "path": "/tmp/scan.tif", "hash": "h3"},
        ]
        self.mock_session_manager.state.export_presets = [
            ExportPreset(name="JPEG", enabled=True, export_fmt=ExportFormat.JPEG),
            ExportPreset(name="TIFF", enabled=True, export_fmt=ExportFormat.TIFF),
        ]
        self.mock_session_manager.state.selected_indices = [2, 0]

        self.visible_indices = [0, 1, 2]
        self.mock_session_manager.asset_model = MagicMock()
        self.mock_session_manager.asset_model.visible_actual_indices_ordered.side_effect = lambda: list(self.visible_indices)

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            mock_pm_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(self.mock_session_manager)

        self.controller._validate_preset_paths = MagicMock(return_value=True)
        self.controller._run_export_tasks = MagicMock()
        self.controller._confirm_unopened_frames = MagicMock(return_value=True)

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

    def test_preset_export_selected_confirms_and_uses_display_order(self):
        from PyQt6.QtWidgets import QMessageBox

        self.mock_session_manager.state.selected_indices = [2, 0]
        with patch("negpy.desktop.controller.QMessageBox.question") as mock_question:
            mock_question.return_value = QMessageBox.StandardButton.Yes
            self.controller.request_preset_export_selected()
            mock_question.assert_called_once()

        tasks = self.controller._run_export_tasks.call_args.args[0]
        self.assertEqual(len(tasks), 4)
        self.assertEqual([t.file_info["name"] for t in tasks], ["IMG_0001.cr2"] * 2 + ["scan.tif"] * 2)

    def test_preset_export_single_selection_uses_preview_frame(self):
        self.mock_session_manager.state.selected_indices = [0]
        self.mock_session_manager.state.selected_file_idx = 2
        self.mock_session_manager.state.current_file_path = "/tmp/scan.tif"
        self.controller.request_preset_export_selected()
        tasks = self.controller._run_export_tasks.call_args.args[0]
        self.assertEqual(len(tasks), 2)
        self.assertEqual({t.file_info["name"] for t in tasks}, {"scan.tif"})

    def test_preset_export_selected_skips_excluded(self):
        self.mock_session_manager.state.uploaded_files[0]["excluded"] = True
        with patch("negpy.desktop.controller.QMessageBox.question") as mock_question:
            self.controller.request_preset_export_selected()
            mock_question.assert_not_called()

        tasks = self.controller._run_export_tasks.call_args.args[0]
        self.assertEqual([t.file_info["name"] for t in tasks], ["scan.tif"] * 2)

    def test_preset_export_current_frame_menu_unchanged(self):
        self.controller.request_preset_export()
        tasks = self.controller._run_export_tasks.call_args.args[0]
        self.assertEqual(len(tasks), 2)
        self.assertEqual({t.file_info["name"] for t in tasks}, {"IMG_0002.cr2"})

    def test_batch_export_default_skips_rejected(self):
        self.mock_session_manager.state.uploaded_files[1]["excluded"] = True
        self.controller._ensure_valid_export_path = MagicMock(return_value="/tmp")
        self.controller._confirm_bulk_export = MagicMock(return_value=True)

        self.controller.request_batch_export()

        tasks = self.controller._run_export_tasks.call_args.args[0]
        names = [t.file_info["name"] for t in tasks]
        self.assertEqual(names, ["IMG_0001.cr2", "scan.tif"])

    def test_export_selected_skips_rejected(self):
        self.mock_session_manager.state.uploaded_files[0]["excluded"] = True
        self.controller._ensure_valid_export_path = MagicMock(return_value="/tmp")
        self.controller._confirm_bulk_export = MagicMock(return_value=True)

        self.controller.request_export_selected()

        tasks = self.controller._run_export_tasks.call_args.args[0]
        self.assertEqual([t.file_info["name"] for t in tasks], ["scan.tif"])

    def test_batch_normalization_records_history_for_other_files(self):
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        self.controller._on_normalization_finished((0.1, 0.1, 0.1), (0.9, 0.9, 0.9), [])

        pushed = {c.args[0] for c in self.mock_session_manager.push_external_history.call_args_list}
        # The active file (h2) records its step via update_config(persist=True) instead.
        self.assertEqual(pushed, {"h1", "h3"})
        self.mock_session_manager.update_config.assert_called()

    def test_batch_normalization_writes_only_the_frames_it_measured(self):
        """A frame the Sheet filter hid was not measured, so it keeps what it had."""
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        self.controller._normalization_measured = {"h2", "h3"}

        self.controller._on_normalization_finished((0.1, 0.1, 0.1), (0.9, 0.9, 0.9), [])

        saved = {c.args[0] for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertNotIn("h1", saved)
        self.assertIn("h3", saved)

    def test_locked_frame_keeps_its_own_exposure_after_batch_analysis(self):
        locked_cfg = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, lock_bounds=True))
        self.mock_session_manager.repo.load_file_settings.side_effect = lambda h: locked_cfg if h == "h1" else None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()

        self.controller._on_normalization_finished((0.1, 0.1, 0.1), (0.9, 0.9, 0.9), [])

        saved = {c.args[0]: c.args[1] for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertNotIn("h1", saved)  # locked frame is never rewritten
        self.assertIn("h3", saved)
        self.assertTrue(saved["h3"].process.use_luma_average)
        pushed = {c.args[0] for c in self.mock_session_manager.push_external_history.call_args_list}
        self.assertNotIn("h1", pushed)  # not even entered into history

    def test_locked_active_frame_is_not_overwritten_in_memory(self):
        locked_cfg = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, lock_bounds=True))
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        self.mock_session_manager.state.config = locked_cfg  # h2, the active frame

        self.controller._on_normalization_finished((0.1, 0.1, 0.1), (0.9, 0.9, 0.9), [])

        self.mock_session_manager.update_config.assert_not_called()

    def test_status_message_reports_locked_and_outlier_frames(self):
        locked_cfg = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, lock_bounds=True))
        self.mock_session_manager.repo.load_file_settings.side_effect = lambda h: locked_cfg if h == "h1" else None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        msgs = []
        self.controller.status_message_requested.connect(lambda text, *_: msgs.append(text))

        self.controller._on_normalization_finished((0.1, 0.1, 0.1), (0.9, 0.9, 0.9), ["h3"])

        message = next(m for m in msgs if "far from the roll color keeps its own exposure and color" in m)
        self.assertIn("locked frame", message)
        self.assertIn("scan.tif", message)

    def test_batch_normalization_records_the_rolls_own_baseline_when_a_roll_is_active(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()

        with patch.object(rolls, "set_roll_normalization") as mock_set:
            self.controller._on_normalization_finished((0.1, 0.1, 0.1), (0.9, 0.9, 0.9), [])

        mock_set.assert_called_once_with(
            self.mock_session_manager.repo,
            "roll-1",
            (0.1, 0.1, 0.1),
            (0.9, 0.9, 0.9),
            outliers=(),
            axis=None,
            frames=("h1", "h2", "h3"),
            inputs=ANY,
            thin=None,
        )

    def test_outlier_keeps_its_own_bounds(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()

        with patch.object(rolls, "set_roll_normalization") as mock_set:
            self.controller._on_normalization_finished((0.1, 0.1, 0.1), (0.9, 0.9, 0.9), ["h1", "h2"])

        saved = {c.args[0]: c.args[1].process for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertFalse(saved["h1"].use_luma_average)
        self.assertFalse(saved["h1"].use_color_average)
        self.assertTrue(saved["h3"].use_luma_average)
        self.assertTrue(saved["h3"].use_color_average)
        active = self.mock_session_manager.update_config.call_args.args[0].process  # h2
        self.assertFalse(active.use_luma_average)
        self.assertFalse(active.use_color_average)
        self.assertEqual(mock_set.call_args.kwargs["outliers"], ("h1", "h2"))

    def test_pooled_axis_rides_on_inliers_and_is_recorded_with_the_baseline(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        axis = ((-1.0, -1.1, -1.2), (-0.4, -0.5, -0.6), None, 0.8)

        with patch.object(rolls, "set_roll_normalization") as mock_set:
            self.controller._on_normalization_finished((0.1, 0.1, 0.1), (0.9, 0.9, 0.9), ["h1"], axis)

        saved = {c.args[0]: c.args[1].process for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertFalse(saved["h1"].use_cast_average)
        self.assertTrue(saved["h3"].use_cast_average)
        self.assertEqual(saved["h3"].locked_neutral_axis, axis)
        self.assertEqual(mock_set.call_args.kwargs["axis"], axis)

    def _capture_background_runs(self) -> list:
        self.controller.background_normalization_requested.disconnect()
        tasks: list = []
        self.controller.background_normalization_requested.connect(tasks.append)
        read = patch.object(rolls, "thin_base_measured", return_value=True)
        read.start()
        self.addCleanup(read.stop)
        self.controller._waits_for_auto_crop = MagicMock(return_value=False)
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        return tasks

    def test_background_run_reads_the_film_base_of_a_roll_measured_without_it(self):
        tasks = self._capture_background_runs()
        saved = {"frames": ("h1", "h2", "h3")}
        with patch.object(rolls, "roll_normalization", return_value=saved), patch.object(rolls, "thin_base_measured", return_value=False):
            self.controller._run_background_baseline()
        self.assertEqual(len(tasks), 1)

    def test_the_open_frame_takes_the_rolls_film_base_and_measures_again(self):
        state = self.mock_session_manager.state
        lift = (1.0, 1.0, -0.9, -1.0, -1.1, 1.0, 1.0, 1.0, 0.1, 0.0)
        process = replace(WorkspaceConfig().process, local_floors=(-2.0,) * 3, local_ceils=(-1.0,) * 3, thin_lift=lift)
        state.config, state.current_file_hash = replace(WorkspaceConfig(), process=process), "h1"
        reference = (-0.9, -1.0, -1.1, 1.1, 1.0, 0.9)
        self.mock_session_manager.update_config.reset_mock()
        with patch.object(rolls, "thin_reference", return_value=reference):
            self.assertTrue(self.controller._take_thin_reference())
        taken = self.mock_session_manager.update_config.call_args.args[0].process
        self.assertEqual(taken.thin_reference, reference)
        self.assertIsNone(taken.thin_lift)
        self.assertFalse(taken.is_local_initialized)

    def test_a_frame_on_both_averages_renders_again_with_a_new_film_base(self):
        state = self.mock_session_manager.state
        reference = (-0.9, -1.0, -1.1, 1.1, 1.0, 0.9)
        for lock in (False, True):
            process = replace(WorkspaceConfig().process, use_luma_average=True, use_color_average=True, lock_bounds=lock)
            state.config, state.current_file_hash = replace(WorkspaceConfig(), process=process), "h1"
            with patch.object(rolls, "thin_reference", return_value=reference):
                self.assertEqual(self.controller._take_thin_reference(), not lock)

    def test_a_corrected_frame_on_both_averages_keeps_its_lift(self):
        """The panel reads the lift to show that the frame is corrected; Lock Bounds holds the saved one."""
        from negpy.features.exposure.normalization import LogNegativeBounds

        lift = (1.0, 1.0, -0.9, -1.0, -1.1, 1.0, 1.0, 1.0, 0.1, 0.0)
        bounds = LogNegativeBounds((-2.0,) * 3, (-1.0,) * 3)
        metrics = {"log_bounds_base": bounds, "log_bounds": bounds, "thin_lift": lift, "source_hash": "h1"}
        state = self.mock_session_manager.state
        for lock in (False, True):
            process = replace(WorkspaceConfig().process, use_luma_average=True, use_color_average=True, lock_bounds=lock)
            state.config, state.current_file_hash = replace(WorkspaceConfig(), process=process), "h1"
            self.mock_session_manager.update_config.reset_mock()
            self.controller._on_metrics_updated(dict(metrics))
            if lock:
                self.mock_session_manager.update_config.assert_not_called()
                continue
            saved = self.mock_session_manager.update_config.call_args.args[0].process
            self.assertEqual(saved.thin_lift, lift)
            self.assertFalse(saved.is_local_initialized)

    def test_a_measured_lift_refreshes_the_panel_once(self):
        from negpy.features.exposure.normalization import LogNegativeBounds

        lift = (1.0, 1.0, -0.9, -1.0, -1.1, 1.0, 1.0, 1.0, 0.1, 0.0)
        bounds = LogNegativeBounds((-2.0,) * 3, (-1.0,) * 3)
        metrics = {"log_bounds_base": bounds, "log_bounds": bounds, "thin_lift": lift, "source_hash": "h1"}
        state = self.mock_session_manager.state
        measured = replace(WorkspaceConfig().process, local_floors=bounds.floors, local_ceils=bounds.ceils, thin_lift=lift)
        for process, refreshes in ((WorkspaceConfig().process, 1), (measured, 0)):
            state.config, state.current_file_hash = replace(WorkspaceConfig(), process=process), "h1"
            refreshed = MagicMock()
            self.controller.config_updated.connect(refreshed)
            self.controller._on_metrics_updated(dict(metrics))
            self.controller.config_updated.disconnect(refreshed)
            self.assertEqual(refreshed.call_count, refreshes)

    def test_background_run_measures_a_new_frame_quietly(self):
        tasks = self._capture_background_runs()
        self.controller._waits_for_auto_crop.side_effect = lambda f, config=None: f["hash"] == "h3"

        with patch.object(rolls, "roll_normalization", return_value={"frames": ("h1",)}):
            self.controller._run_background_baseline()

        (task,) = tasks
        self.assertTrue(task.background)
        self.assertEqual([f.file_info["hash"] for f in task.frames], ["h1", "h2"])
        self.assertIsNone(self.controller._active_batch)
        self.assertTrue(self.controller.measuring_baseline())

    def test_background_run_goes_before_the_thumbnail_refresh(self):
        """Both use norm_thread, and a new roll's thumbnails can take minutes."""
        tasks = self._capture_background_runs()
        self.controller._thumbnail_render_running = True

        with (
            patch.object(rolls, "roll_normalization", return_value=None),
            patch.object(self.controller.thumbnail_render_worker, "cancel") as cancel,
        ):
            self.controller._run_background_baseline()
            self.controller._run_background_baseline()

        self.assertEqual(len(tasks), 1)
        cancel.assert_called_once_with(self.controller._thumbnail_render_generation)
        self.controller._thumbnail_render_running = False

    def test_background_run_reports_progress_and_clears_it(self):
        self._capture_background_runs()
        texts, bars = [], []
        self.controller.baseline_progress.connect(texts.append)
        self.controller.status_progress_requested.connect(lambda done, total: bars.append((done, total)))

        with patch.object(rolls, "roll_normalization", return_value=None):
            self.controller._run_background_baseline()
        self.controller._on_background_baseline_progress(1, 3, "a.tif", True)
        self.controller._thumbnail_render_running = True
        self.controller._on_background_baseline_progress(2, 3, "b.tif", True)
        self.controller._thumbnail_render_running = False
        self.controller._on_background_baseline_ended()

        self.assertEqual(texts, ["Roll average 0/3", "Roll average 1/3", "Roll average 2/3", ""])
        # A thumbnail refresh owns the bar while it runs.
        self.assertEqual(bars, [(0, 3), (1, 3), (0, 0)])

    def test_background_run_skips_a_roll_whose_baseline_knows_every_frame(self):
        tasks = self._capture_background_runs()
        for saved in ({"frames": ("h1", "h2", "h3", "h4")}, {"frames": None}):
            with patch.object(rolls, "roll_normalization", return_value=saved):
                self.controller._run_background_baseline()
        self.assertEqual(tasks, [])

    def test_background_run_hydrates_each_frame_once(self):
        self._capture_background_runs()
        del self.controller._waits_for_auto_crop
        self.mock_session_manager.state.current_file_hash = None
        files = self.mock_session_manager.state.uploaded_files

        with patch.object(rolls, "roll_normalization", return_value={"frames": None}):
            self.controller._run_background_baseline()
        self.assertEqual(self.mock_session_manager.config_for_asset.call_count, len(files))

    def _after_a_check(self, edits: set, settings: set) -> None:
        """A background check saw every frame; the next config_updated finds *edits* and *settings* written."""
        self._capture_background_runs()
        with patch.object(rolls, "roll_normalization", return_value={"frames": None}):
            self.controller._run_background_baseline()
        self.mock_session_manager.repo.take_edit_writes.return_value = edits
        self.mock_session_manager.repo.take_setting_writes.return_value = settings
        self.controller._background_baseline_timer.stop()

    def _edit_open_frame(self, **process) -> bool:
        """Edits the open frame's exposure (or *process* fields); True when the background check was scheduled."""
        state = self.mock_session_manager.state
        state.config = (
            replace(state.config, process=replace(state.config.process, **process))
            if process
            else replace(state.config, exposure=replace(state.config.exposure, density=state.config.exposure.density + 0.1))
        )
        self.controller.config_updated.emit()
        return self.controller._background_baseline_timer.isActive()

    def test_an_edit_that_moves_no_meter_input_schedules_no_background_check(self):
        self._after_a_check({"h2"}, {"sticky_config"})
        self.assertFalse(self._edit_open_frame())

    def test_a_metering_edit_schedules_the_background_check(self):
        self._after_a_check({"h2"}, {"sticky_config"})
        self.assertTrue(self._edit_open_frame(analysis_buffer=0.2))

    def test_a_write_that_moves_another_frames_meter_inputs_schedules_the_background_check(self):
        self._after_a_check({"h2", "h3"}, set())
        self.assertFalse(self._edit_open_frame())

        moved = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, analysis_buffer=0.2))
        self.mock_session_manager.config_for_asset.side_effect = lambda f: moved if f["hash"] == "h3" else WorkspaceConfig()
        self.assertTrue(self._edit_open_frame())

    def test_a_session_restore_setting_schedules_no_background_check(self):
        self._after_a_check(set(), {"session_active_path", "session_files"})
        self.assertFalse(self._edit_open_frame())

    def test_a_changed_roll_schedules_the_background_check(self):
        self._after_a_check(set(), {rolls.ROLLS_KEY})
        self.assertTrue(self._edit_open_frame())

    def test_turning_the_background_check_off_skips_it(self):
        tasks = self._capture_background_runs()
        self.mock_session_manager.state.auto_roll_average = False

        with patch.object(rolls, "roll_normalization", return_value=None):
            self.controller._run_background_baseline()
        self.assertEqual(tasks, [])

    def _slides(self, *hashes: str) -> None:
        """Frames *hashes* on the slide path, the rest negatives."""
        slide = _slide_config(WorkspaceConfig())
        self.mock_session_manager.state.current_file_hash = None
        self.mock_session_manager.config_for_asset.side_effect = lambda f: slide if f["hash"] in hashes else WorkspaceConfig()

    def test_background_run_leaves_slide_frames_out(self):
        tasks = self._capture_background_runs()
        self._slides("h2")

        with patch.object(rolls, "roll_normalization", return_value=None):
            self.controller._run_background_baseline()

        (task,) = tasks
        self.assertEqual([f.file_info["hash"] for f in task.frames], ["h1", "h3"])

    def test_a_slide_edit_starts_no_background_run(self):
        tasks = self._capture_background_runs()
        self._slides("h2")
        negatives = [f for f in self.mock_session_manager.state.uploaded_files if f["hash"] in ("h1", "h3")]
        saved = {"frames": ("h1", "h3"), "inputs": self.controller._meter_inputs(negatives)}

        with patch.object(rolls, "roll_normalization", return_value=saved):
            self.controller._run_background_baseline()
        self.assertEqual(tasks, [])

    def test_a_roll_of_slides_starts_no_background_run(self):
        tasks = self._capture_background_runs()
        self._slides("h1", "h2", "h3")

        with patch.object(rolls, "roll_normalization", return_value=None):
            self.controller._run_background_baseline()
        self.assertEqual(tasks, [])

    def test_background_run_measures_again_when_a_frames_crop_or_metering_changed(self):
        tasks = self._capture_background_runs()
        frames = [f for f in self.mock_session_manager.state.uploaded_files]
        current = self.controller._meter_inputs(frames)
        hashes = tuple(current)

        with patch.object(rolls, "roll_normalization", return_value={"frames": hashes, "inputs": current}):
            self.controller._run_background_baseline()
        self.assertEqual(tasks, [])

        stale = {**current, hashes[0]: "a crop ago"}
        with patch.object(rolls, "roll_normalization", return_value={"frames": hashes, "inputs": stale}):
            self.controller._run_background_baseline()
        self.assertEqual(len(tasks), 1)
        self.assertTrue(self.controller._background_baseline.remeasured)

    def test_a_background_run_that_moves_the_average_says_so(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        base = WorkspaceConfig().process
        riding = WorkspaceConfig(
            process=replace(base, use_luma_average=True, locked_floors=(0.2,) * 3, locked_ceils=(0.8,) * 3, baseline_source="roll:roll-1")
        )
        self.mock_session_manager.repo.load_file_settings.side_effect = lambda h: riding if h == "h1" else None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        self.controller._background_baseline = BackgroundBaseline("roll-1", None, ("h1", "h2", "h3"), {}, True)
        self.controller.set_status = MagicMock()

        with patch.object(rolls, "set_roll_normalization"):
            self.controller._on_background_baseline((0.1,) * 3, (0.9,) * 3, [], None)

        self.controller.set_status.assert_called_once_with("Roll average measured again: 1 frame took the new average", 4000)

    def test_roll_analysis_makes_use_average_the_rolls_value_and_outliers_keep_their_own(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()

        with (
            patch.object(rolls, "set_roll_normalization"),
            patch.object(rolls, "set_roll_defaults") as defaults,
            patch.object(rolls, "set_frame_override") as override,
        ):
            self.controller._on_normalization_finished((0.1,) * 3, (0.9,) * 3, ["h1"], None)

        defaults.assert_called_once_with(
            self.mock_session_manager.repo, "roll-1", use_luma_average=True, use_color_average=True, use_cast_average=False
        )
        locks = {c.args[2]: c.args[4] for c in override.call_args_list if c.args[3] == "baseline"}
        self.assertEqual(locks, {"h1": True, "h2": False, "h3": False})

    def test_background_baseline_is_saved_and_turns_no_average_on(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        self.controller._background_baseline = ("roll-1", None, ("h1", "h2", "h3"), {}, False)

        with patch.object(rolls, "set_roll_normalization") as mock_set:
            self.controller._on_background_baseline((0.1,) * 3, (0.9,) * 3, ["h1"], None)

        mock_set.assert_called_once_with(
            self.mock_session_manager.repo,
            "roll-1",
            (0.1,) * 3,
            (0.9,) * 3,
            outliers=("h1",),
            axis=None,
            frames=("h1", "h2", "h3"),
            inputs=ANY,
            thin=None,
        )
        self.mock_session_manager.repo.save_file_settings.assert_not_called()
        self.mock_session_manager.update_config.assert_not_called()
        self.assertFalse(self.controller.measuring_baseline())

    def test_background_baseline_moves_a_frame_riding_the_roll(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        base = WorkspaceConfig().process
        riding = WorkspaceConfig(
            process=replace(base, use_luma_average=True, locked_floors=(0.2,) * 3, locked_ceils=(0.8,) * 3, baseline_source="roll:roll-1")
        )
        self.mock_session_manager.repo.load_file_settings.side_effect = lambda h: riding if h == "h1" else None
        self.controller._background_baseline = ("roll-1", None, ("h1", "h2", "h3"), {}, False)

        with patch.object(rolls, "set_roll_normalization"):
            self.controller._on_background_baseline((0.1,) * 3, (0.9,) * 3, [], None)

        saved = {c.args[0]: c.args[1].process for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertEqual(list(saved), ["h1"])
        self.assertEqual(saved["h1"].locked_floors, (0.1,) * 3)
        self.assertTrue(saved["h1"].use_luma_average)
        self.assertFalse(saved["h1"].use_color_average)

    def test_background_baseline_leaves_a_frame_that_holds_the_same_average(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        base = WorkspaceConfig().process
        riding = WorkspaceConfig(
            process=replace(base, use_luma_average=True, locked_floors=(0.1,) * 3, locked_ceils=(0.9,) * 3, baseline_source="roll:roll-1")
        )
        self.mock_session_manager.repo.load_file_settings.side_effect = lambda h: riding if h == "h1" else None
        self.controller._background_baseline = BackgroundBaseline("roll-1", None, ("h1", "h2", "h3"), {}, True)

        with patch.object(rolls, "set_roll_normalization"):
            self.controller._on_background_baseline((0.1,) * 3, (0.9,) * 3, [], None)

        self.mock_session_manager.repo.save_file_settings.assert_not_called()
        self.mock_session_manager.frames_edited_offscreen.emit.assert_not_called()

    def test_background_run_measures_a_scene_once_the_roll_is_known(self):
        tasks = self._capture_background_runs()
        members = {"h2": (1, "s1", "Woods"), "h3": (1, "s1", "Woods")}

        with (
            patch.object(rolls, "scene_by_hash", return_value=members),
            patch.object(rolls, "roll_scenes", return_value=[("s1", {"name": "Woods"})]),
            patch.object(rolls, "roll_normalization", return_value={"frames": None}),
            patch.object(rolls, "scene_normalization", return_value=None),
        ):
            self.controller._run_background_baseline()

        (task,) = tasks
        self.assertEqual([f.file_info["hash"] for f in task.frames], ["h2", "h3"])
        self.assertEqual(self.controller._background_baseline[:3], ("roll-1", "s1", ("h2", "h3")))

    def test_background_scene_baseline_moves_only_the_frames_riding_that_scene(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        base = WorkspaceConfig().process

        def riding(source):
            return WorkspaceConfig(
                process=replace(base, use_luma_average=True, locked_floors=(0.2,) * 3, locked_ceils=(0.8,) * 3, baseline_source=source)
            )

        configs = {"h1": riding("roll:roll-1"), "h3": riding("scene:s1")}
        self.mock_session_manager.repo.load_file_settings.side_effect = configs.get
        self.controller._background_baseline = ("roll-1", "s1", ("h2", "h3"), {}, False)

        with (
            patch.object(rolls, "scene_by_hash", return_value={"h3": (1, "s1", "Woods")}),
            patch.object(rolls, "set_scene_normalization") as mock_scene,
        ):
            self.controller._on_background_baseline((0.1,) * 3, (0.9,) * 3, [], None)

        self.assertEqual(mock_scene.call_args.kwargs["frames"], ("h2", "h3"))
        saved = {c.args[0]: c.args[1].process for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertEqual(list(saved), ["h3"])
        self.assertEqual(saved["h3"].locked_floors, (0.1,) * 3)

    def test_turning_an_average_on_takes_the_saved_baseline(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.controller.set_roll_default = MagicMock()
        found = ({"floors": (0.1,) * 3, "ceils": (0.9,) * 3, "axis": None}, "roll:roll-1")

        with patch.object(rolls, "frame_saved_baseline", return_value=found):
            self.controller.set_roll_average(use_luma_average=True)

        args, kwargs = self.controller.set_roll_default.call_args
        self.assertEqual(args, ("baseline",))
        self.assertTrue(kwargs["use_luma_average"])
        self.assertIsNone(kwargs["roll_name"])
        self.assertEqual(kwargs["locked_floors"], (0.1,) * 3)
        self.assertEqual(kwargs["baseline_source"], "roll:roll-1")

    def test_turning_an_average_on_keeps_a_baseline_taken_from_a_frame(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        cfg = self.mock_session_manager.state.config
        self.mock_session_manager.state.config = replace(cfg, process=replace(cfg.process, baseline_source="frame:a.tif"))
        self.controller.set_roll_default = MagicMock()

        with patch.object(rolls, "frame_saved_baseline") as mock_found:
            self.controller.set_roll_average(use_luma_average=True)

        mock_found.assert_not_called()
        self.assertNotIn("locked_floors", self.controller.set_roll_default.call_args.kwargs)

    def _average_peek_setup(self, found=True):
        import numpy as np

        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.state.preview_raw = np.zeros((4, 4, 3), dtype=np.float32)
        self.controller.request_render = MagicMock()
        saved = ({"floors": (0.1,) * 3, "ceils": (0.9,) * 3, "axis": None, "outliers": ()}, "roll:roll-1")
        return patch.object(rolls, "frame_saved_baseline", return_value=saved if found else None)

    def test_the_average_peek_prints_on_the_roll_baseline_without_an_edit(self):
        with self._average_peek_setup():
            self.controller.toggle_average_peek()

        state = self.mock_session_manager.state
        self.assertTrue(state.average_peek)
        self.assertEqual(state.average_peek_axes, {"use_luma_average": True, "use_color_average": True, "use_cast_average": False})
        override = self.controller.request_render.call_args.kwargs["config_override"].process
        self.assertTrue(override.use_luma_average and override.use_color_average)
        self.assertEqual(override.locked_floors, (0.1,) * 3)
        self.assertFalse(state.config.process.use_luma_average)
        self.mock_session_manager.update_config.assert_not_called()

    def test_the_average_peek_waits_for_a_baseline(self):
        with self._average_peek_setup(found=False):
            self.controller.toggle_average_peek()
        self.assertFalse(self.mock_session_manager.state.average_peek)
        self.controller.request_render.assert_not_called()

    def test_the_average_peek_follows_the_user_to_the_next_frame(self):
        with self._average_peek_setup():
            self.controller.toggle_average_peek()
            self.controller.set_average_peek_axes(use_color_average=False)
            self.controller.request_render.reset_mock()
            self.controller._carry_average_peek()

        state = self.mock_session_manager.state
        self.assertTrue(state.average_peek)
        self.assertFalse(state.average_peek_axes["use_color_average"])
        self.assertIsNotNone(self.controller.request_render.call_args.kwargs["config_override"])

    def test_a_plain_render_on_another_frame_carries_the_peek(self):
        """Selecting a frame renders before its preview loads; that render is no edit to the peek."""
        from negpy.desktop.controller import AppController

        with self._average_peek_setup():
            self.controller.toggle_average_peek()
            self.controller._carry_average_peek = MagicMock()
            self.controller.request_render = lambda **kw: AppController.request_render(self.controller, **kw)
            self.mock_session_manager.state.current_file_hash = "other-frame"
            self.mock_session_manager.state.current_file_path = None
            self.controller.request_render()

        self.assertTrue(self.mock_session_manager.state.average_peek)
        self.controller._carry_average_peek.assert_called_once()

    def test_a_frame_with_no_average_ends_the_peek(self):
        with self._average_peek_setup():
            self.controller.toggle_average_peek()
        self.controller.request_render.reset_mock()
        with patch.object(rolls, "frame_saved_baseline", return_value=None):
            self.controller._carry_average_peek()

        self.assertFalse(self.mock_session_manager.state.average_peek)
        self.assertIsNone(self.controller.request_render.call_args.kwargs.get("config_override"))

    def test_keep_writes_the_peeks_averages_as_one_edit(self):
        self.controller.set_roll_average = MagicMock()
        with self._average_peek_setup():
            self.controller.toggle_average_peek()
            self.controller.set_average_peek_axes(use_color_average=False)
            self.controller.keep_average_peek()

        self.assertFalse(self.mock_session_manager.state.average_peek)
        self.controller.set_roll_average.assert_called_once_with(
            scope="scene", use_luma_average=True, use_color_average=False, use_cast_average=False
        )

    def test_the_peek_prints_a_scene_frame_on_the_roll_average_and_applies_it(self):
        self.controller.set_roll_average = MagicMock()
        by_scope = {
            None: ({"floors": (0.2,) * 3, "ceils": (0.8,) * 3, "axis": None, "outliers": ()}, "scene:s1"),
            "roll": ({"floors": (0.1,) * 3, "ceils": (0.9,) * 3, "axis": None, "outliers": ()}, "roll:roll-1"),
        }
        with (
            self._average_peek_setup(),
            patch.object(rolls, "frame_saved_baseline", side_effect=lambda _r, _id, _h, scope=None: by_scope.get(scope, by_scope[None])),
        ):
            self.controller.toggle_average_peek()
            self.controller.set_average_peek_scope("roll")
            override = self.controller.request_render.call_args.kwargs["config_override"].process
            self.controller.keep_average_peek()

        self.assertEqual(override.baseline_source, "roll:roll-1")
        self.assertEqual(self.controller.set_roll_average.call_args.kwargs["scope"], "roll")

    def test_use_roll_average_on_the_selection_skips_a_frame_with_no_baseline(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.state.selected_indices = [0, 2]
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        saved = ({"floors": (0.1,) * 3, "ceils": (0.9,) * 3, "axis": None, "outliers": ()}, "roll:roll-1")
        msgs = []
        self.controller.status_message_requested.connect(lambda text, *_: msgs.append(text))

        with patch.object(rolls, "frame_saved_baseline", side_effect=lambda _r, _id, h, _scope=None: saved if h == "h1" else None):
            self.controller.set_selection_average(True)

        written = {c.args[0]: c.args[1].process for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertEqual(list(written), ["h1"])
        self.assertTrue(written["h1"].use_luma_average and written["h1"].use_color_average)
        self.assertFalse(written["h1"].use_cast_average)
        self.assertEqual(written["h1"].baseline_source, "roll:roll-1")
        self.assertTrue(any("1 frame" in m for m in msgs))

    def test_use_own_measurement_turns_every_average_off(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.state.selected_indices = [0]
        base = WorkspaceConfig()
        riding = replace(base, process=replace(base.process, use_luma_average=True, use_cast_average=True))
        self.mock_session_manager.repo.load_file_settings.side_effect = lambda h: riding if h == "h1" else None

        self.controller.set_selection_average(False)

        p = self.mock_session_manager.repo.save_file_settings.call_args.args[1].process
        self.assertFalse(p.use_luma_average or p.use_color_average or p.use_cast_average)

    def test_no_pooled_axis_leaves_cast_average_off(self):
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()

        self.controller._on_normalization_finished((0.1, 0.1, 0.1), (0.9, 0.9, 0.9), [], None)

        saved = {c.args[0]: c.args[1].process for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertFalse(saved["h3"].use_cast_average)
        self.assertTrue(saved["h3"].use_color_average)

    def test_apply_normalization_roll_keeps_a_recorded_outlier_on_its_own_bounds(self):
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        data = {"floors": (0.1, 0.1, 0.1), "ceils": (0.9, 0.9, 0.9), "cast": (0.0, 0.0, 0.0), "outliers": ("h1",)}

        with (
            patch.object(rolls, "roll_normalization", return_value=data),
            patch.object(rolls, "roll_for_id", return_value={"name": "Tri-X"}),
        ):
            self.controller.apply_normalization_roll("roll-1")

        saved = {c.args[0]: c.args[1].process for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertFalse(saved["h1"].use_color_average)
        self.assertFalse(saved["h1"].use_luma_average)
        self.assertTrue(saved["h3"].use_color_average)

    def test_batch_normalization_does_not_touch_the_roll_store_without_an_active_roll(self):
        self.mock_session_manager.state.active_roll_id = None
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()

        with patch.object(rolls, "set_roll_normalization") as mock_set:
            self.controller._on_normalization_finished((0.1, 0.1, 0.1), (0.9, 0.9, 0.9), [])

        mock_set.assert_not_called()

    def _scene_setup(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        return patch.object(rolls, "scene_by_hash", return_value={"h1": (1, "s1", "Beach"), "h3": (1, "s1", "Beach")})

    def test_roll_analysis_skips_scene_members(self):
        with self._scene_setup(), patch.object(rolls, "set_roll_normalization") as mock_set:
            self.controller._on_normalization_finished((0.1, 0.1, 0.1), (0.9, 0.9, 0.9), [])

        saved = {c.args[0]: c.args[1] for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertEqual(set(saved), {"h2"})
        mock_set.assert_called_once()
        new_cfg = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(new_cfg.process.baseline_source, "roll:roll-1")

    def test_scene_analysis_writes_members_and_stores_on_the_scene(self):
        self.controller._normalization_scope = "s1"
        with (
            self._scene_setup(),
            patch.object(rolls, "set_roll_normalization") as mock_roll,
            patch.object(rolls, "set_scene_normalization") as mock_scene,
        ):
            self.controller._on_normalization_finished((0.1, 0.1, 0.1), (0.9, 0.9, 0.9), [])

        saved = {c.args[0]: c.args[1] for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertEqual(set(saved), {"h1", "h3"})
        self.assertEqual(saved["h1"].process.baseline_source, "scene:s1")
        mock_roll.assert_not_called()
        mock_scene.assert_called_once_with(
            self.mock_session_manager.repo,
            "roll-1",
            "s1",
            (0.1, 0.1, 0.1),
            (0.9, 0.9, 0.9),
            outliers=(),
            axis=None,
            frames=("h1", "h3"),
            inputs=ANY,
        )
        # h2, the active frame, is outside the scene, so its in-memory config is untouched.
        self.mock_session_manager.update_config.assert_not_called()

    def test_apply_normalization_roll_skips_scene_members(self):
        data = {"floors": (0.1, 0.1, 0.1), "ceils": (0.9, 0.9, 0.9), "cast": (0.0, 0.0, 0.0)}
        with (
            self._scene_setup(),
            patch.object(rolls, "roll_normalization", return_value=data),
            patch.object(rolls, "roll_for_id", return_value={"name": "Tri-X"}),
        ):
            self.controller.apply_normalization_roll("roll-1")

        saved = {c.args[0] for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertEqual(saved, {"h2"})

    def test_analyze_all_scenes_runs_each_scene_in_turn(self):
        by_hash = {"h1": (1, "s1", "Beach"), "h3": (2, "s2", "Night")}
        scenes = [("s1", {"name": "Beach"}), ("s2", {"name": "Night"})]
        emitted = []
        self.controller.normalization_requested.connect(emitted.append)
        with (
            patch.object(rolls, "scene_by_hash", return_value=by_hash),
            patch.object(rolls, "roll_scenes", return_value=scenes),
            patch.object(rolls, "set_scene_normalization") as mock_scene,
            patch.object(self.controller, "_confirm_normalization", return_value=True),
        ):
            self.mock_session_manager.state.active_roll_id = "roll-1"
            self.mock_session_manager.repo.load_file_settings.return_value = None
            self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
            self.controller.request_analyze_all_scenes()
            self.assertEqual([f.file_info["hash"] for f in emitted[0].frames], ["h1"])

            self.controller._on_normalization_finished((0.1, 0.1, 0.1), (0.9, 0.9, 0.9), [])
            self.assertEqual([f.file_info["hash"] for f in emitted[1].frames], ["h3"])
            self.assertEqual(self.controller._active_batch, "normalization")

            self.controller._on_normalization_finished((0.2, 0.2, 0.2), (0.8, 0.8, 0.8), [])
            self.assertIsNone(self.controller._active_batch)

        self.assertEqual([c.args[2] for c in mock_scene.call_args_list], ["s1", "s2"])

    def test_reanalyze_puts_each_selected_frame_on_fresh_own_bounds(self):
        """h1 is locked, h2 the open frame and h3 a frame off screen, both following the roll."""
        emitted = []
        self.controller.normalization_requested.connect(emitted.append)
        base = WorkspaceConfig()

        def config(h):
            proc = replace(base.process, local_floors=(0.1, 0.1, 0.1), local_ceils=(0.9, 0.9, 0.9))
            proc = replace(proc, use_luma_average=True, use_color_average=True, use_cast_average=True, lock_bounds=h == "h1")
            return replace(base, process=proc)

        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.state.config = config("h2")
        self.mock_session_manager.config_for_asset.side_effect = lambda f: config(f["hash"])
        self.mock_session_manager.state.selected_indices = [0, 1, 2]
        self.controller.reanalyze_selection()

        self.assertEqual(emitted, [])
        saved = {c.args[0]: c.args[1].process for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertEqual(set(saved), {"h3"})
        opened = self.mock_session_manager.update_config.call_args.args[0].process
        for proc in (saved["h3"], opened):
            self.assertFalse(proc.use_luma_average or proc.use_color_average or proc.use_cast_average)
            self.assertFalse(proc.is_local_initialized)

    def test_cancel_clears_the_scene_queue(self):
        self.controller._scene_queue = ["s2"]
        self.controller._on_normalization_cancelled()
        self.assertEqual(self.controller._scene_queue, [])

    def test_group_as_scene_needs_a_roll(self):
        self.mock_session_manager.state.active_roll_id = None
        self.mock_session_manager.state.selected_indices = [0, 1]
        with patch.object(rolls, "create_scene") as mock_create:
            self.assertIsNone(self.controller.request_group_as_scene("Beach"))
        mock_create.assert_not_called()

    def test_group_as_scene_uses_the_selection(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.state.selected_indices = [0, 2]
        with patch.object(rolls, "create_scene", return_value="s1") as mock_create:
            self.assertEqual(self.controller.request_group_as_scene("Beach"), "s1")
        mock_create.assert_called_once_with(self.mock_session_manager.repo, "roll-1", "Beach", ["h1", "h3"])
        self.mock_session_manager.refresh_scene_marks.assert_called_once()

    def test_only_the_rolls_first_scene_announces_itself(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.state.selected_indices = [0]
        fired = []
        self.controller.first_scene_created.connect(lambda: fired.append(True))

        with patch.object(rolls, "roll_scenes", return_value=[]), patch.object(rolls, "create_scene", return_value="s1"):
            self.controller.request_group_as_scene("Beach")
        with patch.object(rolls, "roll_scenes", return_value=[("s1", {})]), patch.object(rolls, "create_scene", return_value="s2"):
            self.controller.request_group_as_scene("Night")

        self.assertEqual(fired, [True])

    def test_detect_scenes_measures_frames_outside_scenes_without_asking(self):
        emitted = []
        self.controller.normalization_requested.connect(emitted.append)
        with (
            patch.object(rolls, "scene_by_hash", return_value={"h2": (1, "s1", "Beach")}),
            patch.object(self.controller, "_confirm_normalization") as mock_confirm,
            patch.object(self.controller, "_waits_for_auto_crop", return_value=False),
        ):
            self.mock_session_manager.state.active_roll_id = "roll-1"
            self.controller.request_detect_scenes()

        mock_confirm.assert_not_called()
        self.assertTrue(emitted[0].detect)
        self.assertEqual([f.file_info["hash"] for f in emitted[0].frames], ["h1", "h3"])

    def test_detect_scenes_reads_the_frames_in_scan_order_whatever_the_sort(self):
        """Scan order counts in detection, so a Scene or Date sort must not reorder the frames."""
        emitted = []
        self.controller.normalization_requested.connect(emitted.append)
        self.visible_indices = [2, 1, 0]
        with (
            patch.object(rolls, "scene_by_hash", return_value={}),
            patch.object(self.controller, "_waits_for_auto_crop", return_value=False),
        ):
            self.mock_session_manager.state.active_roll_id = "roll-1"
            self.controller.request_detect_scenes()

        self.assertEqual([f.file_info["name"] for f in emitted[0].frames], ["IMG_0001.cr2", "IMG_0002.cr2", "scan.tif"])

    def test_detected_groups_become_found_scenes_with_free_names(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        fired = []
        self.controller.scenes_detected.connect(lambda: fired.append(True))
        with (
            patch.object(rolls, "roll_scenes", return_value=[("s1", {"name": "Scene 1"})]),
            patch.object(rolls, "create_scene") as mock_create,
        ):
            self.controller._on_scenes_detected([["h1", "h3"], ["h2"]])

        self.assertEqual(
            self.mock_session_manager.state.found_scenes,
            [{"roll": "roll-1", "name": "Scene 2", "hashes": ["h1", "h3"]}, {"roll": "roll-1", "name": "Scene 3", "hashes": ["h2"]}],
        )
        mock_create.assert_not_called()
        self.mock_session_manager.refresh_scene_marks.assert_called_once()
        self.assertEqual(fired, [True])

    def test_accepting_a_found_scene_groups_it_and_analyzes_it_at_once(self):
        state = self.mock_session_manager.state
        state.active_roll_id = "roll-1"
        state.found_scenes = [
            {"roll": "roll-1", "name": "Scene 2", "hashes": ["h1", "h3"]},
            {"roll": "roll-1", "name": "Scene 3", "hashes": ["h2"]},
        ]
        emitted = []
        self.controller.normalization_requested.connect(emitted.append)
        with (
            patch.object(rolls, "create_scene", return_value="s2") as mock_create,
            patch.object(rolls, "scene_by_hash", return_value={"h1": (2, "s2", "Pool"), "h3": (2, "s2", "Pool")}),
            patch.object(self.controller, "_confirm_normalization") as mock_confirm,
        ):
            self.controller.accept_found_scenes({0: "Pool"})

        mock_create.assert_called_once_with(self.mock_session_manager.repo, "roll-1", "Pool", ["h1", "h3"])
        self.assertEqual([s["name"] for s in state.found_scenes], ["Scene 3"])
        mock_confirm.assert_not_called()
        self.assertEqual(self.controller._normalization_scope, "s2")
        self.assertEqual([f.file_info["hash"] for f in emitted[0].frames], ["h1", "h3"])

    def test_adding_frames_to_a_found_scene_moves_them_out_of_their_old_one(self):
        state = self.mock_session_manager.state
        state.found_scenes = [
            {"roll": "roll-1", "name": "Scene 2", "hashes": ["h1", "h2"]},
            {"roll": "roll-1", "name": "Scene 3", "hashes": ["h3"]},
        ]
        state.selected_indices = [1, 2]

        self.controller.add_to_found_scene(1)

        self.assertEqual([sorted(s["hashes"]) for s in state.found_scenes], [["h1"], ["h2", "h3"]])
        self.mock_session_manager.refresh_scene_marks.assert_called_once()

    def test_a_found_scene_left_empty_drops_out(self):
        state = self.mock_session_manager.state
        state.found_scenes = [
            {"roll": "roll-1", "name": "Scene 2", "hashes": ["h1"]},
            {"roll": "roll-1", "name": "Scene 3", "hashes": ["h3"]},
        ]
        state.selected_indices = [0]

        self.controller.add_to_found_scene(1)

        self.assertEqual([(s["name"], sorted(s["hashes"])) for s in state.found_scenes], [("Scene 3", ["h1", "h3"])])

    def test_removing_frames_from_found_scenes_leaves_them_with_the_roll(self):
        state = self.mock_session_manager.state
        state.found_scenes = [
            {"roll": "roll-1", "name": "Scene 2", "hashes": ["h1", "h2"]},
            {"roll": "roll-1", "name": "Scene 3", "hashes": ["h3"]},
        ]
        state.selected_indices = [1, 2]

        with patch.object(rolls, "remove_from_scenes") as mock_remove:
            self.controller.remove_from_found_scene()

        self.assertEqual(state.found_scenes, [{"roll": "roll-1", "name": "Scene 2", "hashes": ["h1"]}])
        mock_remove.assert_not_called()

    def test_discarding_found_scenes_forgets_them(self):
        state = self.mock_session_manager.state
        state.found_scenes = [
            {"roll": "roll-1", "name": "Scene 2", "hashes": ["h1"]},
            {"roll": "roll-1", "name": "Scene 3", "hashes": ["h2"]},
        ]

        with patch.object(rolls, "create_scene") as mock_create:
            self.controller.discard_found_scenes([1])

        self.assertEqual([s["name"] for s in state.found_scenes], ["Scene 2"])
        mock_create.assert_not_called()
        self.mock_session_manager.refresh_scene_marks.assert_called_once()

    def test_apply_normalization_roll_is_a_noop_for_an_unanalyzed_roll(self):
        with patch.object(rolls, "roll_normalization", return_value=None):
            self.controller.apply_normalization_roll("roll-1")

        self.mock_session_manager.repo.save_file_settings.assert_not_called()
        self.mock_session_manager.update_config.assert_not_called()

    def test_apply_normalization_roll_loads_the_saved_baseline_onto_every_file(self):
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        data = {"floors": (0.1, 0.1, 0.1), "ceils": (0.9, 0.9, 0.9), "cast": (0.0, 0.0, 0.0)}

        with (
            patch.object(rolls, "roll_normalization", return_value=data),
            patch.object(rolls, "roll_for_id", return_value={"name": "Tri-X"}),
        ):
            self.controller.apply_normalization_roll("roll-1")

        saved = {c.args[0]: c.args[1] for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertEqual(set(saved), {"h1", "h2", "h3"})
        self.assertTrue(saved["h1"].process.use_luma_average)
        self.assertTrue(saved["h1"].process.use_color_average)
        self.assertEqual(saved["h1"].process.locked_floors, (0.1, 0.1, 0.1))
        self.assertEqual(saved["h1"].process.roll_name, "Tri-X")
        # h2 is the active frame -- its in-memory state also updates via update_config.
        pushed = {c.args[0] for c in self.mock_session_manager.push_external_history.call_args_list}
        self.assertEqual(pushed, {"h1", "h3"})
        self.mock_session_manager.update_config.assert_called_once()
        new_cfg = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(new_cfg.process.roll_name, "Tri-X")

    def test_apply_normalization_roll_skips_locked_frames(self):
        locked_cfg = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, lock_bounds=True))
        self.mock_session_manager.repo.load_file_settings.side_effect = lambda h: locked_cfg if h == "h1" else None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        data = {"floors": (0.1, 0.1, 0.1), "ceils": (0.9, 0.9, 0.9), "cast": (0.0, 0.0, 0.0)}

        with (
            patch.object(rolls, "roll_normalization", return_value=data),
            patch.object(rolls, "roll_for_id", return_value={"name": "Tri-X"}),
        ):
            self.controller.apply_normalization_roll("roll-1")

        saved = {c.args[0]: c.args[1] for c in self.mock_session_manager.repo.save_file_settings.call_args_list}
        self.assertNotIn("h1", saved)  # locked frame keeps its own exposure
        self.assertIn("h3", saved)

    def test_set_roll_baseline_from_frame_saves_the_frames_own_bounds(self):
        cfg = WorkspaceConfig()
        self.mock_session_manager.state.config = replace(
            cfg, process=replace(cfg.process, local_floors=(0.1, 0.2, 0.3), local_ceils=(0.9, 0.8, 0.7))
        )

        with (
            patch.object(rolls, "set_roll_normalization") as mock_set,
            patch.object(self.controller, "apply_normalization_roll") as mock_apply,
        ):
            self.controller.set_roll_baseline_from_frame("roll-1")

        mock_set.assert_called_once_with(self.mock_session_manager.repo, "roll-1", (0.1, 0.2, 0.3), (0.9, 0.8, 0.7))
        mock_apply.assert_called_once_with("roll-1")

    def test_set_roll_baseline_from_a_corrected_frame_saves_the_scans_own_densities(self):
        from negpy.features.process.thin import lifted_logs

        lift = (1.0, 1.0, -0.9, -1.0, -1.1, 1.0, 1.0, 1.0, 0.1, 0.0)
        process = replace(WorkspaceConfig().process, thin_lift=lift)
        floors, ceils = (-1.9, -2.0, -2.1), (-0.95, -1.05, -1.15)
        process = replace(process, local_floors=lifted_logs(process, floors), local_ceils=lifted_logs(process, ceils))
        self.assertLess(process.local_floors[1], floors[1] - 0.3)
        self.mock_session_manager.state.config = replace(WorkspaceConfig(), process=process)

        with patch.object(rolls, "set_roll_normalization") as mock_set, patch.object(self.controller, "apply_normalization_roll"):
            self.controller.set_roll_baseline_from_frame("roll-1")

        for got, want in zip(mock_set.call_args.args[2] + mock_set.call_args.args[3], floors + ceils):
            self.assertAlmostEqual(got, want, places=3)

    def test_set_roll_baseline_from_frame_takes_its_own_measurement_not_the_average(self):
        """A frame on the average renders the average; Use This Frame means the frame itself."""
        cfg = WorkspaceConfig()
        self.mock_session_manager.state.config = replace(
            cfg,
            process=replace(
                cfg.process,
                local_floors=(0.1, 0.2, 0.3),
                local_ceils=(0.9, 0.8, 0.7),
                locked_floors=(0.4, 0.4, 0.4),
                locked_ceils=(0.6, 0.6, 0.6),
                use_luma_average=True,
                use_color_average=True,
            ),
        )

        with patch.object(rolls, "set_roll_normalization") as mock_set, patch.object(self.controller, "apply_normalization_roll"):
            self.controller.set_roll_baseline_from_frame("roll-1")

        mock_set.assert_called_once_with(self.mock_session_manager.repo, "roll-1", (0.1, 0.2, 0.3), (0.9, 0.8, 0.7))

    def test_set_roll_baseline_from_frame_needs_a_metered_frame(self):
        """An unrendered frame has all-zero bounds; writing those would blank the roll."""
        self.mock_session_manager.state.config = WorkspaceConfig()

        with (
            patch.object(rolls, "set_roll_normalization") as mock_set,
            patch.object(self.controller, "apply_normalization_roll") as mock_apply,
        ):
            self.controller.set_roll_baseline_from_frame("roll-1")

        mock_set.assert_not_called()
        mock_apply.assert_not_called()

    def test_set_process_mode_locks_the_film_card_when_a_roll_is_active(self):
        """Editing is a plain per-frame write now, same as any other Roll-tab card
        (set_roll_default) -- Apply to Whole Roll is the only thing that pushes it out."""
        from negpy.features.process.models import ProcessMode

        self.mock_session_manager.state.active_roll_id = "roll-1"

        state = self.mock_session_manager.state
        self.mock_session_manager.update_config.side_effect = lambda cfg, **_kw: setattr(state, "config", cfg)
        with (
            patch.object(rolls, "set_frame_override") as mock_lock,
            patch.object(rolls, "frame_override_cards", return_value=set()),
        ):
            self.controller.set_process_mode(ProcessMode.BW)

        mock_lock.assert_called_once_with(self.mock_session_manager.repo, "roll-1", "h2", "film", True, baseline=ANY)

    def test_set_process_mode_does_not_touch_the_roll_without_an_active_roll(self):
        from negpy.features.process.models import ProcessMode

        self.mock_session_manager.state.active_roll_id = None

        with patch.object(rolls, "set_frame_override") as mock_lock:
            self.controller.set_process_mode(ProcessMode.BW)

        mock_lock.assert_not_called()

    def test_set_process_mode_does_not_relock_an_already_locked_film_card(self):
        from negpy.features.process.models import ProcessMode

        self.mock_session_manager.state.active_roll_id = "roll-1"

        with (
            patch.object(rolls, "set_frame_override") as mock_lock,
            patch.object(rolls, "frame_override_cards", return_value={"film"}),
        ):
            self.controller.set_process_mode(ProcessMode.BW)

        mock_lock.assert_not_called()

    def test_set_positive_source_locks_the_film_card_when_a_roll_is_active(self):
        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.state.config = _slide_config(self.mock_session_manager.state.config)

        state = self.mock_session_manager.state
        self.mock_session_manager.update_config.side_effect = lambda cfg, **_kw: setattr(state, "config", cfg)
        with (
            patch.object(rolls, "set_frame_override") as mock_lock,
            patch.object(rolls, "frame_override_cards", return_value=set()),
        ):
            self.controller.set_positive_source(True)

        mock_lock.assert_called_once_with(self.mock_session_manager.repo, "roll-1", "h2", "film", True, baseline=ANY)

    def test_set_positive_source_does_not_touch_the_roll_without_an_active_roll(self):
        self.mock_session_manager.state.active_roll_id = None
        self.mock_session_manager.state.config = _slide_config(self.mock_session_manager.state.config)

        with patch.object(rolls, "set_frame_override") as mock_lock:
            self.controller.set_positive_source(True)

        mock_lock.assert_not_called()

    def test_set_positive_source_leaves_auto_density_grade_on(self):
        """Auto Density/Auto Grade meter a raw slide and a Positive frame alike, so the
        toggle carries them over as they are."""
        self.mock_session_manager.state.active_roll_id = None
        cfg = _slide_config(self.mock_session_manager.state.config)
        self.mock_session_manager.state.config = replace(
            cfg, exposure=replace(cfg.exposure, auto_exposure=True, auto_normalize_contrast=True)
        )

        self.controller.set_positive_source(True)

        passed = self.mock_session_manager.update_config.call_args.args[0]
        self.assertTrue(passed.exposure.auto_exposure)
        self.assertTrue(passed.exposure.auto_normalize_contrast)

    def test_set_positive_source_leaves_a_deliberate_auto_choice_alone(self):
        self.mock_session_manager.state.active_roll_id = None
        cfg = _slide_config(self.mock_session_manager.state.config)
        self.mock_session_manager.state.config = replace(
            cfg, exposure=replace(cfg.exposure, auto_exposure=False, auto_normalize_contrast=False)
        )

        self.controller.set_positive_source(True)

        passed = self.mock_session_manager.update_config.call_args.args[0]
        self.assertFalse(passed.exposure.auto_exposure)
        self.assertFalse(passed.exposure.auto_normalize_contrast)

    def test_set_positive_source_off_leaves_auto_density_grade_off(self):
        self.mock_session_manager.state.active_roll_id = None
        self.mock_session_manager.state.config = _positive_slide_config(self.mock_session_manager.state.config)

        self.controller.set_positive_source(False)

        passed = self.mock_session_manager.update_config.call_args.args[0]
        self.assertFalse(passed.exposure.auto_exposure)
        self.assertFalse(passed.exposure.auto_normalize_contrast)

    def test_leaving_slide_drops_positive_and_restores_the_autos(self):
        """Positive is Slide-only, so a mode switch away from Slide clears it, and Auto
        Density/Auto Grade go back to the negative's default (auto_meter_for_mode)."""
        from negpy.features.process.models import ProcessMode

        self.mock_session_manager.state.active_roll_id = None
        self.mock_session_manager.state.config = _positive_slide_config(self.mock_session_manager.state.config)

        self.controller.set_process_mode(ProcessMode.C41)

        passed = self.mock_session_manager.update_config.call_args.args[0]
        self.assertFalse(passed.process.positive_source)
        self.assertTrue(passed.exposure.auto_exposure)
        self.assertTrue(passed.exposure.auto_normalize_contrast)

    def test_request_reset_roll_resets_every_visible_frame(self):
        self.controller.request_reset_roll()

        visible = [self.mock_session_manager.state.uploaded_files[i] for i in self.visible_indices]
        self.mock_session_manager.reset_roll.assert_called_once_with(visible)

    def test_request_reset_roll_with_nothing_visible_does_nothing(self):
        self.visible_indices = []

        self.controller.request_reset_roll()

        self.mock_session_manager.reset_roll.assert_not_called()

    def test_batch_normalization_offers_other_files_for_a_thumbnail_refresh(self):
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()

        self.controller._on_normalization_finished((0.1, 0.1, 0.1), (0.9, 0.9, 0.9), [])

        self.mock_session_manager.frames_edited_offscreen.emit.assert_called_once_with(["h1", "h3"])

    def test_apply_normalization_roll_offers_other_files_for_a_thumbnail_refresh(self):
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.return_value = WorkspaceConfig()
        data = {"floors": (0.1, 0.1, 0.1), "ceils": (0.9, 0.9, 0.9), "cast": (0.0, 0.0, 0.0)}

        with (
            patch.object(rolls, "roll_normalization", return_value=data),
            patch.object(rolls, "roll_for_id", return_value={"name": "Roll A"}),
        ):
            self.controller.apply_normalization_roll("roll-1")

        self.mock_session_manager.frames_edited_offscreen.emit.assert_called_once_with(["h1", "h3"])


class TestSessionRestore(unittest.TestCase):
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
        self.controller.request_asset_discovery = MagicMock()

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

    def _mock_settings(self, files, active):
        def get(key, default=None):
            return {"session_files": files, "session_active_path": active}.get(key, default)

        self.mock_session_manager.repo.get_global_setting.side_effect = get

    def test_saved_session_paths_filters_missing(self):
        import os
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".dng") as tf:
            self._mock_settings([tf.name, "/does/not/exist.dng"], tf.name)
            self.assertEqual(self.controller.saved_session_paths(), [tf.name])
            self.assertFalse(os.path.exists("/does/not/exist.dng"))

    def test_restore_session_selects_active_and_discovers(self):
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".dng") as a, tempfile.NamedTemporaryFile(suffix=".dng") as b:
            self._mock_settings([a.name, b.name], b.name)
            self.controller.restore_session()
            self.assertEqual(self.controller._pending_scanned_file, b.name)
            self.controller.request_asset_discovery.assert_called_once_with([a.name, b.name], auto_open=True, restore_triplets={})

    def test_restore_session_brings_back_the_sessions_half_frame_choice(self):
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".dng") as a:
            for saved in (True, False):
                self._mock_settings_with_rolls([a.name], a.name, {}, session_half_frame=saved)
                self.controller.restore_session()
                self.assertIs(self.controller.state.half_frame_loose, saved)

    def test_restore_session_no_saved_files_is_noop(self):
        self._mock_settings([], None)
        self.controller.restore_session()
        self.controller.request_asset_discovery.assert_not_called()

    def _mock_settings_with_rolls(self, files, active, rolls_store, **saved):
        from negpy.services.assets import rolls

        def get(key, default=None):
            return {"session_files": files, "session_active_path": active, rolls.ROLLS_KEY: rolls_store, **saved}.get(key, default)

        self.mock_session_manager.repo.get_global_setting.side_effect = get

    def test_restore_session_reopens_the_saved_roll_with_a_file_from_elsewhere(self):
        """A folder roll holds only its folder, so the saved roll id, not membership, names it."""
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as elsewhere:
            a, b = os.path.join(folder, "a.dng"), os.path.join(elsewhere, "b.dng")
            open(a, "w").close()
            open(b, "w").close()
            store = {"roll1": {"kind": "folder", "folder_path": folder, "extra_paths": []}}
            for saved, expected in (("roll1", "roll1"), ("", None), ("deleted-roll", None)):
                with self.subTest(saved=saved):
                    self._mock_settings_with_rolls([a, b], a, store, session_active_roll=saved)
                    self.controller.restore_session()
                    self.assertEqual(self.controller.state.active_roll_id, expected)

    def test_restore_session_recognizes_the_roll_all_restored_paths_belong_to(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            a, b = os.path.join(folder, "a.dng"), os.path.join(folder, "b.dng")
            open(a, "w").close()
            open(b, "w").close()
            self._mock_settings_with_rolls([a, b], b, {"roll1": {"kind": "folder", "folder_path": folder, "extra_paths": []}})
            self.controller.restore_session()
            self.assertEqual(self.controller.state.active_roll_id, "roll1")

    def test_restore_session_leaves_active_roll_id_none_when_paths_disagree(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as folder_a, tempfile.TemporaryDirectory() as folder_b:
            a, b = os.path.join(folder_a, "a.dng"), os.path.join(folder_b, "b.dng")
            open(a, "w").close()
            open(b, "w").close()
            self._mock_settings_with_rolls([a, b], a, {"roll1": {"kind": "folder", "folder_path": folder_a, "extra_paths": []}})
            self.controller.restore_session()
            self.assertIsNone(self.controller.state.active_roll_id)


class TestRgbScanModeReload(unittest.TestCase):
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
        self.controller.request_asset_discovery = MagicMock()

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

    def test_toggle_with_no_files_only_saves_flag(self):
        self.controller.set_rgb_scan_mode(True)
        self.mock_session_manager.repo.save_global_setting.assert_any_call("rgbscan_mode", True)
        self.controller.request_asset_discovery.assert_not_called()

    def test_toggle_with_loaded_files_rediscovers_all_exposures(self):
        state = self.mock_session_manager.state
        state.uploaded_files = [
            {"name": "a (RGB)", "path": "/r1.dng", "hash": "h1", "green_path": "/g1.dng", "blue_path": "/b1.dng"},
            {"name": "c", "path": "/c.dng", "hash": "h2"},
        ]
        state.current_file_path = "/r1.dng"
        self.controller.set_rgb_scan_mode(False)
        self.controller.request_asset_discovery.assert_called_once_with(
            ["/r1.dng", "/g1.dng", "/b1.dng", "/c.dng"], replace_existing=True, reselect_path="/r1.dng", announce_rgb=False
        )

    def test_turning_the_mode_on_allows_the_empty_report(self):
        """Turning RGB Scan on is the user asking for triplets, so a folder that yields
        none is worth a dialog. Turning it off is not, and neither is anything else."""
        state = self.mock_session_manager.state
        state.uploaded_files = [{"name": "a", "path": "/a.dng", "hash": "h1"}]

        self.controller.set_rgb_scan_mode(True)
        self.assertTrue(self.controller.request_asset_discovery.call_args.kwargs["announce_rgb"])

        self.controller.request_asset_discovery.reset_mock()
        self.controller.set_rgb_scan_mode(False)
        self.assertFalse(self.controller.request_asset_discovery.call_args.kwargs["announce_rgb"])

    def test_discovery_finished_replace_rebuilds_and_reselects(self):
        state = self.mock_session_manager.state
        state.uploaded_files = [
            {"name": "r", "path": "/r.dng", "hash": "h1"},
            {"name": "g", "path": "/g.dng", "hash": "h2"},
            {"name": "b", "path": "/b.dng", "hash": "h3"},
        ]

        def add_files(_paths, validated_info=None):
            state.uploaded_files.extend(validated_info or [])

        self.mock_session_manager.add_files.side_effect = add_files
        self.controller.generate_missing_thumbnails = MagicMock()
        self.controller._replace_after_discovery = True
        self.controller._reselect_after_discovery = "/g.dng"  # was viewing the green exposure

        merged = [{"name": "r (RGB)", "path": "/r.dng", "hash": "h1", "green_path": "/g.dng", "blue_path": "/b.dng"}]
        self.controller._on_discovery_finished(merged)

        self.assertEqual(state.uploaded_files, merged)
        self.mock_session_manager.select_file.assert_called_once_with(0)

    def test_discovery_finished_indexes_files_whose_thumbnails_are_already_cached(self):
        """A whole-library search's own matches already have their thumbnails cached
        (that's how CLIP embedded them to begin with), so generate_missing_thumbnails
        claims no batch and _on_thumbnails_finished -- the only other caller of
        generate_missing_embeddings -- never arrives to refresh the model. Discovery
        must run it directly whenever no thumbnail batch was claimed, not only release
        the hot-folder flag."""
        state = self.mock_session_manager.state
        state.uploaded_files = []
        state.semantic_search_enabled = True

        def add_files(_paths, validated_info=None):
            state.uploaded_files.extend(validated_info or [])

        self.mock_session_manager.add_files.side_effect = add_files
        self.mock_session_manager.asset_model = MagicMock()
        self.mock_session_manager.repo.load_embeddings_for.return_value = {"h1": object()}
        # Nothing missing to thumbnail -- generate_missing_thumbnails claims no batch,
        # exactly as it would when every match's thumbnail is already cached.
        self.controller.generate_missing_thumbnails = MagicMock()
        self.controller._replace_after_discovery = True
        self.controller._reselect_after_discovery = None

        discovered = [{"name": "cat", "path": "/cat.tif", "hash": "h1"}]
        with patch("negpy.desktop.controller.semantic_model.clip_model_ready", return_value=True):
            self.controller._on_discovery_finished(discovered)

        self.mock_session_manager.asset_model.refresh.assert_called()

    def test_replace_fresh_open_selects_first_in_sorted_order(self):
        # Library double-click loads via replace_existing=True with no frame to reselect;
        # the fallback must land on the sorted-first frame, not discovery index 0.
        state = self.mock_session_manager.state
        state.uploaded_files = []

        def add_files(_paths, validated_info=None):
            state.uploaded_files.extend(validated_info or [])

        self.mock_session_manager.add_files.side_effect = add_files
        self.mock_session_manager.asset_model = MagicMock()
        self.mock_session_manager.asset_model.visible_actual_indices_ordered.return_value = [1, 2, 0]
        self.controller.generate_missing_thumbnails = MagicMock()
        self.controller._replace_after_discovery = True
        self.controller._reselect_after_discovery = None

        discovered = [
            {"name": "c", "path": "/c.dng", "hash": "h3"},
            {"name": "a", "path": "/a.dng", "hash": "h1"},
            {"name": "b", "path": "/b.dng", "hash": "h2"},
        ]
        self.controller._on_discovery_finished(discovered)

        self.mock_session_manager.select_file.assert_called_once_with(1)

    def test_auto_open_selects_first_in_sorted_order_not_discovery_order(self):
        state = self.mock_session_manager.state
        state.uploaded_files = []
        state.current_file_path = None

        def add_files(_paths, validated_info=None):
            state.uploaded_files.extend(validated_info or [])

        self.mock_session_manager.add_files.side_effect = add_files
        self.mock_session_manager.asset_model = MagicMock()
        self.controller.generate_missing_thumbnails = MagicMock()
        self.controller._auto_open_after_discovery = True

        # Discovery order c, a, b (indices 0,1,2); filmstrip sorts by name to a, b, c.
        discovered = [
            {"name": "c", "path": "/c.dng", "hash": "h3"},
            {"name": "a", "path": "/a.dng", "hash": "h1"},
            {"name": "b", "path": "/b.dng", "hash": "h2"},
        ]
        self.mock_session_manager.asset_model.visible_actual_indices_ordered.return_value = [1, 2, 0]

        self.controller._on_discovery_finished(discovered)

        # First in sorted order is "a" at actual index 1, not the first-discovered "c" at 0.
        self.mock_session_manager.select_file.assert_called_once_with(1)


class TestDiscoveryProgressPopup(unittest.TestCase):
    """Folder-load hashing drives the shared batch progress popup."""

    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.repo.get_global_setting.return_value = False
        self.mock_session_manager.asset_model = MagicMock()
        self.mock_session_manager.asset_model.visible_actual_indices_ordered.return_value = []

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            self.controller = AppController(self.mock_session_manager)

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

    def test_request_discovery_opens_popup(self):
        started = []
        self.controller.batch_started.connect(lambda title, ab: started.append((title, ab)))
        self.controller.request_asset_discovery(["/a.dng"])
        self.assertEqual(started, [("Hashing files", False)])

    def _captured_task(self, **discovery_kwargs):
        self.controller.asset_discovery_requested.disconnect(self.controller.discovery_worker.process)
        tasks = []
        self.controller.asset_discovery_requested.connect(tasks.append)
        self.controller.request_asset_discovery(["/a.dng"], **discovery_kwargs)
        return tasks[0]

    def test_discovery_groups_with_the_active_rolls_own_trichrome_mode(self):
        store = {"rgbscan_mode": False, "rgbscan_mode_by_roll": {"r1": True}}
        self.mock_session_manager.state.active_roll_id = "r1"
        self.mock_session_manager.repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
        self.mock_session_manager.repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)
        self.assertTrue(self._captured_task().rgb_scan)

    def test_a_new_rolls_discovery_records_the_last_mode_as_its_own(self):
        store = {"rgbscan_mode": True}
        self.mock_session_manager.state.active_roll_id = "r2"
        self.mock_session_manager.repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
        self.mock_session_manager.repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)
        self.assertTrue(self._captured_task().rgb_scan)
        self.assertEqual(store["rgbscan_mode_by_roll"], {"r2": True})

    def test_a_queued_discovery_keeps_the_mode_of_the_roll_it_was_made_for(self):
        store = {"rgbscan_mode": False, "rgbscan_mode_by_roll": {"r1": True, "r2": False}}
        self.mock_session_manager.repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
        self.mock_session_manager.repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)
        self.controller.asset_discovery_requested.disconnect(self.controller.discovery_worker.process)
        tasks = []
        self.controller.asset_discovery_requested.connect(tasks.append)
        self.controller._discovery_running = True
        self.mock_session_manager.state.active_roll_id = "r1"
        self.controller.request_asset_discovery(["/a.dng"])
        self.mock_session_manager.state.active_roll_id = "r2"
        self.controller._discovery_running = False
        self.controller._start_next_asset_discovery()
        self.assertEqual([t.rgb_scan for t in tasks], [True])
        self.assertEqual(store["rgbscan_mode_by_roll"], {"r1": True, "r2": False})

    def test_no_active_roll_never_splits_half_frames(self):
        """A batch with no single shared roll (a library-wide search's mixed results)
        has no roll-wide toggle to apply, and the "confirmed diptych" set is recorded
        by whatever roll's toggle happened to be on at discovery time -- not a per-file
        fact -- so it is not a safe signal here either. Nothing splits."""
        self.mock_session_manager.state.active_roll_id = None
        self.mock_session_manager.repo.get_global_setting.side_effect = lambda key, default=None: (
            ["ha", "hb"] if key == "half_frame_scans" else True if key == "half_frame_mode" else default
        )

        task = self._captured_task()

        self.assertFalse(task.half_frame)

    def test_an_active_roll_uses_its_own_toggle(self):
        self.mock_session_manager.state.active_roll_id = "r1"
        by_roll = {"r1": True}
        self.mock_session_manager.repo.get_global_setting.side_effect = lambda key, default=None: (
            by_roll if key == "half_frame_mode_by_roll" else ["ha"] if key == "half_frame_scans" else default
        )

        task = self._captured_task()

        self.assertTrue(task.half_frame)

    def test_progress_feeds_popup(self):
        progress = []
        self.controller.batch_progress.connect(lambda c, t, n: progress.append((c, t, n)))
        self.controller._on_discovery_progress(2, 5, "x")
        self.assertEqual(progress, [(2, 5, "x")])

    def test_finished_closes_popup_before_thumbnails(self):
        order = []
        self.controller.batch_finished.connect(lambda: order.append("finished"))
        self.controller.generate_missing_thumbnails = MagicMock(side_effect=lambda: order.append("thumbs"))
        self.controller._replace_after_discovery = True
        self.controller._reselect_after_discovery = "/r.dng"
        self.mock_session_manager.add_files.side_effect = lambda _p, validated_info=None: None
        self.mock_session_manager.state.uploaded_files = [{"name": "r", "path": "/r.dng", "hash": "h1"}]

        self.controller._on_discovery_finished([{"name": "r", "path": "/r.dng", "hash": "h1"}])

        self.assertEqual(order, ["finished", "thumbs"])

    def test_thumbnail_queue_does_not_delay_a_new_folder_discovery(self):
        state = self.mock_session_manager.state
        state.uploaded_files = [{"name": "old.dng", "path": "/old.dng", "hash": "old"}]
        self.mock_session_manager.stored_mode_and_orientation.return_value = ("", (0, False, False))
        self.controller.generate_missing_thumbnails()
        self.assertIsNone(self.controller._active_batch)

        self.controller.asset_discovery_requested.disconnect(self.controller.discovery_worker.process)
        tasks = []
        self.controller.asset_discovery_requested.connect(tasks.append)
        self.controller.request_asset_discovery(["/new-folder"], auto_open=True, replace_existing=True)

        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].paths, ["/new-folder"])

    def test_back_to_back_capture_completions_are_discovered_in_order(self):
        self.controller.asset_discovery_requested.disconnect(self.controller.discovery_worker.process)
        tasks = []
        self.controller.asset_discovery_requested.connect(tasks.append)
        self.controller.generate_missing_thumbnails = MagicMock()
        state = self.mock_session_manager.state
        self.mock_session_manager.add_files.side_effect = lambda _paths, validated_info=None: state.uploaded_files.extend(
            validated_info or []
        )
        req = MagicMock()
        req.white_mode = False
        req.rgb_mode = True
        req.as_roll = False
        req.channels = ("R", "G", "B")
        self.controller._last_capture_req = req
        self.mock_session_manager.pending_scan_setups = {}

        first_paths = ["/roll/frame1_R.dng", "/roll/frame1_G.dng", "/roll/frame1_B.dng"]
        second_paths = ["/roll/frame2_R.dng", "/roll/frame2_G.dng", "/roll/frame2_B.dng"]
        self.controller._on_capture_finished(first_paths)
        self.controller._on_capture_finished(second_paths)

        self.assertEqual([task.paths for task in tasks], [first_paths])

        self.controller._on_discovery_finished([{"name": "frame1", "path": first_paths[0], "hash": "h1"}])
        self.assertEqual([task.paths for task in tasks], [first_paths, second_paths])
        self.assertIn(os.path.normcase(os.path.abspath(first_paths[0])), self.controller._pending_capture_imports)
        self.assertIn(os.path.normcase(os.path.abspath(second_paths[0])), self.controller._pending_capture_imports)

        self.controller._on_discovery_finished([{"name": "frame2", "path": second_paths[0], "hash": "h2"}])
        self.assertEqual([f["path"] for f in state.uploaded_files], [first_paths[0], second_paths[0]])
        self.mock_session_manager.select_file.assert_called_with(1)
        self.assertIn(os.path.normcase(os.path.abspath(first_paths[0])), self.controller._pending_capture_imports)
        self.assertNotIn(os.path.normcase(os.path.abspath(second_paths[0])), self.controller._pending_capture_imports)


class TestHotFolderSequenceState(unittest.TestCase):
    """`hot_folder_sequence_active` belongs only to hot-folder discovery."""

    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.repo.get_global_setting.return_value = False
        self.mock_session_manager.asset_model = MagicMock()
        self.mock_session_manager.asset_model.visible_actual_indices_ordered.return_value = []
        self.mock_session_manager.add_files.side_effect = lambda _paths, validated_info=None: (
            self.mock_session_manager.state.uploaded_files.extend(validated_info or [])
        )

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            self.controller = AppController(self.mock_session_manager)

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

    def test_manual_discovery_never_claims_the_sequence(self):
        self.assertFalse(self.controller.hot_folder_sequence_active)
        self.controller.request_asset_discovery(["/manual.dng"])
        self.assertFalse(self.controller.hot_folder_sequence_active, "a manual request must not claim the hot-folder sequence")

    def test_hot_folder_sequence_ends_when_discovery_finishes(self):
        self.assertFalse(self.controller.hot_folder_sequence_active)

        self.controller.request_asset_discovery(["/hot.dng"], hot_folder=True)
        self.assertTrue(self.controller.hot_folder_sequence_active, "a hot-folder discovery must claim the sequence")

        self.controller.generate_missing_thumbnails = MagicMock()
        self.controller._on_discovery_finished([{"name": "hot", "path": "/hot.dng", "hash": "h1"}])
        self.assertFalse(self.controller.hot_folder_sequence_active)

    def test_hot_folder_sequence_clears_on_discovery_error(self):
        self.controller.request_asset_discovery(["/hot.dng"], hot_folder=True)
        self.assertTrue(self.controller.hot_folder_sequence_active)
        self.controller._on_discovery_batch_error("boom")
        self.assertFalse(self.controller.hot_folder_sequence_active)

    def test_hot_folder_sequence_clears_when_no_assets_found(self):
        self.controller.request_asset_discovery(["/hot.dng"], hot_folder=True)
        self.assertTrue(self.controller.hot_folder_sequence_active)
        self.controller._on_discovery_finished([])
        self.assertFalse(self.controller.hot_folder_sequence_active)

    def test_hot_folder_sequence_clears_when_thumbnails_already_cached(self):
        asset = {"name": "hot", "path": "/hot.dng", "hash": "h1"}
        self.mock_session_manager.state.thumbnails[asset_thumbnail_key(asset)] = object()

        self.controller.request_asset_discovery(["/hot.dng"], hot_folder=True)
        self.assertTrue(self.controller.hot_folder_sequence_active)
        self.controller._on_discovery_finished([asset])
        self.assertFalse(self.controller.hot_folder_sequence_active, "nothing to thumbnail is itself the end of the sequence")


class TestBatchAnalysisFiltering(unittest.TestCase):
    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.repo.load_file_settings.return_value = None
        self.mock_session_manager.config_for_asset.side_effect = lambda f: (
            self.mock_session_manager.repo.load_file_settings(f["hash"]) or WorkspaceConfig()
        )

        self.mock_session_manager.state.active_roll_id = "roll-1"
        self.mock_session_manager.state.uploaded_files = [
            {"name": "IMG_0001.cr2", "path": "/tmp/IMG_0001.cr2", "hash": "h1"},
            {"name": "IMG_0002.cr2", "path": "/tmp/IMG_0002.cr2", "hash": "h2"},
            {"name": "scan.tif", "path": "/tmp/scan.tif", "hash": "h3"},
        ]

        self.visible_indices = [0, 1, 2]
        self.mock_session_manager.asset_model = MagicMock()
        self.mock_session_manager.asset_model.visible_actual_indices_ordered.side_effect = lambda: list(self.visible_indices)

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            mock_pm_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(self.mock_session_manager)

        self.emitted = []
        self.controller.normalization_requested.connect(self.emitted.append)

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

    def test_analysis_without_a_roll_runs_nothing_and_says_why(self):
        self.mock_session_manager.state.active_roll_id = None
        messages = []
        self.controller.status_message_requested.connect(lambda text, *_: messages.append(text))
        for request in (
            self.controller.request_batch_normalization,
            self.controller.request_detect_scenes,
            self.controller.request_analyze_all_scenes,
            lambda: self.controller.request_scene_analysis("s1"),
        ):
            request()
        self.assertEqual(self.emitted, [])
        self.assertEqual(
            messages,
            ["Open or save a roll to use Roll Analysis."] + ["Open or save a roll to use scenes."] * 3,
        )

    def test_analysis_respects_filter(self):
        self.visible_indices = [0, 1]  # only IMG_*
        with patch("negpy.desktop.controller.QMessageBox") as mock_box:
            mock_box.StandardButton.Yes = 1
            mock_box.question.return_value = 1
            self.controller.request_batch_normalization()
        self.assertEqual(len(self.emitted), 1)
        self.assertEqual([f.file_info["name"] for f in self.emitted[0].frames], ["IMG_0001.cr2", "IMG_0002.cr2"])

    def test_analysis_zero_matches_does_not_dispatch(self):
        self.visible_indices = []
        with patch("negpy.desktop.controller.QMessageBox") as mock_box:
            mock_box.StandardButton.Yes = 1
            mock_box.question.return_value = 1
            self.controller.request_batch_normalization()
        self.assertEqual(self.emitted, [])


class TestContactSheetOutputDir(unittest.TestCase):
    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.asset_model = MagicMock()

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            mock_pm_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(self.mock_session_manager)

        self.visible_files = [
            {"name": "a.cr2", "path": "/rolls/frame/a.cr2", "hash": "h1"},
            {"name": "b.cr2", "path": "/rolls/frame/b.cr2", "hash": "h2"},
        ]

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

    def test_empty_path_uses_source_folder_when_same_as_source(self):
        export = ExportConfig(
            contact_sheet_output_path="",
            output_mode=ExportPresetOutputMode.SAME_AS_SOURCE,
        )
        self.controller.state.config = replace(self.controller.state.config, export=export)
        out = self.controller._contact_sheet_default_dir(self.visible_files)
        self.assertEqual(out, "/rolls/frame")

    def test_empty_path_uses_export_path_when_absolute(self):
        export = ExportConfig(
            contact_sheet_output_path="",
            output_mode=ExportPresetOutputMode.ABSOLUTE,
            export_path="/home/user/NegPy/export",
        )
        self.controller.state.config = replace(self.controller.state.config, export=export)
        out = self.controller._contact_sheet_default_dir(self.visible_files)
        self.assertEqual(out, "/home/user/NegPy/export")

    def _dict_repo(self) -> None:
        store: dict = {}
        self.controller.session.repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
        self.controller.session.repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)

    def test_subfolder_of_source_follows_the_first_frame_whatever_roll_is_open(self):
        """The sheet goes under its first frame's own folder in a virtual roll, a folder roll or none."""
        from negpy.services.assets.rolls import create_virtual_roll, recognize_folder

        self._dict_repo()
        repo = self.controller.session.repo
        export = ExportConfig(output_mode=ExportPresetOutputMode.SUBFOLDER_OF_SOURCE, output_subfolder="export")
        self.controller.state.config = replace(self.controller.state.config, export=export)
        for label, roll_id in (
            ("virtual", create_virtual_roll(repo, "Portra 400", ["/a.nef", "/b.nef"])),
            ("folder", recognize_folder(repo, "/rolls/frame")),
            ("none", None),
        ):
            with self.subTest(roll=label):
                self.controller.state.active_roll_id = roll_id
                self.assertEqual(self.controller._contact_sheet_default_dir(self.visible_files), os.path.join("/rolls/frame", "export"))


class TestRetouchPersistence(unittest.TestCase):
    """Regression: heal/scratch edits must persist=True like every other discrete
    canvas action (e.g. _handle_wb_pick) — otherwise select_file's "save before
    switching" guard (gated on the dirty flag persist=True sets) skips them, and
    switching files silently discards heals that were never written to disk."""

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
            mock_pm_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(self.mock_session_manager)
        self.controller.request_render = MagicMock()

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

    def _stroke(self):
        return ([[0.1, 0.1]], 5.0, 0.01, -0.01)

    def test_commit_heal_stroke_via_dust_pick_persists(self):
        self.controller.state.active_tool = ToolMode.DUST_PICK
        self.controller.state.last_metrics["uv_grid"] = MagicMock()
        with patch("negpy.desktop.controller.CoordinateMapping") as mock_map:
            mock_map.map_click_to_raw.return_value = (0.5, 0.5)
            self.controller.handle_canvas_clicked(0.5, 0.5)
        self.mock_session_manager.update_config.assert_called_once()
        self.assertTrue(self.mock_session_manager.update_config.call_args.kwargs.get("persist"))
        saved = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(len(saved.retouch.manual_heal_strokes), 1)

    def test_handle_heal_stroke_completed_persists(self):
        self.controller.state.last_metrics["uv_grid"] = MagicMock()
        with patch("negpy.desktop.controller.CoordinateMapping") as mock_map:
            mock_map.map_click_to_raw.return_value = (0.5, 0.5)
            self.controller.handle_heal_stroke_completed([(0.4, 0.4), (0.6, 0.6)])
        self.assertTrue(self.mock_session_manager.update_config.call_args.kwargs.get("persist"))
        from negpy.features.retouch.logic import is_search_stroke

        saved = self.mock_session_manager.update_config.call_args.args[0]
        self.assertFalse(is_search_stroke(saved.retouch.manual_heal_strokes[0]))

    def test_undo_last_retouch_persists(self):
        retouch = replace(self.controller.state.config.retouch, manual_heal_strokes=[self._stroke()])
        self.controller.state.config = replace(self.controller.state.config, retouch=retouch)

        self.controller.undo_last_retouch()

        self.assertTrue(self.mock_session_manager.update_config.call_args.kwargs.get("persist"))
        saved = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(saved.retouch.manual_heal_strokes, [])

    def test_delete_heal_persists(self):
        retouch = replace(self.controller.state.config.retouch, manual_heal_strokes=[self._stroke(), self._stroke()])
        self.controller.state.config = replace(self.controller.state.config, retouch=retouch)

        self.controller.delete_heal("stroke", 0)

        self.assertTrue(self.mock_session_manager.update_config.call_args.kwargs.get("persist"))
        saved = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(len(saved.retouch.manual_heal_strokes), 1)

    def test_clear_retouch_persists(self):
        retouch = replace(self.controller.state.config.retouch, manual_heal_strokes=[self._stroke()])
        self.controller.state.config = replace(self.controller.state.config, retouch=retouch)

        with patch("negpy.desktop.view.confirm.confirm_clear_heals", return_value=True):
            self.controller.clear_retouch()

        self.assertTrue(self.mock_session_manager.update_config.call_args.kwargs.get("persist"))
        saved = self.mock_session_manager.update_config.call_args.args[0]
        self.assertEqual(saved.retouch.manual_heal_strokes, [])

    def test_set_dust_overlay_sets_the_mode_and_repaints(self):
        seen = []
        self.controller.dust_overlay_changed.connect(lambda: seen.append(self.controller.state.dust_overlay_mode))
        self.controller.set_dust_overlay("marked")
        self.assertEqual(seen, ["marked"])


if __name__ == "__main__":
    unittest.main()


class TestDisplayTransformParams(unittest.TestCase):
    """The canvas and the filmstrip thumbnail must derive their display transform
    from the same place. When a soft proof is active the render worker has already
    baked source->output->monitor into the buffer, so the transform has to be a
    no-op; treating that buffer as working-space re-applies ProPhoto->sRGB and the
    thumbnail comes out visibly oversaturated next to the canvas."""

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
            mock_pm_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(self.mock_session_manager)
        self.controller.state.monitor_icc_bytes = b"fake-monitor-profile"

    def tearDown(self):
        import gc

        # Same teardown as TestAppController: the controller owns live QThreads and
        # letting it be collected while they run crashes the interpreter.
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

    def test_proof_active_still_reports_the_working_space(self):
        """The proof is not baked into the buffer — it rides the display LUT.

        Reporting sRGB here (as the baked-buffer era did) would skip the
        working→display conversion the render still needs.
        """
        self.controller.state.soft_proof_enabled = True
        cs, monitor, proof = self.controller.display_transform_params()
        self.assertEqual(cs, self.controller.state.workspace_color_space)
        self.assertEqual(monitor, b"fake-monitor-profile")
        self.assertIsNotNone(proof)

    def test_proof_inactive_converts_from_the_working_space(self):
        self.controller.proof_profiles = lambda process=None: None
        cs, monitor, proof = self.controller.display_transform_params()
        self.assertEqual(cs, self.controller.state.workspace_color_space)
        self.assertEqual(monitor, b"fake-monitor-profile")
        self.assertIsNone(proof)

    def test_splash_buffer_is_treated_as_srgb(self):
        self.controller.proof_profiles = lambda process=None: None
        cs, monitor, proof = self.controller.display_transform_params(splash=True)
        self.assertEqual(cs, ColorSpace.SRGB.value)
        self.assertEqual(monitor, b"fake-monitor-profile")
        self.assertIsNone(proof)

    def test_proof_profiles_follows_the_soft_proof_toggle(self):
        """The Input ICC proofs only with the toggle on, like the output profile."""
        self.controller.state.soft_proof_enabled = False
        self.controller.state.icc_input_path = "/custom.icc"
        self.assertIsNone(self.controller.proof_profiles())
        self.controller.state.soft_proof_enabled = True
        proof = self.controller.proof_profiles()
        self.assertIsNotNone(proof)
        self.assertEqual(proof[0], "/custom.icc")

    def test_thumbnail_task_carries_the_same_params_as_the_canvas(self):
        """The actual regression: the thumbnail used to hardcode the working space."""
        import numpy as np

        self.controller.state.soft_proof_enabled = True
        state = self.controller.state
        state.uploaded_files = [{"name": "frame.cr2", "path": "/tmp/frame.cr2", "hash": "hash-1"}]
        state.selected_file_idx = 0
        state.current_file_path = "/tmp/frame.cr2"
        state.current_file_hash = "hash-1"
        state.last_metrics = {"base_positive": np.zeros((4, 4, 3), dtype=np.float32), "source_hash": "hash-1"}

        emitted = []
        # Drop the real worker connection first: emitting would otherwise hand the
        # buffer to the thumbnail QThread, which then races this test's teardown.
        try:
            self.controller.thumbnail_update_requested.disconnect()
        except TypeError:
            pass
        self.controller.thumbnail_update_requested.connect(emitted.append)
        self.controller._update_thumbnail_from_state(persist=False)

        self.assertEqual(len(emitted), 1)
        task = emitted[0]
        self.assertEqual(
            (task.color_space, task.monitor_icc_bytes, task.proof),
            self.controller.display_transform_params(),
        )
        # The proof must reach the filmstrip too, or it shows an unproofed frame
        # next to a proofed canvas.
        self.assertIsNotNone(task.proof)

    def test_unproofed_working_space_buffer_keeps_the_conversion(self):
        """The negative peek wants the working->display conversion without the paper
        simulation. Reporting sRGB to get rid of the proof would lose both."""
        self.controller.state.soft_proof_enabled = True
        cs, monitor, proof = self.controller.display_transform_params(proofed=False)
        self.assertEqual(cs, self.controller.state.workspace_color_space)
        self.assertEqual(monitor, b"fake-monitor-profile")
        self.assertIsNone(proof)


class TestNegativePeekColor(unittest.TestCase):
    """The peek paints camera-native pixels, so it owns the camera matrix itself.

    Without it the buffer goes to the canvas as though it were already display RGB,
    which drains the film base: a C-41 mask reads far weaker than the file's own.
    """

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
            mock_pm_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(self.mock_session_manager)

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

    # A real decoder matrix (Nikon D3300), so the test fails on a plausible transform
    # rather than only on an artificial one.
    D3300 = [
        [0.6988000273704529, -0.13840000331401825, -0.0714000016450882],
        [-0.5630999803543091, 1.340999960899353, 0.24469999969005585],
        [-0.148499995470047, 0.22040000557899475, 0.7318000197410583],
    ]

    @staticmethod
    def _source():
        import numpy as np

        # An orange-mask film base: red passes, blue is held back. The top rows are the
        # bare light around the rebate, which is what the peek references itself to.
        img = np.full((8, 8, 3), 0.1, dtype=np.float32) * np.array([1.0, 0.45, 0.2], dtype=np.float32)
        img[:2, :, :] = 0.6
        return img

    def _paint(self, cam_xyz, camera_wb=None):
        state = self.controller.state
        state.preview_raw = self._source()
        state.original_res = (8, 8)
        state.preview_cam_xyz = cam_xyz
        state.preview_camera_wb = camera_wb
        self.controller._paint_negative_peek()
        return state.peek_frame

    def test_the_peek_applies_the_camera_matrix(self):
        import numpy as np

        from negpy.features.process.capture_color import apply_camera_matrix, camera_to_working_matrix, lightbox_level
        from negpy.kernel.image.logic import working_oetf_encode

        metrics = self._paint(self.D3300)
        painted = metrics["base_positive"]

        source = self.controller.state.preview_raw
        matrix = camera_to_working_matrix(self.D3300, None)
        expected = working_oetf_encode(apply_camera_matrix(source, matrix) * lightbox_level(source, matrix))
        np.testing.assert_allclose(painted, expected, atol=1e-5)
        # And it is not the un-matrixed buffer, which is what shipped the weak mask.
        self.assertFalse(np.allclose(painted, working_oetf_encode(source * lightbox_level(source, None)), atol=1e-3))

    def test_the_peek_is_as_sharp_as_the_print(self):
        """The bilinear warp of the detectors would make the peek look out of focus beside the print."""
        import numpy as np

        from negpy.features.geometry.logic import apply_fine_rotation, warp_window

        state = self.controller.state
        geometry = replace(state.config.geometry, fine_rotation=2.0)
        state.config = replace(state.config, geometry=geometry)
        source = np.random.default_rng(3).uniform(0.1, 0.6, (60, 80, 3)).astype(np.float32)
        state.preview_raw = state.preview_embedded = source
        sharp, soft = warp_window(source, geometry), apply_fine_rotation(source, 2.0)
        self.assertGreater(sharp.std(), 1.1 * soft.std())
        self.controller._paint_embedded_peek()
        np.testing.assert_array_equal(state.peek_frame["base_positive"], sharp)
        with (
            patch("negpy.desktop.controller.camera_to_working_matrix", return_value=None),
            patch("negpy.desktop.controller.lightbox_level", return_value=None),
            patch("negpy.desktop.controller.working_oetf_encode", side_effect=lambda img: img),
        ):
            self.controller._paint_negative_peek()
        np.testing.assert_array_equal(state.peek_frame["base_positive"], sharp)

    def test_the_peek_is_color_managed_but_never_proofed(self):
        metrics = self._paint(self.D3300)
        self.assertFalse(metrics["splash"], "a camera-matrixed buffer is in the working space")
        self.assertFalse(metrics["proof"], "the peek shows the scan, not a print")

    def test_a_source_with_no_matrix_takes_the_level_alone(self):
        """Scanner TIFF and JPEG carry no camera matrix; they are already profiled, so the
        display level is the only thing between the buffer and the canvas."""
        import numpy as np

        from negpy.features.process.capture_color import lightbox_level
        from negpy.kernel.image.logic import working_oetf_encode

        metrics = self._paint(None)
        source = self.controller.state.preview_raw
        np.testing.assert_allclose(metrics["base_positive"], working_oetf_encode(source * lightbox_level(source, None)), atol=1e-6)

    def test_linear_raw_folds_the_multipliers_back_in(self):
        """The decode's white balance must not change what the mask looks like, or
        Linear RAW silently restyles the negative instead of leaving it alone."""
        import numpy as np

        wb = [1.891, 1.0, 1.578]
        with_wb = np.array(self._paint(self.D3300, camera_wb=wb)["base_positive"])

        state = self.controller.state
        state.config = replace(state.config, process=replace(state.config.process, linear_raw=True))
        # The Linear RAW decode skips the multipliers, so its buffer is the unbalanced one.
        state.preview_raw = (self._source() / np.array(wb, dtype=np.float32)).astype(np.float32)
        state.original_res = (8, 8)
        state.preview_cam_xyz = self.D3300
        state.preview_camera_wb = wb
        self.controller._paint_negative_peek()
        without_wb = np.array(state.peek_frame["base_positive"])

        np.testing.assert_allclose(with_wb, without_wb, atol=1e-5)

    def test_the_peek_clears_a_stale_interactive_flag(self):
        """Flat Peek renders with readback_metrics=False, which tags its metrics
        interactive; switching straight to Negative Peek must not inherit that flag,
        or right_panel's analysis-chart refresh mistakes the settled peek frame for a
        mid-gesture one and never re-syncs the histogram."""
        self.controller.state.last_metrics["interactive"] = True
        self.controller.state.negative_peek = True
        self._paint(self.D3300)
        self.assertFalse(self.controller.state.canvas_value("interactive"))


class TestEmbeddedPeek(unittest.TestCase):
    """The reference view: the camera's own JPEG of the capture, not NegPy's decode."""

    def setUp(self):
        import numpy as np

        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            mock_pm_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(self.mock_session_manager)
        self.controller.state.preview_raw = np.empty((8, 8, 3), dtype=np.float32)
        self.controller.state.current_file_path = "/scans/frame.nef"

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

    @staticmethod
    def _preview():
        import numpy as np

        return np.linspace(0.0, 1.0, 6 * 8 * 3, dtype=np.float32).reshape(6, 8, 3)

    def test_it_paints_the_embedded_preview_as_the_srgb_it_is(self):
        """No working OETF and `splash` set: the camera already encoded this buffer, and the
        curve it put there is what the view exists to show."""
        import numpy as np

        preview = self._preview()
        with patch("negpy.desktop.controller.PreviewManager.try_splash_preview", return_value=(preview, (8, 6))):
            self.controller.toggle_embedded_peek(force=True)

        self.assertTrue(self.controller.state.embedded_peek)
        metrics = self.controller.state.peek_frame
        np.testing.assert_allclose(metrics["base_positive"], preview)
        self.assertTrue(metrics["splash"])
        self.assertFalse(metrics["proof"])

    def test_it_is_read_once_and_kept_for_the_frame(self):
        with patch("negpy.desktop.controller.PreviewManager.try_splash_preview", return_value=(self._preview(), (8, 6))) as read:
            self.controller.toggle_embedded_peek(force=True)
            self.controller.toggle_embedded_peek(force=False)
            self.controller.toggle_embedded_peek(force=True)
        read.assert_called_once()

    def test_an_edit_ends_the_embedded_peek(self):
        from dataclasses import replace

        with patch("negpy.desktop.controller.PreviewManager.try_splash_preview", return_value=(self._preview(), (8, 6))):
            self.controller.toggle_embedded_peek(force=True)
        exposure = replace(self.controller.state.config.exposure, density=self.controller.state.config.exposure.density + 0.1)
        self.controller.state.config = replace(self.controller.state.config, exposure=exposure)
        with patch.object(self.controller, "_dispatch_pending_render"):
            self.controller.request_render()
        self.assertFalse(self.controller.state.embedded_peek)

    def test_a_source_with_no_preview_says_so_and_stays_off(self):
        seen: list = []
        self.controller.embedded_peek_changed.connect(seen.append)
        with patch("negpy.desktop.controller.PreviewManager.try_splash_preview", return_value=None):
            self.controller.toggle_embedded_peek(force=True)
        self.assertFalse(self.controller.state.embedded_peek)
        self.assertEqual(seen, [False], "the menu item must not stay checked on a file with no preview")

    def _pick_profile(self, film_scanner, **kwargs):
        from negpy.services.assets.flatfield import FlatFieldProfile, FlatFieldProfiles

        repo = self.mock_session_manager.repo
        repo.save_global_setting.reset_mock()
        self.mock_session_manager.film_scanner_file.return_value = film_scanner
        self.controller.set_roll_default = MagicMock()
        with patch.object(FlatFieldProfiles, "get", return_value=FlatFieldProfile("ff-120", "120", 0.0, "")):
            self.controller.set_active_flatfield_profile("ff-120", **kwargs)
        self.controller.set_roll_default.assert_called_once_with("flatfield", profile_id="ff-120", apply=True)
        return repo.save_global_setting.call_args_list

    def test_a_camera_frame_sets_the_last_chosen_profile(self):
        self.assertEqual(self._pick_profile(False), [call("flatfield_active_profile", "ff-120")])

    def test_a_film_scanner_frame_leaves_the_last_chosen_profile(self):
        self.assertEqual(self._pick_profile(True), [])

    def test_a_capture_sets_the_last_chosen_profile_from_any_frame(self):
        self.assertEqual(self._pick_profile(True, remember=True), [call("flatfield_active_profile", "ff-120")])

    def test_the_peeks_are_mutually_exclusive(self):
        with patch("negpy.desktop.controller.PreviewManager.try_splash_preview", return_value=(self._preview(), (8, 6))):
            self.controller.state.negative_peek = True
            self.controller.toggle_embedded_peek(force=True)
            self.assertFalse(self.controller.state.negative_peek)

            self.controller.toggle_negative_peek(force=True)
            self.assertFalse(self.controller.state.embedded_peek)

    def test_leaving_it_re_renders_the_edit(self):
        self.controller.state.embedded_peek = True
        with patch.object(self.controller, "request_render") as rr:
            self.controller.toggle_embedded_peek(force=False)
        self.assertFalse(self.controller.state.embedded_peek)
        rr.assert_called_once()

    def test_it_needs_a_loaded_source(self):
        self.controller.state.preview_raw = None
        self.controller.toggle_embedded_peek(force=True)
        self.assertFalse(self.controller.state.embedded_peek)

    def _peek_then_edit(self):
        """Embedded peek on, then an edit whose print lands while the peek holds the canvas."""
        import numpy as np

        self.controller.state.current_file_hash = "h1"
        with patch("negpy.desktop.controller.PreviewManager.try_splash_preview", return_value=(self._preview(), (8, 6))):
            self.controller.toggle_embedded_peek(force=True)
        self.controller._thumb_config = self.controller.state.config
        self.controller.state.config = replace(self.controller.state.config)
        self.print_buffer = np.full((6, 8, 3), 0.25, dtype=np.float32)
        return {"base_positive": self.print_buffer, "content_rect": (0, 0, 8, 6), "source_hash": "h1"}

    def test_a_render_under_a_peek_refreshes_the_thumbnail_from_the_print(self):
        metrics = self._peek_then_edit()
        tasks: list = []
        self.controller.thumbnail_update_requested.connect(tasks.append)
        with patch.object(self.controller, "_asset_for_render", return_value={"hash": "h1"}):
            self.controller._on_render_finished(None, metrics)

        self.assertEqual(len(tasks), 1)
        self.assertIs(tasks[0].buffer, self.print_buffer)

    def test_late_metrics_leave_the_peek_on_the_canvas(self):
        """Reference View and the canvas size read the canvas value; under a peek it is the peek."""
        import numpy as np

        metrics = self._peek_then_edit()
        with patch.object(self.controller, "_update_thumbnail_from_state"):
            self.controller._on_render_finished(None, metrics)
        self.controller._on_metrics_updated(metrics)

        state = self.controller.state
        self.assertIs(state.last_metrics["base_positive"], self.print_buffer)
        np.testing.assert_allclose(state.canvas_value("base_positive"), self._preview())
        self.assertIsNone(state.canvas_value("content_rect"))
        self.assertTrue(state.canvas_value("splash"))

    def test_closing_the_peek_keeps_its_frame_until_the_print_lands(self):
        """The canvas shows the peek until the next render repaints it; size and zoom must agree."""
        import numpy as np

        metrics = self._peek_then_edit()
        self.controller.state.last_metrics["base_positive"] = self.print_buffer
        with patch.object(self.controller, "request_render"):
            self.controller.toggle_embedded_peek(force=False)
        np.testing.assert_allclose(self.controller.state.canvas_value("base_positive"), self._preview())

        with patch.object(self.controller, "_update_thumbnail_from_state"):
            self.controller._on_render_finished(None, metrics)
        self.assertIs(self.controller.state.canvas_value("base_positive"), self.print_buffer)

    def test_the_render_after_the_peek_drops_its_frame(self):
        metrics = self._peek_then_edit()
        self.controller.state.embedded_peek = False
        with patch.object(self.controller, "_update_thumbnail_from_state"):
            self.controller._on_render_finished(None, metrics)
        self.assertIsNone(self.controller.state.peek_frame)
        self.assertIs(self.controller.state.canvas_value("base_positive"), self.print_buffer)

    def test_the_flat_peek_render_leaves_the_thumbnail_alone(self):
        """Its pixels are the flat master; a plain render under the lit toggle is the print."""
        metrics = self._peek_then_edit()
        self.controller.state.embedded_peek = False
        self.controller.state.flat_peek = True
        with patch.object(self.controller, "_update_thumbnail_from_state") as refresh:
            self.controller._on_render_finished(None, {**metrics, "config_override": True})
            refresh.assert_not_called()
            self.controller._on_render_finished(None, metrics)
            refresh.assert_called_once_with(persist=False)


class TestFlatFieldPeek(unittest.TestCase):
    """Check Flat Field: the selected profile's own reference, self-corrected, as an evenness map."""

    setUp = TestEmbeddedPeek.setUp
    tearDown = TestEmbeddedPeek.tearDown

    @staticmethod
    def _falloff():
        import numpy as np

        yy, xx = np.mgrid[0:32, 0:48].astype(np.float32)
        r2 = (((yy - 15.5) / 15.5) ** 2 + ((xx - 23.5) / 23.5) ** 2) / 2
        return np.repeat((0.5 * (1.0 - 0.3 * r2))[..., None], 3, axis=2).astype(np.float32)

    def _select(self, stored):
        from dataclasses import replace

        from negpy.features.flatfield.models import FlatFieldConfig
        from negpy.services.assets.flatfield import FlatFieldProfile, FlatFieldProfiles

        state = self.controller.state
        state.config = replace(state.config, flatfield=FlatFieldConfig(apply=False, profile_id="rig"))
        for name, value in (("load_check", stored), ("get", FlatFieldProfile("rig", "Rig", 0.0, ""))):
            patcher = patch.object(FlatFieldProfiles, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _stored(self, with_reference=True):
        from negpy.features.flatfield import logic as ff
        from negpy.services.assets.flatfield import StoredCheck

        reference = self._falloff()
        gain = ff.compute_gain(reference)
        if not with_reference:
            return StoredCheck(gain, None, None)
        return StoredCheck(gain, reference, ff.check_reference(reference, gain))

    def _status(self):
        seen: list = []
        self.controller.status_message_requested.connect(lambda msg, _t, _k: seen.append(msg))
        return seen

    def test_a_profile_paints_its_reference_even_gray_on_any_frame(self):
        import numpy as np

        self._select(self._stored())
        seen = self._status()
        print_buffer = object()
        self.controller.state.last_metrics["base_positive"] = print_buffer
        self.controller.toggle_flatfield_peek(force=True)

        self.assertTrue(self.controller.state.flatfield_peek)
        self.assertIs(self.controller.state.last_metrics["base_positive"], print_buffer, "the print stays in last_metrics")
        view = self.controller.state.peek_frame["base_positive"]
        h, w = view.shape[:2]
        # 0.2 of the view is 4% of the source: the gain is too smooth to follow the outer pixels.
        self.assertLess(np.abs(view[h // 5 : -h // 5, w // 5 : -w // 5] - 0.5).max(), 0.2)
        self.assertFalse(self.controller.state.peek_frame["proof"])
        self.assertIn("Check Flat Field 'Rig'", seen[-1])

    def test_an_old_profile_shows_the_light_it_corrects(self):
        self._select(self._stored(with_reference=False))
        seen = self._status()
        self.controller.toggle_flatfield_peek(force=True)

        self.assertTrue(self.controller.state.flatfield_peek)
        view = self.controller.state.peek_frame["base_positive"]
        h, w = view.shape[:2]
        self.assertGreater(view[h // 2, w // 2].mean(), view[1, 1].mean())
        self.assertIn("saved before the check", seen[-1])

    def test_it_turns_with_the_frame_orientation_unless_the_profile_is_still_as_baked(self):
        for sensor_layout, portrait in ((True, True), (False, False)):
            with self.subTest(sensor_layout=sensor_layout):
                self.controller.state.flatfield_peek = False
                self._select(self._stored()._replace(sensor_layout=sensor_layout))
                self.controller.state.preview_orientation = 6
                self.controller.toggle_flatfield_peek(force=True)

                h, w = self.controller.state.peek_frame["base_positive"].shape[:2]
                self.assertEqual(h > w, portrait)

    def test_it_takes_the_frame_quarter_turns_and_flips(self):
        import numpy as np
        from dataclasses import replace

        from negpy.services.assets.flatfield import StoredCheck

        yy, xx = np.mgrid[0:32, 0:48].astype(np.float32)
        lopsided = np.repeat((1.0 + 0.3 * xx / 48 + 0.1 * yy / 32)[..., None], 3, axis=2).astype(np.float32)
        self._select(StoredCheck(lopsided, None, None))
        state = self.controller.state

        def view(**geometry):
            state.flatfield_peek = False
            settings = {"rotation": 0, "flip_horizontal": False, "flip_vertical": False, **geometry}
            state.config = replace(state.config, geometry=replace(state.config.geometry, **settings))
            self.controller.toggle_flatfield_peek(force=True)
            return state.peek_frame["base_positive"]

        upright = view()
        h, w = view(rotation=1).shape[:2]
        self.assertGreater(h, w)
        np.testing.assert_allclose(view(flip_horizontal=True), np.fliplr(upright), atol=1e-4)
        np.testing.assert_allclose(view(flip_vertical=True), np.flipud(upright), atol=1e-4)

    def test_with_no_profile_it_says_so_and_stays_off(self):
        seen: list = []
        self.controller.flatfield_peek_changed.connect(seen.append)
        self.controller.toggle_flatfield_peek(force=True)
        self.assertFalse(self.controller.state.flatfield_peek)
        self.assertEqual(seen, [False], "the eye must not stay checked with no profile")

    def test_a_profile_that_is_gone_closes_it(self):
        self._select(None)
        self.controller.toggle_flatfield_peek(force=True)
        self.assertFalse(self.controller.state.flatfield_peek)

    def test_a_missing_profile_says_so_like_no_profile(self):
        from dataclasses import replace

        from negpy.features.flatfield.models import FlatFieldConfig
        from negpy.services.assets.flatfield import FlatFieldProfiles

        state = self.controller.state
        state.config = replace(state.config, flatfield=FlatFieldConfig(apply=True, profile_id="deleted"))
        self.controller.set_status = MagicMock()
        with patch.object(FlatFieldProfiles, "get", return_value=None):
            self.controller.toggle_flatfield_peek(force=True)
        self.assertFalse(state.flatfield_peek)
        self.assertIn("Choose a Flat Field profile", self.controller.set_status.call_args.args[0])

    def test_deleting_the_frames_own_profile_gives_it_the_last_chosen_one(self):
        from dataclasses import replace

        from negpy.features.flatfield.models import FlatFieldConfig
        from negpy.services.assets.flatfield import FlatFieldProfile, FlatFieldProfiles

        state = self.controller.state
        state.config = replace(state.config, flatfield=FlatFieldConfig(apply=True, profile_id="ff-120"))
        self.mock_session_manager.repo.get_global_setting.side_effect = lambda key, default=None: (
            "ff-35" if key == "flatfield_active_profile" else default
        )
        self.controller.set_roll_default = MagicMock()
        with (
            patch.object(FlatFieldProfiles, "delete"),
            patch.object(FlatFieldProfiles, "get", return_value=FlatFieldProfile("ff-35", "35mm", 0.0, "")),
        ):
            self.controller.delete_flatfield_profile("ff-120")
        self.controller.set_roll_default.assert_called_once_with("flatfield", profile_id="ff-35")

    def test_the_peeks_are_mutually_exclusive(self):
        self._select(self._stored())
        self.controller.state.negative_peek = True
        self.controller.toggle_flatfield_peek(force=True)
        self.assertFalse(self.controller.state.negative_peek)

        self.controller.toggle_negative_peek(force=True)
        self.assertFalse(self.controller.state.flatfield_peek)

    def test_leaving_it_re_renders_the_edit(self):
        self.controller.state.flatfield_peek = True
        with patch.object(self.controller, "request_render") as rr:
            self.controller.toggle_flatfield_peek(force=False)
        self.assertFalse(self.controller.state.flatfield_peek)
        rr.assert_called_once()

    def test_it_needs_a_loaded_frame(self):
        self.controller.state.preview_raw = None
        self.controller.toggle_flatfield_peek(force=True)
        self.assertFalse(self.controller.state.flatfield_peek)


class TestFlatFieldBakeCheck(unittest.TestCase):
    """Saving a profile reports how evenly its reference corrects itself."""

    setUp = TestEmbeddedPeek.setUp
    tearDown = TestEmbeddedPeek.tearDown

    def _save(self, check):
        seen: list = []
        self.controller.status_message_requested.connect(lambda msg, _t, kind: seen.append((msg, kind)))
        with (
            patch("negpy.services.assets.flatfield.FlatFieldProfiles.create_checked", return_value=("pid", check)),
            patch.object(self.controller, "set_active_flatfield_profile"),
        ):
            self.controller.save_flatfield_profile("rig", "/flats/ref.arw")
        return seen[-1]

    def test_an_even_reference_saves_quietly(self):
        from negpy.features.flatfield.logic import Evenness

        msg, kind = self._save(Evenness(-0.01, 0.01, 0.005, False))
        self.assertEqual(kind, "info")
        self.assertIn("even to", msg)

    def test_a_clipped_reference_warns(self):
        from negpy.features.flatfield.logic import Evenness

        msg, kind = self._save(Evenness(-0.01, 0.01, 0.005, True))
        self.assertEqual(kind, "warning")
        self.assertIn("clipped", msg)

    def test_an_uneven_reference_warns(self):
        from negpy.features.flatfield.logic import Evenness

        msg, kind = self._save(Evenness(-0.02, 0.12, 0.005, False))
        self.assertEqual(kind, "warning")
        self.assertIn("12%", msg)


class TestCompareFlatPeekInteraction(unittest.TestCase):
    """Before/After and flat-peek are mutually exclusive overlays; a geometry op must
    keep whichever one is active instead of dropping the user back to the plain edit."""

    def setUp(self):
        import numpy as np

        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            mock_pm_class.return_value.load_linear_preview.return_value = (None, (0, 0), {})
            self.controller = AppController(self.mock_session_manager)
        # toggle_compare / rerender_active_view early-return without a preview buffer.
        self.controller.state.preview_raw = np.empty((8, 8, 3), dtype=np.float32)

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

    def test_enabling_compare_clears_an_active_flat_peek(self):
        """Regression: turning on Before/After while flat-peek was on left flat-peek's
        toggle lit though the compare baseline was what actually rendered."""
        self.controller.state.flat_peek = True
        seen: list = []
        self.controller.flat_peek_changed.connect(seen.append)
        with patch.object(self.controller, "request_render"):
            self.controller.toggle_compare()
        self.assertTrue(self.controller.state.compare_mode)
        self.assertFalse(self.controller.state.flat_peek)
        self.assertIn(False, seen)

    def test_rerender_active_view_keeps_the_compare_split_on_a_plain_render(self):
        self.controller.state.compare_mode = True
        with patch.object(self.controller, "request_render") as rr:
            self.controller.rerender_active_view()
        _, kwargs = rr.call_args
        # The split renders the edit as usual; the baseline half re-captures on its own
        # once the geometry key moves.
        self.assertIsNone(kwargs.get("config_override"))
        self.assertTrue(self.controller.state.compare_mode)

    def test_an_edit_shows_in_flat_peek(self):
        """The render after an edit paints that edit as the flat master; the peek stays on."""
        from negpy.features.exposure.models import RenderIntent

        self.controller.state.flat_peek = True
        seen: list = []
        self.controller.flat_peek_changed.connect(seen.append)
        dispatched: list = []
        self.controller.render_requested.connect(dispatched.append)
        self.controller.request_render()
        self.assertTrue(self.controller.state.flat_peek)
        self.assertEqual(seen, [])
        self.assertTrue(dispatched[-1].config_override)
        self.assertEqual(dispatched[-1].config.exposure.render_intent, RenderIntent.FLAT)

    def test_a_frame_switch_keeps_flat_peek(self):
        self.controller.preview_load_requested.disconnect(self.controller.preview_load_worker.process)
        self.controller.state.flat_peek = True
        seen: list = []
        self.controller.flat_peek_changed.connect(seen.append)
        self.controller.load_file("next.arw")
        self.assertTrue(self.controller.state.flat_peek)
        self.assertEqual(seen, [])

    def test_rerender_active_view_is_a_plain_render_when_no_overlay(self):
        with patch.object(self.controller, "request_render") as rr:
            self.controller.rerender_active_view()
        _, kwargs = rr.call_args
        self.assertIsNone(kwargs.get("config_override"))

    def test_negative_peek_paints_the_source_with_only_the_level_and_the_oetf(self):
        import numpy as np

        from negpy.features.process.capture_color import lightbox_level
        from negpy.kernel.image.logic import working_oetf_encode

        source = np.linspace(0.0, 1.0, 8 * 8 * 3, dtype=np.float32).reshape(8, 8, 3)
        self.controller.state.preview_raw = source
        painted: list = []
        self.controller.image_updated.connect(lambda: painted.append(True))

        self.controller.toggle_negative_peek(force=True)

        self.assertTrue(self.controller.state.negative_peek)
        self.assertTrue(painted)
        metrics = self.controller.state.peek_frame
        # No camera matrix on this source, so only the display level and the encode separate it from
        # the loader's buffer. TestNegativePeekColor covers the camera-native path.
        np.testing.assert_allclose(metrics["base_positive"], working_oetf_encode(source * lightbox_level(source, None)))
        # Working space, so the display conversion runs; the proof does not.
        self.assertFalse(metrics["splash"])
        self.assertFalse(metrics["proof"])

    def test_negative_peek_crops_like_the_render(self):
        """The crop margin scales with the buffer the render crops, not the full-res file."""
        import numpy as np

        from negpy.features.geometry.logic import get_manual_rect_coords
        from negpy.kernel.system.config import APP_CONFIG

        source = np.full((400, 600, 3), 0.5, dtype=np.float32)
        state = self.controller.state
        state.preview_raw = source
        state.original_res = (4000, 6000)
        rect = (0.1, 0.1, 0.9, 0.9)
        state.config = replace(state.config, geometry=replace(state.config.geometry, crop_rect=rect, autocrop_offset=10))

        self.controller.toggle_negative_peek(force=True)

        scale = max(source.shape[:2]) / float(APP_CONFIG.preview_render_size)
        y1, y2, x1, x2 = get_manual_rect_coords(source, rect, offset_px=10, scale_factor=scale)
        self.assertEqual(state.peek_frame["base_positive"].shape[:2], (y2 - y1, x2 - x1))

    def test_leaving_the_negative_peek_re_renders_the_edit(self):
        self.controller.state.negative_peek = True
        with patch.object(self.controller, "request_render") as rr:
            self.controller.toggle_negative_peek(force=False)
        self.assertFalse(self.controller.state.negative_peek)
        rr.assert_called_once()

    def test_negative_peek_needs_a_loaded_source(self):
        self.controller.state.preview_raw = None
        seen: list = []
        self.controller.negative_peek_changed.connect(seen.append)
        self.controller.toggle_negative_peek(force=True)
        self.assertFalse(self.controller.state.negative_peek)
        self.assertEqual(seen, [])

    def test_the_two_peeks_are_mutually_exclusive(self):
        self.controller.state.flat_peek = True
        self.controller.toggle_negative_peek(force=True)
        self.assertTrue(self.controller.state.negative_peek)
        self.assertFalse(self.controller.state.flat_peek)

        with patch.object(self.controller, "request_render"):
            self.controller.toggle_flat_peek(force=True)
        self.assertTrue(self.controller.state.flat_peek)
        self.assertFalse(self.controller.state.negative_peek)

    def test_enabling_compare_clears_an_active_negative_peek(self):
        self.controller.state.negative_peek = True
        seen: list = []
        self.controller.negative_peek_changed.connect(seen.append)
        with patch.object(self.controller, "request_render"):
            self.controller.toggle_compare()
        self.assertTrue(self.controller.state.compare_mode)
        self.assertFalse(self.controller.state.negative_peek)
        self.assertIn(False, seen)

    def test_the_negative_peek_takes_the_geometry(self):
        import numpy as np
        from dataclasses import replace

        # Landscape, so a quarter turn is visible in the shape alone.
        source = np.random.default_rng(0).random((6, 10, 3), dtype=np.float32)
        self.controller.state.preview_raw = source
        geo = replace(self.controller.state.config.geometry, rotation=1, crop_rect=(0.0, 0.0, 0.5, 1.0))
        self.controller.state.config = replace(self.controller.state.config, geometry=geo)

        self.controller.toggle_negative_peek(force=True)

        painted = self.controller.state.peek_frame["base_positive"]
        # Quarter turn swaps the axes, then the crop keeps the left half of the width.
        self.assertEqual(painted.shape, (10, 3, 3))
        # No border stage ran, so nothing may claim the frame is inset.
        self.assertIsNone(self.controller.state.peek_frame["content_rect"])

    def test_the_crop_tool_peeks_the_uncropped_frame(self):
        import numpy as np
        from dataclasses import replace

        from negpy.desktop.session import ToolMode

        source = np.zeros((6, 10, 3), dtype=np.float32)
        self.controller.state.preview_raw = source
        geo = replace(self.controller.state.config.geometry, crop_rect=(0.0, 0.0, 0.5, 1.0))
        self.controller.state.config = replace(self.controller.state.config, geometry=geo)
        self.controller.state.active_tool = ToolMode.CROP_MANUAL

        self.controller.toggle_negative_peek(force=True)

        # Framing a crop against a pre-cropped frame would be impossible.
        self.assertEqual(self.controller.state.peek_frame["base_positive"].shape, (6, 10, 3))

    def _track_config(self):
        self.mock_session_manager.update_config.side_effect = lambda config, **_kwargs: setattr(self.controller.state, "config", config)

    def test_a_view_only_render_keeps_the_negative_peek(self):
        self.controller.toggle_negative_peek(force=True)
        seen: list = []
        self.controller.negative_peek_changed.connect(seen.append)
        with patch.object(self.controller, "_dispatch_pending_render"):
            self.controller.set_soft_proof(not self.controller.state.soft_proof_enabled)
            self.controller.request_render()
        self.assertTrue(self.controller.state.negative_peek)
        self.assertEqual(seen, [])

    def test_an_edit_ends_the_negative_peek(self):
        from dataclasses import replace

        self.controller.toggle_negative_peek(force=True)
        seen: list = []
        self.controller.negative_peek_changed.connect(seen.append)
        exposure = replace(self.controller.state.config.exposure, density=self.controller.state.config.exposure.density + 0.1)
        self.controller.state.config = replace(self.controller.state.config, exposure=exposure)
        with patch.object(self.controller, "_dispatch_pending_render"):
            self.controller.request_render()
        self.assertFalse(self.controller.state.negative_peek)
        self.assertEqual(seen, [False])

    def test_the_crop_tool_keeps_the_negative_peek_until_a_drag_is_released(self):
        from negpy.desktop.session import ToolMode

        self._track_config()
        self.controller.toggle_negative_peek(force=True)
        with patch.object(self.controller, "_dispatch_pending_render"):
            self.controller.set_active_tool(ToolMode.CROP_MANUAL)
            self.assertTrue(self.controller.state.negative_peek)
            self.controller.handle_crop_rect_changed(0.2, 0.2, 0.8, 0.8, False)
            self.controller.request_render()
            self.assertTrue(self.controller.state.negative_peek)
            self.controller.handle_crop_rect_changed(0.2, 0.2, 0.8, 0.8, True)
            self.assertFalse(self.controller.state.negative_peek)

            # Peeked again after the drag: closing the tool resets the bounds the crop changed.
            self.controller.toggle_negative_peek(force=True)
            self.controller.set_active_tool(ToolMode.NONE)
        self.assertTrue(self.controller.state.negative_peek)

    def test_a_rotation_drag_keeps_the_negative_peek_until_release(self):
        from negpy.desktop.session import ToolMode

        self._track_config()
        self.controller.state.active_tool = ToolMode.CROP_MANUAL
        self.controller.toggle_negative_peek(force=True)
        with patch.object(self.controller, "_dispatch_pending_render"):
            self.controller.handle_crop_rotation_changed(1.5, False)
            self.controller.request_render()
            self.assertTrue(self.controller.state.negative_peek)
            self.controller.handle_crop_rotation_changed(1.5, True)
        self.assertFalse(self.controller.state.negative_peek)

    def test_a_geometry_edit_keeps_the_negative_peek(self):
        from dataclasses import replace

        self.controller.toggle_negative_peek(force=True)
        geometry = replace(self.controller.state.config.geometry, fine_rotation=2.0, flip_horizontal=True)
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        with patch.object(self.controller, "_dispatch_pending_render"):
            self.controller.request_render()
        self.assertTrue(self.controller.state.negative_peek)

    def test_reset_crop_keeps_the_negative_peek(self):
        from dataclasses import replace

        self._track_config()
        geometry = replace(self.controller.state.config.geometry, crop_rect=(0.1, 0.1, 0.9, 0.9))
        process = replace(self.controller.state.config.process, local_floors=(0.1, 0.2, 0.3), lock_bounds=False)
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry, process=process)
        self.controller.toggle_negative_peek(force=True)
        with patch.object(self.controller, "_dispatch_pending_render"):
            self.controller.reset_crop()
        self.assertTrue(self.controller.state.negative_peek)

    def test_a_frozen_auto_crop_keeps_the_negative_peek(self):
        from dataclasses import replace

        from negpy.features.geometry.logic import autocrop_detection_key

        self._track_config()
        geometry = replace(self.controller.state.config.geometry, crop_from_auto=True, crop_rect=None)
        self.controller.state.config = replace(self.controller.state.config, geometry=geometry)
        self.controller.toggle_negative_peek(force=True)
        metrics = {"autocrop_resolved": ArmedCrop((0.05, 0.04, 0.99, 0.98), autocrop_detection_key(geometry), None, False)}
        self.controller._freeze_resolved_auto_crop(metrics)
        with patch.object(self.controller, "_dispatch_pending_render"):
            self.controller.request_render()
        self.assertTrue(self.controller.state.negative_peek)

    def test_an_export_or_metadata_edit_keeps_the_negative_peek(self):
        from dataclasses import replace

        self.controller.toggle_negative_peek(force=True)
        config = self.controller.state.config
        config = replace(config, export=replace(config.export, overwrite=not config.export.overwrite))
        self.controller.state.config = replace(config, metadata=replace(config.metadata))
        with patch.object(self.controller, "_dispatch_pending_render"):
            self.controller.request_render()
        self.assertTrue(self.controller.state.negative_peek)

    def test_an_edit_leaves_the_flat_field_check_up(self):
        from dataclasses import replace

        self.controller.state.flatfield_peek = True
        exposure = replace(self.controller.state.config.exposure, density=self.controller.state.config.exposure.density + 0.1)
        self.controller.state.config = replace(self.controller.state.config, exposure=exposure)
        with patch.object(self.controller, "_dispatch_pending_render"):
            self.controller.request_render()
        self.assertTrue(self.controller.state.flatfield_peek)

    def test_rewriting_a_section_with_equal_values_keeps_the_negative_peek(self):
        from dataclasses import replace

        self.controller.toggle_negative_peek(force=True)
        self.controller.state.config = replace(self.controller.state.config, exposure=replace(self.controller.state.config.exposure))
        with patch.object(self.controller, "_dispatch_pending_render"):
            self.controller.request_render()
        self.assertTrue(self.controller.state.negative_peek)

    def test_rerender_active_view_ends_the_negative_peek(self):
        import numpy as np

        self.controller.state.preview_raw = np.zeros((8, 8, 3), dtype=np.float32)
        self.controller.toggle_negative_peek(force=True)
        with patch.object(self.controller, "request_render") as rr:
            self.controller.rerender_active_view()
        rr.assert_called_once_with()
        self.assertFalse(self.controller.state.negative_peek)


class TestClearThumbnailCache(unittest.TestCase):
    """'Clear Thumbnails' has to drop the disk cache and the in-memory icons, then refill."""

    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.asset_model = MagicMock()

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            self.controller = AppController(self.mock_session_manager)
        self.controller.asset_store = MagicMock()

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

    def test_clear_wipes_disk_and_memory(self):
        state = self.mock_session_manager.state
        state.thumbnails["a"] = object()
        state.rendered_thumbnails.add("a")
        self.controller.generate_missing_thumbnails = MagicMock()

        self.controller.clear_thumbnail_cache()

        self.controller.asset_store.clear_thumbnails.assert_called_once_with()
        self.assertEqual(state.thumbnails, {})
        self.assertEqual(state.rendered_thumbnails, set())
        self.mock_session_manager.asset_model.refresh.assert_called_once_with()
        self.controller.generate_missing_thumbnails.assert_called_once_with()

    def test_regeneration_runs_against_an_emptied_cache(self):
        # generate_missing_thumbnails only enqueues names absent from state.thumbnails,
        # so clearing has to happen first or nothing comes back.
        state = self.mock_session_manager.state
        state.uploaded_files = [{"name": "a", "path": "/a.dng", "hash": "h1"}]
        state.thumbnails["a"] = object()
        seen = []
        self.controller.generate_missing_thumbnails = MagicMock(side_effect=lambda: seen.append(dict(state.thumbnails)))

        self.controller.clear_thumbnail_cache()

        self.assertEqual(seen, [{}])


class TestSemanticIndexing(unittest.TestCase):
    """generate_missing_embeddings: the CLIP indexing pass that follows a thumbnail
    batch, and the handlers that apply its results."""

    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.asset_model = MagicMock()

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            self.controller = AppController(self.mock_session_manager)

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

    def test_embed_search_query_returns_none_without_a_downloaded_model(self):
        with patch("negpy.desktop.controller.semantic_model.clip_model_ready", return_value=False):
            self.assertIsNone(self.controller.embed_search_query("cats"))

    def test_embed_search_query_returns_none_for_empty_text(self):
        self.assertIsNone(self.controller.embed_search_query(""))

    def test_embed_search_query_reuses_one_model_instance(self):
        vector = object()
        with (
            patch("negpy.desktop.controller.semantic_model.clip_model_ready", return_value=True),
            patch("negpy.desktop.controller.semantic_model.ClipModel") as model_cls,
        ):
            model_cls.return_value.embed_text.return_value = vector
            first = self.controller.embed_search_query("cats")
            second = self.controller.embed_search_query("dogs")

        self.assertIs(first, vector)
        self.assertIs(second, vector)
        model_cls.assert_called_once_with()

    def test_noop_when_the_feature_is_off(self):
        state = self.mock_session_manager.state
        state.uploaded_files = [{"name": "a", "path": "/a.dng", "hash": "h1"}]
        state.semantic_search_enabled = False

        self.controller.generate_missing_embeddings()

        self.mock_session_manager.repo.load_embeddings_for.assert_not_called()

    def test_noop_when_the_model_is_not_downloaded(self):
        state = self.mock_session_manager.state
        state.uploaded_files = [{"name": "a", "path": "/a.dng", "hash": "h1"}]
        state.semantic_search_enabled = True

        with patch("negpy.desktop.controller.semantic_model.clip_model_ready", return_value=False):
            self.controller.generate_missing_embeddings()

        self.mock_session_manager.repo.load_embeddings_for.assert_not_called()

    def test_only_files_missing_from_the_db_are_requested(self):
        state = self.mock_session_manager.state
        state.semantic_search_enabled = True
        state.uploaded_files = [
            {"name": "a", "path": "/a.dng", "hash": "h1"},
            {"name": "b", "path": "/b.dng", "hash": "h2"},
        ]
        self.mock_session_manager.repo.load_embeddings_for.return_value = {"h1": object()}
        self.controller.embedding_requested = MagicMock()

        with patch("negpy.desktop.controller.semantic_model.clip_model_ready", return_value=True):
            self.controller.generate_missing_embeddings()

        self.assertIn("h1", state.embeddings)
        (requested,), _ = self.controller.embedding_requested.emit.call_args
        self.assertEqual([f["hash"] for f in requested], ["h2"])

    def test_nothing_missing_is_a_noop_after_the_db_check(self):
        state = self.mock_session_manager.state
        state.semantic_search_enabled = True
        state.uploaded_files = [{"name": "a", "path": "/a.dng", "hash": "h1"}]
        self.mock_session_manager.repo.load_embeddings_for.return_value = {"h1": object()}
        self.controller.embedding_requested = MagicMock()

        with patch("negpy.desktop.controller.semantic_model.clip_model_ready", return_value=True):
            self.controller.generate_missing_embeddings()

        self.controller.embedding_requested.emit.assert_not_called()

    def test_refreshes_the_model_even_when_nothing_was_missing(self):
        """A whole-library search hands off files that are, by construction, already
        indexed -- so an in-session semantic filter left active from before the hand-off
        would otherwise never see these newly cached embeddings and would exclude every
        one of them (absent-from-embeddings means excluded, not zero-scored)."""
        state = self.mock_session_manager.state
        state.semantic_search_enabled = True
        state.uploaded_files = [{"name": "a", "path": "/a.dng", "hash": "h1"}]
        self.mock_session_manager.repo.load_embeddings_for.return_value = {"h1": object()}

        with patch("negpy.desktop.controller.semantic_model.clip_model_ready", return_value=True):
            self.controller.generate_missing_embeddings()

        self.mock_session_manager.asset_model.refresh.assert_called_once_with()

    def test_the_thumbnail_queue_going_idle_triggers_indexing(self):
        """Indexing follows the thumbnails so each file's preview is already on disk;
        the queue's own idle transition is what says they are all in."""
        state = self.mock_session_manager.state
        state.semantic_search_enabled = True
        state.uploaded_files = [{"name": "a", "path": "/a.dng", "hash": "h1"}]
        self.controller.generate_missing_embeddings = MagicMock()
        self.controller._thumbnail_queue_active = True

        self.controller._on_thumbnail_activity("")

        self.controller.generate_missing_embeddings.assert_called_once_with()

    def test_an_already_idle_thumbnail_queue_does_not_trigger_indexing(self):
        self.controller.generate_missing_embeddings = MagicMock()
        self.controller._thumbnail_queue_active = False

        self.controller._on_thumbnail_activity("")

        self.controller.generate_missing_embeddings.assert_not_called()

    def test_apply_embeddings_updates_state_and_refreshes_the_model(self):
        vector = object()
        self.controller.state.uploaded_files = [{"name": "a", "path": "/a.dng", "hash": "h1"}]

        self.controller._apply_embeddings({"h1": vector})

        self.assertEqual(self.controller.state.embeddings["h1"], vector)
        self.mock_session_manager.asset_model.refresh.assert_called_once_with()

    def test_apply_embeddings_ignores_a_file_not_in_the_live_session(self):
        """A library-wide indexing pass's results belong in the DB, already saved per
        file as they land -- not in the current session's in-memory cache."""
        self.controller._apply_embeddings({"not_loaded": object()})

        self.assertNotIn("not_loaded", self.controller.state.embeddings)

    def test_finished_releases_the_batch_lane(self):
        self.controller._begin_batch("embeddings", "Indexing for search by meaning", abortable=False)

        self.controller._on_embeddings_finished({"h1": object()})

        self.assertIsNone(self.controller._active_batch)

    def test_batch_error_releases_the_lane_without_raising(self):
        self.controller._begin_batch("embeddings", "Indexing for search by meaning", abortable=False)

        self.controller._on_embedding_batch_error("boom")

        self.assertIsNone(self.controller._active_batch)


class TestRotateThumbnails(unittest.TestCase):
    """A batch rotate turns other selected frames' saved geometry without opening
    them, so their filmstrip thumbnail has to turn too, in place, disk cache
    included — generate_missing_thumbnails would re-derive from the source instead
    and never see the rotation."""

    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.asset_model = MagicMock()

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            self.controller = AppController(self.mock_session_manager)
        self.controller.asset_store = MagicMock()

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

    @staticmethod
    def _corner_icon(w=4, h=2, corner=(255, 0, 0)):
        """A QIcon whose (w-1, 0) pixel is `corner`, everything else black."""
        from PyQt6.QtGui import QColor, QImage

        img = QImage(w, h, QImage.Format.Format_RGB32)
        img.fill(0)
        img.setPixelColor(w - 1, 0, QColor(*corner))
        return QIcon(QPixmap.fromImage(img))

    @staticmethod
    def _icon_pixel(icon, x, y):
        img = icon.pixmap(icon.availableSizes()[0]).toImage()
        c = img.pixelColor(x, y)
        return (c.red(), c.green(), c.blue())

    def test_rotates_memory_icon_and_disk_cache_independently(self):
        # Different markers in each store: memory (canvas-rendered) can be ahead of
        # disk (persisted lazily), so deriving one from the other would be wrong.
        self.mock_session_manager.state.thumbnails["hash1-v3"] = self._corner_icon(corner=(255, 0, 0))
        disk_cached = Image.new("RGB", (4, 2), (0, 0, 0))
        disk_cached.putpixel((3, 0), (0, 255, 0))
        self.controller.asset_store.get_thumbnail.return_value = disk_cached

        self.controller.rotate_thumbnails(["hash1-v3"], 1)

        # A quarter-turn CCW swaps the axes: the top-right marker lands top-left,
        # the same corner np.rot90(k=1) puts it at.
        self.assertEqual(self._icon_pixel(self.mock_session_manager.state.thumbnails["hash1-v3"], 0, 0), (255, 0, 0))
        saved_key, saved_img = self.controller.asset_store.save_thumbnail.call_args.args
        self.assertEqual(saved_key, "hash1-v3")
        self.assertEqual(saved_img.size, (2, 4))
        self.assertEqual(saved_img.getpixel((0, 0)), (0, 255, 0))
        self.mock_session_manager.asset_model.refresh.assert_called_once_with()

    def test_rotates_disk_only_when_no_memory_icon_yet(self):
        disk_cached = Image.new("RGB", (4, 2), (0, 0, 0))
        disk_cached.putpixel((3, 0), (0, 255, 0))
        self.controller.asset_store.get_thumbnail.return_value = disk_cached

        self.controller.rotate_thumbnails(["hash1-v3"], 1)

        self.controller.asset_store.save_thumbnail.assert_called_once()
        # No memory icon existed, so none is fabricated from the disk copy.
        self.assertNotIn("hash1-v3", self.mock_session_manager.state.thumbnails)
        self.mock_session_manager.asset_model.refresh.assert_not_called()

    def test_rotates_memory_only_when_no_disk_cache_yet(self):
        self.mock_session_manager.state.thumbnails["hash1-v3"] = self._corner_icon(corner=(255, 0, 0))
        self.controller.asset_store.get_thumbnail.return_value = None

        self.controller.rotate_thumbnails(["hash1-v3"], 1)

        self.assertEqual(self._icon_pixel(self.mock_session_manager.state.thumbnails["hash1-v3"], 0, 0), (255, 0, 0))
        self.controller.asset_store.save_thumbnail.assert_not_called()
        self.mock_session_manager.asset_model.refresh.assert_called_once_with()

    def test_skips_a_key_with_no_cached_thumbnail_anywhere_yet(self):
        self.controller.asset_store.get_thumbnail.return_value = None

        self.controller.rotate_thumbnails(["hash1-v3"], 1)

        self.controller.asset_store.save_thumbnail.assert_not_called()
        self.mock_session_manager.asset_model.refresh.assert_not_called()

    def test_zero_quarter_turns_is_a_noop(self):
        self.controller.rotate_thumbnails(["hash1-v3"], 0)

        self.controller.asset_store.get_thumbnail.assert_not_called()

    def test_rotate_clears_the_stale_flag_the_bulk_write_set(self):
        """rotate_selected_frames flags a batch-rotated frame stale (a DB write with no
        render); the turn above brings the cached bitmap into agreement with it, so the
        flag must not survive to show a spurious dot on an already-correct thumbnail."""
        self.mock_session_manager.state.stale_thumbnails.add("hash1-v3")

        self.controller.rotate_thumbnails(["hash1-v3"], 1)

        self.assertNotIn("hash1-v3", self.mock_session_manager.state.stale_thumbnails)

    def test_flip_mirrors_memory_icon_and_disk_cache_independently(self):
        self.mock_session_manager.state.thumbnails["hash1-v3"] = self._corner_icon(corner=(255, 0, 0))
        disk_cached = Image.new("RGB", (4, 2), (0, 0, 0))
        disk_cached.putpixel((3, 0), (0, 255, 0))
        self.controller.asset_store.get_thumbnail.return_value = disk_cached

        self.controller.flip_thumbnails(["hash1-v3"], True)

        # A horizontal flip moves the top-right marker to top-left.
        self.assertEqual(self._icon_pixel(self.mock_session_manager.state.thumbnails["hash1-v3"], 0, 0), (255, 0, 0))
        saved_key, saved_img = self.controller.asset_store.save_thumbnail.call_args.args
        self.assertEqual(saved_key, "hash1-v3")
        self.assertEqual(saved_img.getpixel((0, 0)), (0, 255, 0))
        self.mock_session_manager.asset_model.refresh.assert_called_once_with()

    def test_flip_skips_a_key_with_no_cached_thumbnail_anywhere_yet(self):
        self.controller.asset_store.get_thumbnail.return_value = None

        self.controller.flip_thumbnails(["hash1-v3"], True)

        self.controller.asset_store.save_thumbnail.assert_not_called()
        self.mock_session_manager.asset_model.refresh.assert_not_called()

    def test_flip_with_no_keys_is_a_noop(self):
        self.controller.flip_thumbnails([], True)

        self.controller.asset_store.get_thumbnail.assert_not_called()

    def test_flip_clears_the_stale_flag_the_bulk_write_set(self):
        self.mock_session_manager.state.stale_thumbnails.add("hash1-v3")

        self.controller.flip_thumbnails(["hash1-v3"], True)

        self.assertNotIn("hash1-v3", self.mock_session_manager.state.stale_thumbnails)

    def _unopened_frame(self, **geometry) -> str:
        """The key of the one frame of the roll, with an edit that turns it by *geometry*."""
        asset = {"name": "f1.dng", "path": "/roll/f1.dng", "hash": "h1"}
        self.mock_session_manager.state.uploaded_files = [asset]
        self.mock_session_manager.config_for_asset.return_value = replace(WorkspaceConfig(), geometry=GeometryConfig(**geometry))
        self.controller.asset_store.get_thumbnail.return_value = None  # still mid-decode
        return asset_thumbnail_key(asset)

    @staticmethod
    def _decoded(mark=placed((0, False, False))):
        """What the thumbnail worker sends: the picture as the file stands, green in its top right corner."""
        img = Image.new("RGB", (4, 2), (0, 0, 0))
        img.putpixel((3, 0), (0, 255, 0))
        if mark is not None:
            write_mark(img, mark)
        return img

    def test_a_thumbnail_decoded_during_a_turn_comes_out_turned(self):
        """A frame with no cached thumbnail yet is still being decoded by generate_missing_thumbnails.
        That decode knows nothing of the turn, so the strip turns it, on disk too."""
        key = self._unopened_frame(rotation=1)

        self.controller.rotate_thumbnails([key], 1)
        self.assertNotIn(key, self.mock_session_manager.state.thumbnails)
        self.controller._apply_thumbnails({key: self._decoded()})

        self.assertEqual(self._icon_pixel(self.mock_session_manager.state.thumbnails[key], 0, 0), (0, 255, 0))
        self._assert_saved(key, (1, False, False))

    def _assert_saved(self, key: str, orientation) -> None:
        """The last copy on disk stands in *orientation* and says so."""
        self.controller.asset_store.save_thumbnail.assert_called_once()
        call = self.controller.asset_store.save_thumbnail.call_args
        self.assertEqual((call.args[0], call.kwargs["fingerprint"]), (key, placed(orientation)))
        upright = np.asarray(self._decoded())
        np.testing.assert_array_equal(np.asarray(call.args[1]), apply_geometry_orientation(upright, *orientation))

    def test_a_thumbnail_sent_again_is_turned_once(self):
        key = self._unopened_frame(rotation=1)
        self.controller.rotate_thumbnails([key], 1)

        for _ in range(2):  # the second one after clear_thumbnail_cache, say
            self.controller._apply_thumbnails({key: self._decoded()})
            self.assertEqual(self._icon_pixel(self.mock_session_manager.state.thumbnails[key], 0, 0), (0, 255, 0))

    def test_a_turn_outlives_a_roll_closed_before_the_thumbnail_was_made(self):
        key = self._unopened_frame(rotation=1)
        files = self.mock_session_manager.state.uploaded_files
        self.controller.rotate_thumbnails([key], 1)

        self.mock_session_manager.state.uploaded_files = []
        self.controller._apply_thumbnails({key: self._decoded()})
        self.assertNotIn(key, self.mock_session_manager.state.thumbnails)

        self.mock_session_manager.state.uploaded_files = files
        self.controller._apply_thumbnails({key: self._decoded()})
        self.assertEqual(self._icon_pixel(self.mock_session_manager.state.thumbnails[key], 0, 0), (0, 255, 0))

    def test_a_thumbnail_turns_and_mirrors_as_the_print_does(self):
        """Whichever way it was stored."""
        ways = list(itertools.product(range(4), (False, True), (False, True)))
        for stands, (rotation, flip_h, flip_v) in itertools.product(ways, ways):
            with self.subTest(stands=stands, rotation=rotation, flip_h=flip_h, flip_v=flip_v):
                key = self._unopened_frame(rotation=rotation, flip_horizontal=flip_h, flip_vertical=flip_v)
                stored = turn_placeholder(self._decoded(), stands)
                self.assertEqual(placed_orientation(read_mark(stored)), stands)
                self.controller._apply_thumbnails({key: stored})

                shown = np.rot90(np.asarray(self._decoded()), rotation)
                shown = np.fliplr(shown) if flip_h else shown
                shown = np.flipud(shown) if flip_v else shown
                y, x = np.argwhere(shown[..., 1] == 255)[0]
                icon = self.mock_session_manager.state.thumbnails[key]
                self.assertEqual(icon.availableSizes()[0].height(), shown.shape[0])
                self.assertEqual(self._icon_pixel(icon, int(x), int(y)), (0, 255, 0))

    def test_a_placeholder_on_disk_turns_with_its_frame(self):
        """The strip shows the same picture, unless the frame's print is there already: that one turns by itself."""
        for rendered, corner in ((False, (0, 255, 0)), (True, (255, 0, 0))):
            with self.subTest(rendered=rendered):
                key = self._unopened_frame(rotation=1)
                self.controller.asset_store.reset_mock()
                self.controller.asset_store.get_thumbnail.return_value = self._decoded()
                self.mock_session_manager.state.thumbnails[key] = self._corner_icon(corner=(255, 0, 0))
                self.mock_session_manager.state.rendered_thumbnails = {key} if rendered else set()

                self.controller.rotate_thumbnails([key], 1)

                self.assertEqual(self._icon_pixel(self.mock_session_manager.state.thumbnails[key], 0, 0), corner)
                self._assert_saved(key, (1, False, False))

    def test_a_rendered_thumbnail_is_shown_as_it_is_stored(self):
        """A rendered one, and one from before the mark, already stand as their frame does."""
        for mark in ("a-render", QUICK, None):
            with self.subTest(mark=mark):
                key = self._unopened_frame(rotation=1)
                self.controller._apply_thumbnails({key: self._decoded(mark)})
                self.assertEqual(self._icon_pixel(self.mock_session_manager.state.thumbnails[key], 3, 0), (0, 255, 0))

    def test_a_thumbnail_read_from_disk_before_its_turn_is_read_again(self):
        key = self._unopened_frame(rotation=1)
        before = self._decoded("a-render")
        self.controller.asset_store.get_thumbnail.return_value = before

        self.controller.rotate_thumbnails([key], 1)
        self.controller.asset_store.get_thumbnail.return_value = self.controller.asset_store.save_thumbnail.call_args.args[1]
        self.controller._apply_thumbnails({key: before})

        self.assertEqual(self._icon_pixel(self.mock_session_manager.state.thumbnails[key], 0, 0), (0, 255, 0))


class TestLibraryIndexing(unittest.TestCase):
    """index_library / _on_library_index_scanned / request_library_semantic_search --
    the whole-library counterpart to the in-session embedding pass and search."""

    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.state.semantic_search_enabled = True
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.asset_model = MagicMock()
        self.mock_session_manager.asset_model.semantic_query_active = False

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            self.controller = AppController(self.mock_session_manager)

        self.scan_requests = []
        self.controller.library_index_scan_requested.connect(self.scan_requests.append)
        self.controller.embedding_requested = MagicMock()
        self._ready_patch = patch("negpy.desktop.controller.semantic_model.clip_model_ready", return_value=True)
        self._ready_patch.start()

    def tearDown(self):
        import gc

        self._ready_patch.stop()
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

    def _set_roots(self, roots):
        self.mock_session_manager.repo.get_global_setting.side_effect = lambda key, default=None: (
            roots if key == "library_roots" else default
        )

    def test_noop_when_the_feature_is_off(self):
        self.mock_session_manager.state.semantic_search_enabled = False
        self._set_roots(["/photos"])

        self.controller.index_library()

        self.assertEqual(self.scan_requests, [])
        self.assertIsNone(self.controller._active_batch)

    def test_noop_without_library_roots(self):
        self._set_roots([])

        self.controller.index_library()

        self.assertEqual(self.scan_requests, [])
        self.assertIsNone(self.controller._active_batch)

    def test_claims_the_batch_lane_and_requests_a_scan(self):
        self._set_roots(["/photos"])

        self.controller.index_library()

        self.assertEqual(self.controller._active_batch, "library_index")
        self.assertEqual(self.scan_requests, [["/photos"]])
        self.assertEqual(self.controller._embedding_batch_owner, "library_index")

    def test_scanned_files_missing_from_the_db_are_requested(self):
        self._set_roots(["/photos"])
        self.controller.index_library()
        self.mock_session_manager.repo.load_embeddings_for.return_value = {"h1": object()}

        self.controller._on_library_index_scanned(
            [{"name": "a", "path": "/photos/a.nef", "hash": "h1"}, {"name": "b", "path": "/photos/b.nef", "hash": "h2"}]
        )

        (requested,), _ = self.controller.embedding_requested.emit.call_args
        self.assertEqual([f["hash"] for f in requested], ["h2"])
        self.assertEqual(self.controller._active_batch, "library_index")  # released only once embedding finishes

    def test_nothing_missing_ends_the_batch_without_embedding(self):
        self._set_roots(["/photos"])
        self.controller.index_library()
        self.mock_session_manager.repo.load_embeddings_for.return_value = {"h1": object()}

        self.controller._on_library_index_scanned([{"name": "a", "path": "/photos/a.nef", "hash": "h1"}])

        self.controller.embedding_requested.emit.assert_not_called()
        self.assertIsNone(self.controller._active_batch)

    def test_a_stray_scan_result_with_no_active_batch_is_ignored(self):
        """Defends against the scan signal firing when nothing claimed the lane --
        it shouldn't be reachable, but must not crash or start an embedding batch."""
        self.controller._on_library_index_scanned([{"name": "a", "path": "/a.nef", "hash": "h1"}])
        self.controller.embedding_requested.emit.assert_not_called()

    def test_cancelling_during_the_scan_skips_the_embedding_batch(self):
        self._set_roots(["/photos"])
        self.controller.index_library()

        self.controller.abort_active_batch()
        self.controller._on_library_index_scanned([{"name": "a", "path": "/photos/a.nef", "hash": "h1"}])

        self.controller.embedding_requested.emit.assert_not_called()
        self.assertIsNone(self.controller._active_batch)

    def test_abort_cancels_the_shared_embedding_worker(self):
        self._set_roots(["/photos"])
        self.controller.index_library()
        self.controller.embedding_worker.cancel = MagicMock()

        self.controller.abort_active_batch()

        self.controller.embedding_worker.cancel.assert_called_once_with()

    def test_walk_progress_is_labeled_as_scanning_while_indexing(self):
        self._set_roots(["/photos"])
        self.controller.index_library()

        with patch.object(self.controller, "set_status") as status:
            self.controller._on_library_walk_progress(5)

        status.assert_called_once_with("Scanning library… 5 files")

    def test_walk_progress_is_labeled_as_searching_otherwise(self):
        with patch.object(self.controller, "set_status") as status:
            self.controller._on_library_walk_progress(5)

        status.assert_called_once_with("Searching library… 5 files")

    def test_a_scan_error_ends_the_batch_and_is_labeled_as_indexing(self):
        self._set_roots(["/photos"])
        self.controller.index_library()

        with patch.object(self.controller, "_report_worker_error") as report:
            self.controller._on_library_search_error("disk unplugged")

        report.assert_called_once_with("Library indexing", "disk unplugged")
        self.assertIsNone(self.controller._active_batch)

    def test_a_plain_search_error_is_still_labeled_as_search(self):
        with patch.object(self.controller, "_report_worker_error") as report:
            self.controller._on_library_search_error("disk unplugged")

        report.assert_called_once_with("Library search", "disk unplugged")

    def test_semantic_search_ranks_and_opens_matches(self):
        """The threshold is relative to the whole candidate pool's own score spread, so
        it needs a real background of unrelated scores to separate a match from -- one
        match against one lone unrelated file can't stand out from each other the way a
        real search's rare match stands out from its library's own baseline."""
        query = np.array([0.0, 1.0], dtype=np.float32)
        background = {
            f"far{i}": (f"/photos/far{i}.nef", np.array([np.sqrt(1.0 - c**2), c], dtype=np.float32))
            for i, c in enumerate(np.linspace(0.05, 0.15, 20))
        }
        self.mock_session_manager.repo.load_all_embeddings.return_value = {
            **background,
            "h1": ("/photos/close.nef", np.array([0.1, 0.9], dtype=np.float32) / np.linalg.norm([0.1, 0.9])),
        }
        with (
            patch.object(self.controller, "embed_search_query", return_value=query),
            patch.object(self.controller, "request_asset_discovery") as discovery,
        ):
            self.controller.request_library_semantic_search("a sunset")

        discovery.assert_called_once_with(["/photos/close.nef"], auto_open=True, replace_existing=True)

    def test_semantic_search_clears_both_filters_before_the_hand_off(self):
        """A search box left in search-by-meaning mode from before this run already
        applied its own in-session query (set_semantic_query, via the sidebar's live
        filter) to whatever was loaded previously. Left active, it would re-run the same
        outlier check against just the hand-off's own already-selected matches -- a small,
        mutually similar set with no background left to stand out from -- and could
        exclude the lot. A stale plain-text filter from an earlier, unrelated search is
        just as capable of zeroing this batch (its filenames are never going to contain
        the query text) once clearing the semantic query stops masking it -- clear_filters
        clears both in one rebuild rather than just the one that happened to be active.
        The hand-off's own ranking already is the filtered result."""
        query = np.array([0.0, 1.0], dtype=np.float32)
        background = {
            f"far{i}": (f"/photos/far{i}.nef", np.array([np.sqrt(1.0 - c**2), c], dtype=np.float32))
            for i, c in enumerate(np.linspace(0.05, 0.15, 20))
        }
        self.mock_session_manager.repo.load_all_embeddings.return_value = {
            **background,
            "h1": ("/photos/close.nef", np.array([0.1, 0.9], dtype=np.float32) / np.linalg.norm([0.1, 0.9])),
        }
        with (
            patch.object(self.controller, "embed_search_query", return_value=query),
            patch.object(self.controller, "request_asset_discovery"),
        ):
            self.controller.request_library_semantic_search("a sunset")

        self.mock_session_manager.asset_model.clear_filters.assert_called_once_with()

    def test_semantic_search_excludes_a_row_with_no_path(self):
        """A vector saved before the file_path column existed can't be opened from a
        library-wide match -- excluded rather than crashing on an empty path."""
        query = np.array([0.0, 1.0], dtype=np.float32)
        self.mock_session_manager.repo.load_all_embeddings.return_value = {"h1": ("", query)}
        with (
            patch.object(self.controller, "embed_search_query", return_value=query),
            patch.object(self.controller, "request_asset_discovery") as discovery,
        ):
            self.controller.request_library_semantic_search("a sunset")

        discovery.assert_not_called()

    def test_semantic_search_excludes_a_whole_scan_embedding_superseded_by_its_own_halves(self):
        """The whole-library indexer walks every physical file with no half-frame
        awareness, so a file keeps its whole-scan embedding once its two halves get
        their own -- unrotated, both subjects at once, a worse candidate than either
        half and never the one actually shown once split. Real half-hash embeddings
        existing for it (not merely split_scans() saying so, which is written from
        a roll-wide toggle and is not a per-file fact) is what proves it superseded."""
        query = np.array([0.0, 1.0], dtype=np.float32)
        background = {
            f"far{i}": (f"/photos/far{i}.nef", np.array([np.sqrt(1.0 - c**2), c], dtype=np.float32))
            for i, c in enumerate(np.linspace(0.05, 0.15, 20))
        }
        close = np.array([0.1, 0.9], dtype=np.float32) / np.linalg.norm([0.1, 0.9])
        self.mock_session_manager.repo.load_all_embeddings.return_value = {
            **background,
            "h1": ("/photos/whole.nef", close),
            "h1#1": ("/photos/whole.nef", close),
        }
        with (
            patch.object(self.controller, "embed_search_query", return_value=query),
            patch.object(self.controller, "request_asset_discovery") as discovery,
        ):
            self.controller.request_library_semantic_search("a sunset")

        discovery.assert_called_once_with(["/photos/whole.nef"], auto_open=True, replace_existing=True)

    def test_semantic_search_with_no_matches_does_not_open_anything(self):
        with (
            patch.object(self.controller, "embed_search_query", return_value=np.zeros(2, dtype=np.float32)),
            patch.object(self.controller, "request_asset_discovery") as discovery,
        ):
            self.mock_session_manager.repo.load_all_embeddings.return_value = {}
            self.controller.request_library_semantic_search("a sunset")

        discovery.assert_not_called()

    def test_semantic_search_with_no_embedding_is_a_noop(self):
        with (
            patch.object(self.controller, "embed_search_query", return_value=None),
            patch.object(self.controller, "request_asset_discovery") as discovery,
        ):
            self.controller.request_library_semantic_search("a sunset")

        discovery.assert_not_called()
        self.mock_session_manager.repo.load_all_embeddings.assert_not_called()

    def test_semantic_search_with_no_model_reports_not_ready(self):
        """Non-empty text but still no embedding means the model isn't ready --
        distinct from an empty box, which asks for a search instead."""
        with (
            patch.object(self.controller, "embed_search_query", return_value=None),
            patch.object(self.controller, "set_status") as status,
        ):
            self.controller.request_library_semantic_search("a sunset")

        self.assertEqual(status.call_args[0][0], "Search by meaning is not ready yet")

    def test_semantic_search_with_empty_text_asks_for_a_query(self):
        with (
            patch.object(self.controller, "embed_search_query", return_value=None),
            patch.object(self.controller, "set_status") as status,
        ):
            self.controller.request_library_semantic_search("   ")

        self.assertEqual(status.call_args[0][0], "Type a search first")


class TestLibrarySearch(unittest.TestCase):
    """The library search runs the film-strip query against folders on disk and opens
    what it finds. It must never hash: identity stays the loader's job."""

    def setUp(self):
        self.mock_session_manager = MagicMock(spec=DesktopSessionManager)
        self.mock_session_manager.state = AppState()
        self.mock_session_manager.repo = MagicMock()
        self.mock_session_manager.repo.load_settings_by_path.return_value = {}
        self.mock_session_manager.repo.load_file_marks_by_path.return_value = {}
        self.mock_session_manager.asset_model = MagicMock()

        with (
            patch("negpy.desktop.controller.RenderWorker") as mock_rw_class,
            patch("negpy.desktop.controller.PreviewManager") as mock_pm_class,
        ):
            mock_rw_class.return_value = MagicMock()
            mock_pm_class.return_value = MagicMock(spec=PreviewManager)
            self.controller = AppController(self.mock_session_manager)

        self.tasks = []
        self.controller.library_search_requested.connect(self.tasks.append)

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

    def _set_roots(self, roots):
        self.mock_session_manager.repo.get_global_setting.side_effect = lambda key, default=None: (
            roots if key == "library_roots" else default
        )

    def test_empty_query_does_not_search(self):
        self._set_roots(["/photos"])
        self.controller.request_library_search("   ")
        self.assertEqual(self.tasks, [])

    def test_search_without_roots_asks_for_a_folder_first(self):
        self._set_roots([])
        self.controller.request_library_search("film:portra")
        self.assertEqual(self.tasks, [])

    def test_search_carries_roots_edits_and_marks(self):
        self._set_roots(["/photos"])
        self.mock_session_manager.repo.load_settings_by_path.return_value = {"/photos/a.nef": WorkspaceConfig()}
        self.mock_session_manager.repo.load_file_marks_by_path.return_value = {"/photos/a.nef": "keeper"}

        self.controller.request_library_search("film:portra")

        self.assertEqual(len(self.tasks), 1)
        task = self.tasks[0]
        self.assertEqual(task.roots, ["/photos"])
        self.assertEqual(task.query, "film:portra")
        self.mock_session_manager.repo.load_settings_by_path.assert_not_called()
        self.assertEqual(set(task.load_configs()), {"/photos/a.nef"})
        self.assertEqual(task.load_marks(), {"/photos/a.nef": "keeper"})

    def test_results_replace_the_session(self):
        with patch.object(self.controller, "request_asset_discovery") as discovery:
            self.controller._on_library_search_finished(["/photos/a.nef", "/photos/b.nef"])

        discovery.assert_called_once_with(["/photos/a.nef", "/photos/b.nef"], auto_open=True, replace_existing=True)

    def test_results_clear_a_stale_semantic_query_before_the_hand_off(self):
        """A semantic query left over from an earlier, unrelated search-by-meaning run
        would otherwise re-rank this plain keyword search's own matches by an embedding
        that has nothing to do with them, dropping every file with no cached vector yet
        -- the mirror image of the semantic hand-off's own stale-filter problem. The
        hand-off's own match list already is the filtered result."""
        with patch.object(self.controller, "request_asset_discovery"):
            self.controller._on_library_search_finished(["/photos/a.nef", "/photos/b.nef"])

        self.mock_session_manager.asset_model.clear_filters.assert_called_once_with()

    def test_no_results_leaves_the_session_alone(self):
        with patch.object(self.controller, "request_asset_discovery") as discovery:
            self.controller._on_library_search_finished([])

        discovery.assert_not_called()

    def test_open_library_folder_replaces_or_appends(self):
        with patch("negpy.desktop.controller.os.path.isdir", return_value=True):
            with patch.object(self.controller, "request_asset_discovery") as discovery:
                self.controller.open_library_folder("/photos/roll_a")
                self.assertTrue(discovery.call_args.kwargs["replace_existing"])

                self.controller.open_library_folder("/photos/roll_a", add_to_session=True)
                self.assertFalse(discovery.call_args.kwargs["replace_existing"])

    def test_missing_folder_is_reported_not_opened(self):
        with patch("negpy.desktop.controller.os.path.isdir", return_value=False):
            with patch.object(self.controller, "request_asset_discovery") as discovery:
                self.controller.open_library_folder("/photos/gone")
        discovery.assert_not_called()

    def _dict_repo(self) -> None:
        """Swaps self.controller.session.repo's global settings for a real dict, so a
        roll written in one call is readable back in the next -- the class-wide fixture's
        bare MagicMock does not round-trip."""
        store: dict = {}
        self.controller.session.repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
        self.controller.session.repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)

    def test_opening_one_folder_recognizes_and_activates_it(self):
        self._dict_repo()
        with patch("negpy.desktop.controller.os.path.isdir", return_value=True):
            with patch.object(self.controller, "request_asset_discovery"):
                self.controller.open_library_folder("/photos/roll_a")

        from negpy.services.assets.rolls import folder_roll_id_for_path

        roll_id = folder_roll_id_for_path(self.controller.session.repo, "/photos/roll_a")
        self.assertIsNotNone(roll_id)
        self.assertEqual(self.controller.state.active_roll_id, roll_id)

    def test_opening_several_folders_leaves_no_single_active_roll(self):
        self._dict_repo()
        with patch("negpy.desktop.controller.os.path.isdir", return_value=True):
            with patch.object(self.controller, "request_asset_discovery"):
                self.controller.open_library_folders(["/photos/a", "/photos/b"])

        self.assertIsNone(self.controller.state.active_roll_id)

    def test_adding_to_session_does_not_recognize_a_folder(self):
        self._dict_repo()
        with patch("negpy.desktop.controller.os.path.isdir", return_value=True):
            with patch.object(self.controller, "request_asset_discovery"):
                self.controller.open_library_folder("/photos/roll_a", add_to_session=True)

        from negpy.services.assets.rolls import saved_rolls

        self.assertEqual(saved_rolls(self.controller.session.repo), {})

    def test_open_roll_with_a_missing_folder_asks_to_locate_it(self):
        self._dict_repo()
        from negpy.services.assets.rolls import recognize_folder

        roll_id = recognize_folder(self.controller.session.repo, "/photos/renamed_away")
        missing = []
        self.controller.roll_folder_missing.connect(missing.append)

        with patch.object(self.controller, "request_asset_discovery") as discovery:
            self.controller.open_roll(roll_id)

        self.assertEqual(missing, [roll_id])
        discovery.assert_not_called()

    def test_open_virtual_roll_whose_frames_are_all_gone_asks_to_locate_them(self):
        self._dict_repo()
        from negpy.services.assets.rolls import create_virtual_roll

        roll_id = create_virtual_roll(self.controller.session.repo, "picks", ["/photos/gone/a.tif"])
        missing = []
        self.controller.roll_folder_missing.connect(missing.append)

        with patch.object(self.controller, "request_asset_discovery") as discovery:
            self.controller.open_roll(roll_id)

        self.assertEqual(missing, [roll_id])
        discovery.assert_not_called()

    def test_remove_missing_frames_drops_only_the_gone_files_and_their_forks(self):
        self._dict_repo()
        import os
        import tempfile

        from negpy.services.assets.rolls import create_virtual_roll, roll_for_id

        with tempfile.TemporaryDirectory() as tmp:
            here = os.path.join(tmp, "a.tif")
            open(here, "wb").close()
            gone = os.path.join(tmp, "gone", "b.tif")
            repo = self.controller.session.repo
            roll_id = create_virtual_roll(repo, "picks", [here, gone])
            repo.file_hashes_for_path = lambda p: ["hb", "hb#1#roll:" + roll_id] if p == gone else []
            repo.delete_file_settings = MagicMock()
            with patch("negpy.desktop.controller.rolls.remove_members", wraps=rolls.remove_members) as remove:
                self.assertEqual(self.controller.remove_missing_frames(roll_id), 1)

            remove.assert_called_once_with(repo, roll_id, [gone], ["hb", "hb#1"])
            self.assertEqual(roll_for_id(repo, roll_id)["member_paths"], [here])
            self.assertEqual(self.controller.remove_missing_frames(roll_id), 0)

    def test_relinking_a_virtual_rolls_folders_moves_the_deepest_first_and_opens_it(self):
        self._dict_repo()
        with (
            patch.object(self.controller, "open_roll") as reopen,
            patch("negpy.desktop.controller.rehome_path_prefix") as rehome,
        ):
            self.controller.relink_member_folders("r1", [("/s/2024", "/a/2024"), ("/s/2024/rejects", "/b/rejects")])

        self.assertEqual([c.args[1:] for c in rehome.call_args_list], [("/s/2024/rejects", "/b/rejects"), ("/s/2024", "/a/2024")])
        reopen.assert_called_once_with("r1")

    def test_relinking_the_open_roll_repoints_its_frames_without_reopening(self):
        self._dict_repo()
        import os
        import tempfile

        from negpy.services.assets.rolls import recognize_folder

        with tempfile.TemporaryDirectory() as tmp:
            repo = self.controller.session.repo
            roll_id = recognize_folder(repo, os.path.join(tmp, "gone"))
            self.controller.state.active_roll_id = roll_id
            self.controller.state.uploaded_files = [{"path": os.path.join(tmp, "gone", "a.tif")}]
            with (
                patch.object(self.controller, "open_roll") as reopen,
                patch.object(self.controller.session, "rehome_folder_paths") as rehome,
                patch("negpy.desktop.controller.relink_folder_roll", return_value=(os.path.join(tmp, "gone"), "")),
            ):
                self.assertEqual(self.controller.relink_roll(roll_id, tmp), "")

        rehome.assert_called_once()
        reopen.assert_not_called()

    def test_relinking_a_closed_roll_opens_it_and_a_failure_returns_its_reason(self):
        self._dict_repo()
        with (
            patch.object(self.controller, "open_roll") as reopen,
            patch("negpy.desktop.controller.relink_folder_roll", return_value=("/old", "")),
        ):
            self.assertEqual(self.controller.relink_roll("r1", "/new"), "")
        reopen.assert_called_once_with("r1")

        with (
            patch.object(self.controller, "open_roll") as reopen,
            patch("negpy.desktop.controller.relink_folder_roll", return_value=(None, "folder_taken")),
        ):
            self.assertEqual(self.controller.relink_roll("r1", "/new"), "folder_taken")
        reopen.assert_not_called()

    @patch("negpy.desktop.controller.os.path.isdir", new=lambda _path: True)
    def test_open_roll_walks_only_a_folder_rolls_folder(self):
        """extra_paths from an older version are ignored."""
        self._dict_repo()
        from negpy.services.assets.rolls import ROLLS_KEY, recognize_folder

        repo = self.controller.session.repo
        roll_id = recognize_folder(repo, "/photos/roll_a")
        store = dict(repo.get_global_setting(ROLLS_KEY))
        store[roll_id] = {**store[roll_id], "extra_paths": ["/elsewhere/c.nef"]}
        repo.save_global_setting(ROLLS_KEY, store)

        with patch.object(self.controller, "request_asset_discovery") as discovery:
            self.controller.open_roll(roll_id)

        discovery.assert_called_once_with(["/photos/roll_a"], auto_open=True, replace_existing=True)
        self.assertEqual(self.controller.state.active_roll_id, roll_id)

    @patch("negpy.desktop.controller.os.path.isdir", new=lambda _path: True)
    def test_a_folder_roll_that_held_files_from_other_folders_says_so_once(self):
        self._dict_repo()
        from negpy.services.assets.rolls import ROLLS_KEY, recognize_folder

        repo = self.controller.session.repo
        with tempfile.TemporaryDirectory() as other:
            extra = os.path.join(other, "c.nef")
            open(extra, "w").close()
            roll_id = recognize_folder(repo, "/photos/roll_a")
            store = dict(repo.get_global_setting(ROLLS_KEY))
            store[roll_id] = {**store[roll_id], "name": "500T", "extra_paths": [extra, "/gone/d.nef"]}
            repo.save_global_setting(ROLLS_KEY, store)

            for click_load in (True, False):
                with (
                    patch.object(self.controller, "request_asset_discovery") as discovery,
                    patch("negpy.desktop.controller.QMessageBox") as box_class,
                ):
                    box = box_class.return_value
                    load = MagicMock()
                    box.addButton.side_effect = [load, MagicMock()]
                    box.clickedButton.return_value = load if click_load else None
                    self.controller.open_roll(roll_id)
                    self.controller._show_extras_notice()
                if click_load:
                    body = box_class.call_args.args[2]
                    self.assertTrue(body.startswith("“500T” held 1 frame from other folders."), body)
                    discovery.assert_called_with([extra], auto_open=True, user_add=True)
                else:
                    box_class.assert_not_called()
                    self.assertEqual(discovery.call_count, 1, "only the open's own discovery, no notice the second time")

    def test_files_added_to_an_open_folder_roll_from_another_folder_stay_out_of_it(self):
        """An open virtual roll gains what is added; a folder roll gains nothing."""
        self._dict_repo()
        from negpy.services.assets.rolls import create_virtual_roll, recognize_folder, roll_for_id

        repo = self.controller.session.repo
        folder_roll = recognize_folder(repo, "/photos/roll_a")
        virtual_roll = create_virtual_roll(repo, "Picks", ["/a.nef"])
        self.controller.generate_missing_thumbnails = MagicMock()
        for roll_id in (folder_roll, virtual_roll):
            self.controller.state.active_roll_id = roll_id
            self.controller._replace_after_discovery = False
            self.controller._on_discovery_finished([{"name": "c", "path": f"/elsewhere/{roll_id}.nef", "hash": roll_id}])

        self.assertEqual(roll_for_id(repo, folder_roll)["extra_paths"], [])
        self.assertEqual(roll_for_id(repo, virtual_roll)["member_paths"], ["/a.nef", f"/elsewhere/{virtual_roll}.nef"])

    def test_save_to_folder_roll_applies_to_loose_frames_of_one_folder_without_a_roll(self):
        self._dict_repo()
        from negpy.services.assets.rolls import recognize_folder, roll_for_id

        repo = self.controller.session.repo
        with tempfile.TemporaryDirectory() as root:
            a, b = os.path.join(root, "500T"), os.path.join(root, "B")
            for folder, names in ((a, ("a1.tif", "a2.tif", "a3.tif")), (b, ("b1.tif",))):
                os.makedirs(folder)
                for n in names:
                    open(os.path.join(folder, n), "w").close()
            frame = lambda folder, n: {"name": n, "path": os.path.join(folder, n), "hash": n}  # noqa: E731
            self.controller.state.active_roll_id = None
            self.controller.state.duplicate_paths = set()

            self.controller.state.uploaded_files = [frame(a, "a1.tif"), frame(b, "b1.tif")]
            choice, reason = self.controller.save_choice()
            self.assertEqual(choice, "blocked")
            self.assertIn("more than one folder", reason)

            self.controller.state.uploaded_files = [frame(a, "a1.tif"), frame(a, "a2.tif")]
            self.controller.state.duplicate_paths = {os.path.join(b, "b1.tif")}
            self.assertEqual(self.controller.save_choice()[0], "ready", "a duplicate turned away from another folder does not count")
            self.controller.state.duplicate_paths = set()
            synced = []
            self.controller.config_updated.connect(lambda: synced.append(self.controller.state.active_roll_id))
            with patch.object(self.controller.session, "persist_session") as persist, patch.object(self.controller, "set_status") as status:
                roll_id = self.controller.save_to_folder_roll()
            self.assertEqual(synced, [roll_id], "the cards resync to show the new roll")
            entry = roll_for_id(repo, roll_id)
            self.assertEqual((entry["kind"], entry["name"]), ("folder", "500T"))
            self.assertEqual(entry["excluded_paths"], [os.path.join(a, "a3.tif")])
            self.assertEqual(self.controller.state.active_roll_id, roll_id)
            persist.assert_called_once()
            status.assert_called_with("Saved as folder roll “500T”", 3000)
            self.assertEqual(self.controller.save_choice(), ("hidden", ""), "a roll is open now")

            self.controller.state.active_roll_id = None
            other = recognize_folder(repo, b, name="B roll")
            self.controller.state.uploaded_files = [frame(b, "b1.tif")]
            self.assertEqual(self.controller.save_choice(), ("blocked", "“B roll” is already a folder roll, so open it from the Library."))
            with patch.object(self.controller, "set_status") as status:
                self.assertIsNone(self.controller.save_to_folder_roll())
            status.assert_called_once()
            self.assertEqual(self.controller.state.active_roll_id, None)
            self.assertEqual(roll_for_id(repo, other).get("excluded_paths", []), [])

    def test_save_to_folder_roll_converts_a_virtual_roll_of_one_folder_in_place(self):
        self._dict_repo()
        from negpy.services.assets.composites import remember_composites
        from negpy.services.assets.rolls import create_virtual_roll, roll_for_id

        repo = self.controller.session.repo
        with tempfile.TemporaryDirectory() as root:
            a, b = os.path.join(root, "500T"), os.path.join(root, "B")
            for folder, names in ((a, ("a1.tif", "a2.tif", "a3.tif", "a4.tif")), (b, ("b1.tif",))):
                os.makedirs(folder)
                for n in names:
                    open(os.path.join(folder, n), "w").close()
            path = lambda folder, n: os.path.join(folder, n)  # noqa: E731
            stitch = {"path": path(a, "a1.tif"), "hash": "s1", "stitch_paths": (path(a, "a1.tif"), path(a, "a2.tif"))}
            remember_composites(repo, [{**stitch, "stitch_transforms": [], "stitch_canvas": [1, 1], "stitch_sizes": []}])
            picks = create_virtual_roll(repo, "Picks", [path(a, "a1.tif"), path(a, "a3.tif"), path(a, "gone.tif")])
            spans = create_virtual_roll(repo, "Spans", [path(a, "a1.tif"), path(b, "b1.tif")])
            self.controller.state.active_roll_id = None

            self.assertEqual(self.controller.save_choice(picks), ("ready", ""))
            self.assertEqual(self.controller.save_choice(spans)[0], "blocked")
            with patch.object(self.controller, "set_status") as status:
                self.assertEqual(self.controller.save_to_folder_roll(picks), picks)
            entry = roll_for_id(repo, picks)
            self.assertEqual((entry["kind"], entry["name"]), ("folder", "500T"))
            self.assertEqual(entry["excluded_paths"], [path(a, "a4.tif")], "a stitch part stays in the roll")
            self.assertIn("1 file no longer on disk left the roll", status.call_args.args[0])
            self.assertEqual(self.controller.save_choice(picks), ("hidden", ""))

            other = create_virtual_roll(repo, "Again", [path(a, "a3.tif")])
            self.assertEqual(
                self.controller.save_choice(other), ("blocked", "“500T” is already a folder roll, so open it from the Library.")
            )

    def test_restore_removed_frames_brings_them_back_and_loads_them_in_the_open_roll(self):
        self._dict_repo()
        from negpy.services.assets.rolls import recognize_folder, remove_members, roll_for_id

        repo = self.controller.session.repo
        with tempfile.TemporaryDirectory() as folder:
            frames = [os.path.join(folder, f"{n}.tif") for n in (1, 2)]
            for path in frames:
                open(path, "w").close()
            roll_id = recognize_folder(repo, folder)
            self.controller.rgb_scan_mode_for_roll = MagicMock(return_value=False)
            for active in (None, roll_id):
                with self.subTest(open=bool(active)):
                    remove_members(repo, roll_id, frames, [])
                    self.assertEqual(self.controller.removed_frame_count(roll_id), 2)
                    self.controller.state.active_roll_id = active
                    with patch.object(self.controller, "request_asset_discovery") as discovery:
                        self.controller.restore_removed_frames(roll_id)
                    self.assertEqual(roll_for_id(repo, roll_id)["excluded_paths"], [])
                    self.assertEqual(self.controller.removed_frame_count(roll_id), 0)
                    if active:
                        discovery.assert_called_once_with(frames)
                    else:
                        discovery.assert_not_called()

    def test_a_user_add_to_a_folder_roll_says_what_stays_for_this_session(self):
        self._dict_repo()
        from negpy.services.assets.rolls import recognize_folder, remove_members, rename_roll

        repo = self.controller.session.repo
        roll_id = recognize_folder(repo, "/photos/roll_a")
        rename_roll(repo, roll_id, "500T")
        remove_members(repo, roll_id, ["/photos/roll_a/1.nef"], [])
        self.controller.generate_missing_thumbnails = MagicMock()
        cases = (
            ([], ["/elsewhere/c.nef", "/elsewhere/d.nef"], True, "Loaded 2 frames for this session only."),
            (["/photos/roll_a/1.nef"], ["/elsewhere/e.nef"], True, "Added 1 frame to “500T”. Loaded 1 frame"),
            ([], ["/elsewhere/f.nef"], False, None),
            ([], ["/photos/roll_a/2.nef"], True, None),
        )
        for own, outside, user_add, message in cases:
            with self.subTest(outside=outside, user_add=user_add):
                self.controller.state.active_roll_id = roll_id
                self.controller._replace_after_discovery = False
                self.controller._user_add_after_discovery = user_add
                assets = [{"name": os.path.basename(p), "path": p, "hash": p} for p in (*own, *outside)]
                with patch.object(self.controller, "set_status") as status:
                    self.controller._on_discovery_finished(assets)
                notes = [c.args[0] for c in status.call_args_list if "this session only" in c.args[0]]
                if message is None:
                    self.assertEqual(notes, [])
                else:
                    self.assertEqual(len(notes), 1)
                    self.assertTrue(notes[0].startswith(message), notes[0])
                    self.assertIn("Save as Virtual Roll…", notes[0])
                self.assertFalse(self.controller._user_add_after_discovery)

    def test_open_roll_loads_a_virtual_rolls_member_paths(self):
        self._dict_repo()
        from negpy.services.assets.rolls import create_virtual_roll

        roll_id = create_virtual_roll(self.controller.session.repo, "Portra", ["/a.nef", "/b.nef"])

        with patch.object(self.controller, "request_asset_discovery") as discovery:
            self.controller.open_roll(roll_id)

        discovery.assert_called_once_with(["/a.nef", "/b.nef"], auto_open=True, replace_existing=True)

    def test_open_roll_reports_an_unknown_id(self):
        self._dict_repo()
        with patch.object(self.controller, "request_asset_discovery") as discovery:
            self.controller.open_roll("not-a-real-id")
        discovery.assert_not_called()

    def test_save_as_roll_starts_from_the_open_rolls_settings(self):
        """The frames look the same in the new roll: its modes, defaults and their locks."""
        self._dict_repo()
        from negpy.services.assets import rolls

        repo = self.controller.session.repo
        source = rolls.recognize_folder(repo, "/photos/portra")
        rolls.set_roll_defaults(repo, source, film_stock_id="portra400")
        rolls.add_frame_seed(repo, source, cast_removal_strength=0.5)
        rolls.set_frame_override(repo, source, "h12", "film", True)
        rolls.set_frame_override(repo, source, "h99", "film", True)
        rolls.set_roll_normalization(repo, source, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))
        rolls.create_scene(repo, source, "Beach", ["h12"])
        repo.save_global_setting("half_frame_mode_by_roll", {source: True})
        repo.save_global_setting("rgbscan_mode_by_roll", {source: True})
        self.controller.state.active_roll_id = source
        self.controller.state.uploaded_files = [
            {"path": "/photos/portra/12.tif", "hash": f"h12#roll:{source}"},
            {"path": "/photos/portra/13.tif", "hash": "h13"},
        ]

        roll_id = self.controller.create_roll_from_session("Portra picks")

        entry = rolls.roll_for_id(repo, roll_id)
        self.assertEqual(entry["defaults"], {"film_stock_id": "portra400"})
        self.assertEqual(entry["frame_seed"], {"cast_removal_strength": 0.5})
        self.assertEqual(entry["frame_overrides"], {"h12": ["film"]})
        self.assertNotIn("normalization", entry)
        self.assertNotIn("scenes", entry)
        self.assertTrue(self.controller.half_frame_mode_for_roll(roll_id))
        self.assertTrue(self.controller.rgb_scan_mode_for_roll(roll_id))

    def test_save_as_roll_carries_each_frames_edit_made_only_in_the_open_roll(self):
        """A frame edited independently in the open roll keeps that edit, and its look, in the new roll."""
        self._dict_repo()
        from negpy.services.assets import rolls

        repo = self.controller.session.repo
        source = rolls.recognize_folder(repo, "/photos/portra")
        rolls.fork_edit(repo, source, "h1", "/photos/portra/1.tif", WorkspaceConfig())
        self.controller.state.active_roll_id = source
        self.controller.state.current_file_hash = "h2"
        self.controller.state.uploaded_files = [
            {"path": "/photos/portra/1.tif", "hash": rolls.roll_edit_hash("h1", source)},
            {"path": "/photos/portra/2.tif", "hash": "h2"},
        ]
        own_edit = WorkspaceConfig()
        self.controller.session.config_for_asset = MagicMock(return_value=own_edit)
        repo.save_file_settings.reset_mock()

        roll_id = self.controller.create_roll_from_session("Portra picks")

        self.controller.session.save_active_edit.assert_called_once()
        self.assertEqual(self.controller.state.uploaded_files[0]["hash"], rolls.roll_edit_hash("h1", roll_id))
        self.assertEqual(self.controller.state.uploaded_files[1]["hash"], "h2")
        self.assertTrue(rolls.is_forked(repo, roll_id, "h1"))
        repo.save_file_settings.assert_called_once_with(rolls.roll_edit_hash("h1", roll_id), own_edit, file_path="/photos/portra/1.tif")

    def test_save_as_roll_saves_the_open_roll_with_the_session(self):
        self._dict_repo()
        self.controller.state.active_roll_id = None
        self.controller.state.uploaded_files = [{"path": "/a.nef", "hash": "h1"}]
        self.controller.session.persist_session = MagicMock()

        self.controller.create_roll_from_session("Picks")

        self.controller.session.persist_session.assert_called_once()

    def test_save_as_roll_from_search_results_keeps_half_frame_only_when_every_frame_is_a_half(self):
        self._dict_repo()
        self.controller.state.active_roll_id = None
        self.controller.state.half_frame_loose = False
        halves = [{"path": "/r/a.nef", "hash": "h1#1", "half": 1}, {"path": "/r/a.nef", "hash": "h1#2", "half": 2}]
        for loaded, expected in ((halves, True), (halves + [{"path": "/x/b.nef", "hash": "h2"}], False)):
            with self.subTest(whole_frames=len(loaded) - 2):
                self.controller.state.active_roll_id = None
                self.controller.state.uploaded_files = list(loaded)
                roll_id = self.controller.create_roll_from_session("Picks")
                self.assertIs(self.controller.half_frame_mode_for_roll(roll_id), expected)

    def test_save_as_roll_with_no_roll_open_takes_the_no_roll_modes(self):
        self._dict_repo()
        from negpy.services.assets import rolls

        repo = self.controller.session.repo
        self.controller.state.half_frame_loose = True
        self.controller.state.active_roll_id = None
        self.controller.state.uploaded_files = [{"path": "/a.nef", "hash": "h1"}]

        roll_id = self.controller.create_roll_from_session("Picks")

        self.assertTrue(self.controller.half_frame_mode_for_roll(roll_id))
        self.assertNotIn("defaults", rolls.roll_for_id(repo, roll_id))

    def test_create_roll_from_session_saves_the_loaded_paths(self):
        self._dict_repo()
        self.controller.state.uploaded_files = [{"path": "/a.nef"}, {"path": "/b.nef"}]

        roll_id = self.controller.create_roll_from_session("Portra")

        from negpy.services.assets.rolls import roll_for_id

        entry = roll_for_id(self.controller.session.repo, roll_id)
        self.assertEqual(entry["kind"], "virtual")
        self.assertEqual(entry["name"], "Portra")
        self.assertEqual(entry["member_paths"], ["/a.nef", "/b.nef"])
        self.assertEqual(self.controller.state.active_roll_id, roll_id)

    def test_request_rename_roll_display_name_only(self):
        self._dict_repo()
        from negpy.services.assets.rolls import create_virtual_roll, roll_for_id

        roll_id = create_virtual_roll(self.controller.session.repo, "Portra", [])

        result = self.controller.request_rename_roll(roll_id, "Portra 400", False)

        self.assertTrue(result)
        self.assertEqual(roll_for_id(self.controller.session.repo, roll_id)["name"], "Portra 400")
        self.controller.session.rehome_folder_paths.assert_not_called()

    def test_request_rename_roll_repoints_open_frames_when_the_roll_is_not_active(self):
        self._dict_repo()
        from negpy.services.assets.rolls import recognize_folder, roll_for_id

        with tempfile.TemporaryDirectory() as d:
            old_path = os.path.join(d, "roll_a")
            os.mkdir(old_path)
            roll_id = recognize_folder(self.controller.session.repo, old_path)
            self.controller.state.active_roll_id = None

            result = self.controller.request_rename_roll(roll_id, "roll_b", True)

            self.assertTrue(result)
            new_path = os.path.join(d, "roll_b")
            self.assertTrue(os.path.isdir(new_path))
            self.assertEqual(roll_for_id(self.controller.session.repo, roll_id)["folder_path"], new_path)
            self.assertEqual(roll_for_id(self.controller.session.repo, roll_id)["name"], "roll_b")
            # A child roll or a virtual roll can hold open frames under the folder.
            self.controller.session.rehome_folder_paths.assert_called_once_with(old_path, new_path)

    def test_request_rename_roll_rehomes_the_active_rolls_paths(self):
        self._dict_repo()
        from negpy.services.assets.rolls import recognize_folder

        with tempfile.TemporaryDirectory() as d:
            old_path = os.path.join(d, "roll_a")
            os.mkdir(old_path)
            roll_id = recognize_folder(self.controller.session.repo, old_path)
            self.controller.state.active_roll_id = roll_id

            result = self.controller.request_rename_roll(roll_id, "roll_b", True)

            self.assertTrue(result)
            new_path = os.path.join(d, "roll_b")
            self.controller.session.rehome_folder_paths.assert_called_once_with(old_path, new_path)

    def test_request_rename_roll_disk_failure_leaves_the_display_name_alone(self):
        self._dict_repo()
        from negpy.services.assets.rolls import recognize_folder, roll_for_id

        with tempfile.TemporaryDirectory() as d:
            old_path = os.path.join(d, "roll_a")
            os.mkdir(old_path)
            os.mkdir(os.path.join(d, "roll_b"))  # collides with the requested new name
            roll_id = recognize_folder(self.controller.session.repo, old_path)

            result = self.controller.request_rename_roll(roll_id, "roll_b", True)

            self.assertFalse(result)
            entry = roll_for_id(self.controller.session.repo, roll_id)
            self.assertEqual(entry["name"], "roll_a")
            self.assertEqual(entry["folder_path"], old_path)
            self.controller.session.rehome_folder_paths.assert_not_called()

    def test_create_roll_from_session_with_nothing_loaded(self):
        self._dict_repo()
        self.controller.state.uploaded_files = []
        self.assertIsNone(self.controller.create_roll_from_session("Portra"))

    def test_appending_while_a_roll_is_active_extends_its_membership(self):
        self._dict_repo()
        from negpy.services.assets.rolls import create_virtual_roll, roll_for_id

        roll_id = create_virtual_roll(self.controller.session.repo, "Portra", ["/a.nef"])
        self.controller.state.active_roll_id = roll_id

        self.controller._replace_after_discovery = False
        self.controller._on_discovery_finished([{"path": "/b.nef", "hash": "hb", "name": "b.nef"}])

        self.assertEqual(roll_for_id(self.controller.session.repo, roll_id)["member_paths"], ["/a.nef", "/b.nef"])

    def test_replacing_does_not_extend_the_previously_active_roll(self):
        self._dict_repo()
        from negpy.services.assets.rolls import create_virtual_roll, roll_for_id

        roll_id = create_virtual_roll(self.controller.session.repo, "Portra", ["/a.nef"])
        self.controller.state.active_roll_id = roll_id

        # The replace branch reaches further into session/asset_model than this fixture's
        # bare mock supports; only what this test cares about (roll membership) needs it.
        self.mock_session_manager.asset_model = MagicMock(visible_actual_indices_ordered=MagicMock(return_value=[]))
        self.controller._replace_after_discovery = True
        self.controller._on_discovery_finished([{"path": "/b.nef", "hash": "hb", "name": "b.nef"}])

        self.assertEqual(roll_for_id(self.controller.session.repo, roll_id)["member_paths"], ["/a.nef"])

    def test_library_search_results_clear_the_active_roll(self):
        self._dict_repo()
        from negpy.services.assets.rolls import create_virtual_roll

        roll_id = create_virtual_roll(self.controller.session.repo, "Portra", ["/a.nef"])
        self.controller.state.active_roll_id = roll_id

        with patch.object(self.controller, "request_asset_discovery"):
            self.controller._on_library_search_finished(["/c.nef"])

        self.assertIsNone(self.controller.state.active_roll_id)

    def test_has_rolls_reflects_the_store(self):
        self._dict_repo()
        self.assertFalse(self.controller.has_rolls())

        from negpy.services.assets.rolls import create_virtual_roll

        create_virtual_roll(self.controller.session.repo, "Portra", [])
        self.assertTrue(self.controller.has_rolls())

    def test_opening_a_folder_registers_it_as_a_search_root(self):
        self._dict_repo()
        with patch("negpy.desktop.controller.os.path.isdir", return_value=True):
            with patch.object(self.controller, "request_asset_discovery"):
                self.controller.open_library_folder("/photos/roll_a")

        self.assertIn("/photos/roll_a", self.controller.library_roots())

    def test_adding_to_session_does_not_register_a_search_root(self):
        self._dict_repo()
        with patch("negpy.desktop.controller.os.path.isdir", return_value=True):
            with patch.object(self.controller, "request_asset_discovery"):
                self.controller.open_library_folder("/photos/roll_a", add_to_session=True)

        self.assertEqual(self.controller.library_roots(), [])

    def test_import_subfolders_as_rolls_recognizes_each_one_and_registers_the_parent(self):
        self._dict_repo()
        found = ["/scans/roll_a", "/scans/2024/roll_b"]
        with patch("negpy.services.assets.rolls.discover_roll_folders", return_value=found):
            roll_ids = self.controller.import_subfolders_as_rolls("/scans")

        self.assertEqual(len(roll_ids), 2)
        self.assertIn("/scans", self.controller.library_roots())

    def test_import_subfolders_as_rolls_with_none_found_registers_nothing(self):
        self._dict_repo()
        with patch("negpy.services.assets.rolls.discover_roll_folders", return_value=[]):
            roll_ids = self.controller.import_subfolders_as_rolls("/scans")

        self.assertEqual(roll_ids, [])
        self.assertEqual(self.controller.library_roots(), [])

    def test_rediscover_rolls_walks_every_import_source_again(self):
        self._dict_repo()
        # Both the import and the rewalk walk the source in its normalized spelling.
        source = os.path.normpath("/scans")
        found = {source: ["/scans/roll_a"]}
        with patch("negpy.services.assets.rolls.discover_roll_folders", side_effect=lambda p, _filters, _exports=(): found[p]):
            self.controller.import_subfolders_as_rolls("/scans")
            found[source] = ["/scans/roll_a", "/scans/roll_b"]
            new, dropped = self.controller.rediscover_rolls()

        self.assertEqual((new, dropped), (1, 0))
        self.assertTrue(self.controller.has_rolls())


class TestSplashPreviewRaceGuard(unittest.TestCase):
    """A backlogged splash-decode worker can land after the real render for the same
    file already has -- e.g. a prefetched neighbour whose full pipeline finishes
    before its own splash request reaches the front of the queue. Painting a late
    splash then would stomp the correct positive with the raw, un-inverted embedded
    thumbnail (glaringly wrong on a negative)."""

    def _panel(self, *, requested_path="a.dng", hash_for_path="h1"):
        panel = MagicMock()
        panel._requested_file_path = requested_path
        panel._file_hash_for_path.return_value = hash_for_path
        panel._split_active_half.return_value = ("RAW", (100, 100))
        panel._is_stale_preview.return_value = False
        panel.state = AppState()
        return panel

    def test_a_decode_from_an_earlier_load_is_dropped(self):
        """Both halves of a scan share a path; only the generation tells their decodes apart."""
        panel = self._panel()
        panel._prefetch_gen = 5
        panel._is_stale_preview = lambda g: AppController._is_stale_preview(panel, g)

        AppController._on_splash_preview(panel, "a.dng", "RAW", (100, 100), 4)
        AppController._on_preview_loaded(panel, "a.dng", "RAW", (100, 100), "sRGB", None, "", None, None, 4)

        self.assertNotIn("base_positive", panel.state.last_metrics)
        self.assertIsNone(panel.state.preview_raw)
        panel.request_render.assert_not_called()

    def test_splash_skipped_once_the_real_render_for_this_file_already_landed(self):
        panel = self._panel(hash_for_path="h1")
        panel.state.last_metrics["splash"] = False
        panel.state.last_metrics["source_hash"] = "h1"

        AppController._on_splash_preview(panel, "a.dng", "RAW", (100, 100))

        self.assertNotIn("base_positive", panel.state.last_metrics)
        panel.image_updated.emit.assert_not_called()

    def test_splash_paints_normally_before_any_real_render_has_landed(self):
        panel = self._panel(hash_for_path="h1")

        AppController._on_splash_preview(panel, "a.dng", "RAW", (100, 100))

        self.assertEqual(panel.state.last_metrics["base_positive"], "RAW")
        self.assertTrue(panel.state.last_metrics["splash"])
        panel.image_updated.emit.assert_called_once()

    def test_splash_not_suppressed_by_a_different_files_render(self):
        """The guard must key off the file splash is arriving for, not just whether
        *any* render recently landed -- else a legitimate splash for a fresh frame
        would wrongly be swallowed by the frame just left."""
        panel = self._panel(requested_path="b.dng", hash_for_path="h2")
        panel.state.last_metrics["splash"] = False
        panel.state.last_metrics["source_hash"] = "h1"  # a different file's render
        panel.state.last_metrics["rotation_view"] = True

        AppController._on_splash_preview(panel, "b.dng", "RAW", (100, 100))

        self.assertEqual(panel.state.last_metrics["base_positive"], "RAW")
        self.assertFalse(panel.state.last_metrics["rotation_view"])

    def test_splash_ignored_for_a_stale_navigation_request(self):
        panel = self._panel(requested_path="b.dng")

        AppController._on_splash_preview(panel, "a.dng", "RAW", (100, 100))

        self.assertNotIn("base_positive", panel.state.last_metrics)
        panel.image_updated.emit.assert_not_called()

    @patch("negpy.desktop.controller.PREFETCH_WORKERS", 2)
    def test_deferred_neighbor_wave_retries_when_in_flight_ram_clears_and_stops_when_stalled(self):
        from negpy.desktop.workers.render import PreviewLoadTask

        # The second task is rejected before the first one warms.
        t1 = PreviewLoadTask(file_path="/scan.arw", workspace_color_space="sRGB", use_camera_wb=False, generation=7, file_hash="s#1")
        t2 = PreviewLoadTask(file_path="/scan2.arw", workspace_color_space="sRGB", use_camera_wb=False, generation=7, file_hash="s#2")
        warm_hashes: set[str] = set()
        emitted: list[str] = []

        ctrl = SimpleNamespace(
            _foreground_work_active=lambda: False,
            _prefetch_gen=7,
            _prefetch_in_flight=[],
            _neighbor_prefetch_queue=[t1, t2],
            _prefetch_wave_tasks=[],
            _thumbnails_paused_for_foreground=False,
            preview_service=SimpleNamespace(
                peek_linear_preview=lambda _p, _cs, *, file_hash=None, **_kw: (("BUF", (4, 4), {}) if file_hash in warm_hashes else None),
            ),
            prefetch_load_requested=SimpleNamespace(emit=lambda task: emitted.append(task.file_hash)),
        )
        ctrl._start_next_neighbor_prefetch = lambda: AppController._start_next_neighbor_prefetch(ctrl)

        # Wave 1 dispatches both; t2 rejects early while t1 warms afterward.
        AppController._start_next_neighbor_prefetch(ctrl)
        self.assertEqual(emitted, ["s#1", "s#2"])

        AppController._on_neighbor_prefetch_finished(ctrl, 7, "/scan2.arw")  # t2 rejected first
        warm_hashes.add("s#1")
        AppController._on_neighbor_prefetch_finished(ctrl, 7, "/scan.arw")  # t1 warmed second

        # Because Wave 1 warmed s#1, Wave 2 retries only s#2 in dispatch order.
        self.assertEqual(emitted, ["s#1", "s#2", "s#2"])

        # If Wave 2 warms 0 tasks (e.g. cache is genuinely full), Wave 3 is NOT scheduled.
        AppController._on_neighbor_prefetch_finished(ctrl, 7, "/scan2.arw")
        self.assertEqual(emitted, ["s#1", "s#2", "s#2"])
        self.assertEqual(ctrl._prefetch_wave_tasks, [])
