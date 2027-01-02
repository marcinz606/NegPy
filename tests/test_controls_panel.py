"""_sync_scope_buttons: each card's Frame | Roll choice. _reset_process_fields: a card's reset scoped to only the fields it shows.

Stub-on-unbound-method, like test_right_panel_wiring.py: ControlsPanel pulls in every
sidebar in the app, so no test here constructs a real one.
"""

from dataclasses import replace
import pytest
from unittest.mock import MagicMock


from negpy.desktop.session import AppState
from negpy.desktop.view.sidebar.controls_panel import _DEMOSAIC_FIELDS, _FADE_FIELDS, _SENSOR_FIELDS, ControlsPanel
from negpy.features.exposure.models import ExposureConfig
from negpy.features.process.models import cast_removal_for_mode, DemosaicMode, ProcessConfig, ProcessMode
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG


def _panel_stub(*, active_roll_id="roll1", locked_cards=()) -> MagicMock:
    panel = MagicMock()
    panel.film_section = MagicMock()
    panel.sensor_section = MagicMock()
    panel.fade_section = MagicMock()
    panel.demosaic_section = MagicMock()
    panel.baseline_section = MagicMock()
    panel.process_section = MagicMock()
    panel.autocrop_section = MagicMock()
    panel.optics_section = MagicMock()
    panel._roll_sections = lambda: ControlsPanel._roll_sections(panel)
    panel._frame_sections = lambda: ControlsPanel._frame_sections(panel)
    panel.controller.state.active_roll_id = active_roll_id
    panel.controller.locked_roll_cards.side_effect = lambda: set(locked_cards)
    return panel


def _scope(section) -> str:
    return section.set_scope_buttons.call_args[0][1]


def test_every_card_reads_frame_with_no_roll_spanning_the_frames():
    """A library search's results are not one roll, so no card can hold a value shared
    across them: every one is that frame's own. Reading Roll there would promise a
    shared value that cannot exist, and the click would have no roll to act on."""
    panel = _panel_stub(active_roll_id=None)

    ControlsPanel._sync_scope_buttons(panel)

    for _key, section in panel._roll_sections():
        assert _scope(section) == "frame"
        assert section.set_scope_buttons.call_args.kwargs["roll_enabled"] is False


def test_the_pair_stays_visible_with_no_roll_so_the_scope_is_still_stated():
    panel = _panel_stub(active_roll_id=None)

    ControlsPanel._sync_scope_buttons(panel)

    for _key, section in panel._roll_sections():
        assert section.set_scope_buttons.call_args[0][0] is True


def test_an_active_roll_leaves_the_roll_half_usable():
    panel = _panel_stub(locked_cards=())

    ControlsPanel._sync_scope_buttons(panel)

    for _key, section in panel._roll_sections():
        assert _scope(section) == "roll"
        assert section.set_scope_buttons.call_args.kwargs["roll_enabled"] is True


def test_sync_scope_buttons_marks_only_the_diverged_card_as_frame():
    panel = _panel_stub(locked_cards={"demosaic"})

    ControlsPanel._sync_scope_buttons(panel)

    assert _scope(panel.demosaic_section) == "frame"
    for section in (panel.film_section, panel.sensor_section, panel.process_section):
        assert _scope(section) == "roll"


def test_frame_cards_carry_no_scope_pair():
    """A frame card's values are always this frame's own; its copy button is Apply to Frames."""
    panel = _panel_stub()

    ControlsPanel._sync_scope_buttons(panel)

    panel.tone_section.set_scope_buttons.assert_not_called()
    panel.tone_section.set_roll_revert.assert_not_called()


def test_sync_scope_buttons_disables_rather_than_hides_the_pair_with_no_roll_open():
    """The pair stays readable so the scope is stated, and only the half with nothing to act on is turned off."""
    panel = _panel_stub(active_roll_id=None)

    ControlsPanel._sync_scope_buttons(panel)

    for section in (panel.film_section, panel.sensor_section):
        assert section.set_scope_buttons.call_args[0][0] is True
        assert section.set_scope_buttons.call_args.kwargs["roll_enabled"] is False


def test_optics_reads_frame_when_either_of_its_cards_is_locked():
    for locked in ({"lens"}, {"flatfield"}):
        panel = _panel_stub(locked_cards=locked)

        ControlsPanel._sync_scope_buttons(panel)

        assert _scope(panel.optics_section) == "frame"


def test_the_optics_pair_drives_both_of_its_cards():
    panel = _panel_stub()

    ControlsPanel._on_scope_selected(panel, "optics", "roll")

    panel.controller.set_card_scope.assert_called_once_with(("lens", "flatfield"), "roll")


def test_a_roll_card_routes_both_halves_to_the_controller():
    """Roll-tab cards share one entry point with the Metadata tab's, so the two panels
    cannot drift on what a click means."""
    panel = _panel_stub(locked_cards={"demosaic"})

    ControlsPanel._on_scope_selected(panel, "demosaic", "roll")
    panel.controller.set_card_scope.assert_called_once_with("demosaic", "roll")

    panel.controller.set_card_scope.reset_mock()
    ControlsPanel._on_scope_selected(panel, "optics", "roll")
    panel.controller.set_card_scope.assert_called_once_with(("lens", "flatfield"), "roll")

    panel.controller.set_card_scope.reset_mock()
    ControlsPanel._on_scope_selected(panel, "process", "frame")
    panel.controller.set_card_scope.assert_called_once_with("process", "frame")


def test_reset_process_fields_only_touches_the_given_fields():
    """Regression: Normalization's own reset must not also reset Positive (moved
    beside Film Mode) or a Calibration/Demosaic field -- all three cards, and Film
    Mode, live on the same ProcessConfig, but each reset is scoped to its own card."""
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = panel.controller.state.config
    panel.controller.state.config = replace(
        cfg,
        process=replace(cfg.process, process_mode=ProcessMode.E6, analysis_buffer=0.2, positive_source=True, sensor_profile="Custom"),
    )

    ControlsPanel._reset_process_fields(panel, ("analysis_buffer",))

    new_cfg = panel.controller.apply_config.call_args[0][0]
    assert new_cfg.process.analysis_buffer == ProcessConfig().analysis_buffer
    assert new_cfg.process.positive_source is True
    assert new_cfg.process.sensor_profile == "Custom"


@pytest.mark.parametrize(
    ("fields", "changed", "measures_again"),
    [
        (("thin_correction",), {"thin_correction": 0.0}, True),
        (("thin_color",), {"thin_color": 0.0}, True),
        (("manual_dmin",), {"manual_dmin": (-1.0,) * 3}, True),
        (("thin_color",), {}, False),
        (("thin_color",), {"thin_color": 0.0, "lock_bounds": True}, False),
    ],
)
def test_a_reset_that_moves_the_meter_measures_the_frame_again(fields, changed, measures_again):
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = panel.controller.state.config
    measured = {"local_floors": (-2.0,) * 3, "local_ceils": (-1.0,) * 3, "thin_lift": (1.0, 1.0, -0.9, -1.0, -1.1, 1.0, 1.0, 1.0, 0.1, 1.0)}
    panel.controller.state.config = replace(cfg, process=replace(cfg.process, **measured, **changed))

    ControlsPanel._reset_process_fields(panel, fields)

    process = panel.controller.apply_config.call_args[0][0].process
    assert process.is_local_initialized is not measures_again
    assert (process.thin_lift is None) is measures_again


def test_reset_exposure_fields_turns_auto_off_for_a_slide():
    """Tone's reset restores Auto Density/Auto Grade to the mode's own default
    (auto_meter_for_mode), not ExposureConfig's flat one."""
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = panel.controller.state.config
    panel.controller.state.config = replace(
        cfg,
        process=replace(cfg.process, process_mode=ProcessMode.E6, positive_source=True),
        exposure=replace(cfg.exposure, auto_exposure=True, auto_normalize_contrast=True, density=1.4),
    )

    ControlsPanel._reset_exposure_fields(panel, ("auto_exposure", "auto_normalize_contrast", "density"))

    new_cfg = panel.controller.session.update_config.call_args[0][0]
    assert new_cfg.exposure.auto_exposure is False
    assert new_cfg.exposure.auto_normalize_contrast is False
    assert new_cfg.exposure.density == ExposureConfig().density


def test_reset_exposure_fields_turns_auto_on_for_a_negative_frame():
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = panel.controller.state.config
    panel.controller.state.config = replace(
        cfg,
        process=replace(cfg.process, positive_source=False),
        exposure=replace(cfg.exposure, auto_exposure=False, auto_normalize_contrast=False),
    )

    ControlsPanel._reset_exposure_fields(panel, ("auto_exposure", "auto_normalize_contrast"))

    new_cfg = panel.controller.session.update_config.call_args[0][0]
    assert new_cfg.exposure.auto_exposure is True
    assert new_cfg.exposure.auto_normalize_contrast is True


def test_sync_modified_dots_does_not_flag_a_positive_frames_own_auto_default():
    """A Positive frame with Auto Density/Grade correctly off is at its own default,
    not "modified" -- the Tone header's dot must not count it."""
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = DEFAULT_WORKSPACE_CONFIG
    panel.controller.state.config = replace(
        cfg,
        process=replace(cfg.process, process_mode=ProcessMode.E6, positive_source=True),
        exposure=replace(cfg.exposure, auto_exposure=False, auto_normalize_contrast=False),
    )
    panel.tone_section = MagicMock()

    ControlsPanel._sync_modified_dots(panel)

    panel.tone_section.set_modified.assert_called_once_with(0, False)


def test_sync_modified_dots_counts_film_mode_on_its_own_card():
    """Film Mode and Positive live on ProcessConfig with Normalization's own fields,
    so a badge that counts the whole config lights the wrong card."""
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = panel.controller.state.config
    panel.controller.state.config = replace(
        cfg,
        process=replace(cfg.process, process_mode=ProcessMode.E6, positive_source=True),
    )
    panel.film_section = MagicMock()
    panel.process_section = MagicMock()

    ControlsPanel._sync_modified_dots(panel)

    panel.film_section.set_modified.assert_called_once_with(2)
    panel.process_section.set_modified.assert_called_once_with(0)


@pytest.mark.parametrize("mode, offered", [(ProcessMode.C41, True), (ProcessMode.BW, True), (ProcessMode.E6, False)])
def test_an_older_tone_version_offers_the_tone_reset_without_counting_as_an_edit(mode, offered):
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = DEFAULT_WORKSPACE_CONFIG
    slide = {"auto_exposure": False, "auto_normalize_contrast": False} if mode == ProcessMode.E6 else {}
    panel.controller.state.config = replace(
        cfg,
        process=replace(cfg.process, process_mode=mode),
        exposure=replace(cfg.exposure, tone_version=1, cast_removal_strength=cast_removal_for_mode(mode, 0.5), **slide),
    )
    panel.tone_section = MagicMock()

    ControlsPanel._sync_modified_dots(panel)

    panel.tone_section.set_modified.assert_called_once_with(0, offered)


def test_tone_counts_nothing_once_a_baked_frame_is_back_on_auto():
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = DEFAULT_WORKSPACE_CONFIG
    baked = replace(cfg, exposure=replace(cfg.exposure, auto_exposure=False, auto_normalize_contrast=False, highlight_hold=0.32))
    panel.controller.state.config = replace(baked, exposure=replace(baked.exposure, auto_exposure=True, auto_normalize_contrast=True))
    panel.tone_section = MagicMock()

    ControlsPanel._sync_modified_dots(panel)

    panel.tone_section.set_modified.assert_called_once_with(0, False)


def test_sync_modified_dots_counts_the_points_on_tone():
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = DEFAULT_WORKSPACE_CONFIG
    panel.controller.state.config = replace(
        cfg,
        process=replace(cfg.process, white_point_offset=0.2, black_point_trim_red=0.1),
    )
    panel.tone_section = MagicMock()
    panel.process_section = MagicMock()

    ControlsPanel._sync_modified_dots(panel)

    panel.tone_section.set_modified.assert_called_once_with(2, False)
    panel.process_section.set_modified.assert_called_once_with(0)


def test_sync_modified_dots_leaves_the_scanning_setup_uncounted():
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = DEFAULT_WORKSPACE_CONFIG
    panel.controller.state.config = replace(
        cfg,
        process=replace(cfg.process, linear_raw=True, demosaic_preview=DemosaicMode.DHT),
    )
    panel.sensor_section = MagicMock()
    panel.demosaic_section = MagicMock()
    panel.process_section = MagicMock()

    ControlsPanel._sync_modified_dots(panel)

    panel.sensor_section.set_modified.assert_called_once_with(0)
    panel.demosaic_section.set_modified.assert_called_once_with(0)
    panel.process_section.set_modified.assert_called_once_with(0)


def _faded_panel() -> MagicMock:
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = DEFAULT_WORKSPACE_CONFIG
    panel.controller.state.config = replace(
        cfg, process=replace(cfg.process, fade_ratio_r=0.5, fade_ratio_g=0.6, fade_ratio_b=0.7, hue_trim=3.0)
    )
    return panel


def test_resetting_fade_restoration_restores_the_survivals_and_keeps_hue_trim():
    panel = _faded_panel()

    ControlsPanel._reset_process_fields(panel, _FADE_FIELDS)

    process = panel.controller.apply_config.call_args[0][0].process
    defaults = DEFAULT_WORKSPACE_CONFIG.process
    assert (process.fade_ratio_r, process.fade_ratio_g, process.fade_ratio_b) == (
        defaults.fade_ratio_r,
        defaults.fade_ratio_g,
        defaults.fade_ratio_b,
    )
    assert process.hue_trim == 3.0


def test_resetting_calibration_keeps_the_fade_survivals():
    panel = _faded_panel()

    ControlsPanel._reset_process_fields(panel, _SENSOR_FIELDS)

    process = panel.controller.apply_config.call_args[0][0].process
    assert (process.fade_ratio_r, process.fade_ratio_g, process.fade_ratio_b, process.hue_trim) == (0.5, 0.6, 0.7, 0.0)


def test_fade_restoration_has_its_own_scope_pair():
    panel = _panel_stub(locked_cards={"fade"})

    ControlsPanel._sync_scope_buttons(panel)

    assert _scope(panel.fade_section) == "frame"
    assert _scope(panel.sensor_section) == "roll"


def test_each_card_pushes_only_its_own_roll_card():
    panel = _panel_stub()

    ControlsPanel._on_scope_selected(panel, "fade", "roll")
    ControlsPanel._on_scope_selected(panel, "sensor", "roll")

    assert [c.args for c in panel.controller.set_card_scope.call_args_list] == [("fade", "roll"), ("sensor", "roll")]


def test_a_card_reset_leaves_the_scanning_setup_alone():
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = DEFAULT_WORKSPACE_CONFIG
    panel.controller.state.config = replace(
        cfg,
        process=replace(
            cfg.process,
            linear_raw=True,
            demosaic_preview=DemosaicMode.DHT,
            hue_trim=0.3,
            highlight_reconstruction=True,
        ),
    )

    ControlsPanel._reset_process_fields(panel, _SENSOR_FIELDS)
    after_calibration = panel.controller.apply_config.call_args[0][0].process
    ControlsPanel._reset_process_fields(panel, _DEMOSAIC_FIELDS)
    after_demosaic = panel.controller.apply_config.call_args[0][0].process

    for process in (after_calibration, after_demosaic):
        assert process.linear_raw is True
        assert process.demosaic_preview == DemosaicMode.DHT
    assert after_calibration.hue_trim == DEFAULT_WORKSPACE_CONFIG.process.hue_trim
    assert after_demosaic.highlight_reconstruction == DEFAULT_WORKSPACE_CONFIG.process.highlight_reconstruction


def test_reset_tone_fields_clears_the_print_controls_and_the_points_in_one_step():
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = DEFAULT_WORKSPACE_CONFIG
    panel.controller.state.config = replace(
        cfg,
        exposure=replace(cfg.exposure, density=cfg.exposure.density + 0.3, wb_cyan=0.2, tone_version=1),
        process=replace(cfg.process, white_point_offset=0.2, black_point_trim_red=0.1, analysis_buffer=0.2),
    )
    panel._card_off_config = lambda key: ControlsPanel._card_off_config(panel, key)

    ControlsPanel._reset_tone_fields(panel)

    panel.controller.session.update_config.assert_called_once()
    reset = panel.controller.session.update_config.call_args.args[0]
    assert reset.exposure == replace(cfg.exposure, wb_cyan=0.2)
    assert reset.process == replace(cfg.process, analysis_buffer=0.2)


def test_reset_film_fields_routes_through_the_controls_own_setters():
    """Positive rewrites the auto-meter defaults and Film Mode rewrites Cast Removal,
    so a plain field reset would leave both behind."""
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = panel.controller.state.config
    panel.controller.state.config = replace(
        cfg,
        process=replace(cfg.process, process_mode=ProcessMode.E6, positive_source=True),
    )

    ControlsPanel._reset_film_fields(panel)

    panel.controller.set_positive_source.assert_called_once_with(False)
    panel.controller.set_process_mode.assert_called_once_with(ProcessConfig().process_mode)


def test_the_crop_card_reset_clears_the_crop_through_the_controller_with_its_settings():
    panel = MagicMock()

    ControlsPanel._reset_crop_card(panel)

    settings = panel.controller.reset_crop.call_args.kwargs
    assert (settings["autocrop_ratio"], settings["autocrop_offset"]) == ("Free", 0)
    assert set(settings) == {
        "autocrop_mode",
        "autocrop_offset",
        "autocrop_rebate_trim",
        "autocrop_ratio",
        "autocrop_square",
        "autocrop_orient",
    }


def test_the_geometry_reset_keeps_the_crop():
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = panel.controller.state.config
    geometry = replace(cfg.geometry, rotation=1, crop_rect=(0.1, 0.1, 0.9, 0.9), crop_from_auto=True, autocrop_ratio="4:3")
    panel.controller.state.config = replace(cfg, geometry=geometry)
    panel.controller.keep_crop_on_photo.side_effect = lambda turned: turned

    ControlsPanel._reset_geometry_fields(panel)

    geo = panel.controller.apply_config.call_args.args[0].geometry
    assert geo.rotation == 0
    assert (geo.crop_rect, geo.crop_from_auto, geo.autocrop_ratio) == ((0.1, 0.1, 0.9, 0.9), True, "4:3")


def test_reset_film_fields_does_nothing_at_the_defaults():
    panel = MagicMock()
    panel.controller.state = AppState()

    ControlsPanel._reset_film_fields(panel)

    panel.controller.set_positive_source.assert_not_called()
    panel.controller.set_process_mode.assert_not_called()


def test_sync_scope_buttons_offers_reset_to_roll_where_the_controller_finds_one():
    panel = _panel_stub(locked_cards=("process",))
    panel.controller.roll_revert_cards.side_effect = lambda keys: {"process", "lens"} & set(keys)

    ControlsPanel._sync_scope_buttons(panel)

    panel.process_section.set_roll_revert.assert_called_with(True)
    panel.optics_section.set_roll_revert.assert_called_with(True)
    panel.film_section.set_roll_revert.assert_called_with(False)


def test_the_calibration_reset_clears_the_unmix_matrices():
    """A profile reset alone leaves the matrix it loaded, and the unmix runs on."""
    panel = MagicMock()
    panel.controller.state = AppState()
    cfg = DEFAULT_WORKSPACE_CONFIG
    panel.controller.state.config = replace(
        cfg,
        process=replace(
            cfg.process,
            sensor_profile="custom",
            sensor_matrix=(1.0, -0.1, 0.0, -0.1, 1.0, -0.1, 0.0, -0.1, 1.0),
            crosstalk_matrix=(1.0, -0.05, 0.0, -0.2, 1.0, -0.05, 0.0, -0.1, 1.0),
            crosstalk_process=ProcessMode.E6,
        ),
    )

    ControlsPanel._reset_process_fields(panel, _SENSOR_FIELDS)

    after = panel.controller.apply_config.call_args[0][0].process
    for field in ("sensor_profile", "sensor_matrix", "crosstalk_matrix", "crosstalk_process"):
        assert getattr(after, field) == getattr(DEFAULT_WORKSPACE_CONFIG.process, field), field


def test_the_metering_header_follows_the_print_histogram():
    import numpy as np

    from negpy.desktop.view.sidebar.controls_panel import ControlsPanel

    panel = MagicMock()
    panel._last_histogram_buf = None
    bins = np.zeros((4, 256))
    panel.controller.state.last_metrics = {"histogram_raw": bins}

    ControlsPanel._update_histogram(panel)

    panel.metering_histogram.update_data.assert_called_once_with(bins)


def _card_menu(monkeypatch, key: str):
    from types import SimpleNamespace

    from PyQt6.QtCore import QPoint

    from negpy.desktop.view.sidebar import controls_panel as cp

    actions = []

    class FakeAction:
        def __init__(self, text):
            self.text, self.enabled, self.slot = text, True, None
            self.triggered = SimpleNamespace(connect=lambda fn: setattr(self, "slot", fn))

        def setToolTip(self, _tip):
            pass

        def setEnabled(self, enabled):
            self.enabled = enabled

    class FakeMenu:
        def __init__(self, *_a):
            pass

        def setToolTipsVisible(self, _on):
            pass

        def addAction(self, text):
            actions.append(FakeAction(text))
            return actions[-1]

        def exec(self, *_a):
            pass

    monkeypatch.setattr(cp, "QMenu", FakeMenu)
    panel = SimpleNamespace(_roll_sections=lambda: (("optics", None), ("demosaic", None)), controller=MagicMock())
    panel.controller.can_undo_batch.return_value = False
    cp.ControlsPanel._show_card_menu(panel, key, SimpleNamespace(toggle_button=MagicMock()), QPoint())
    return panel, actions


def test_a_card_menu_offers_the_batch_undo(monkeypatch):
    panel, actions = _card_menu(monkeypatch, "optics")
    assert [a.text for a in actions] == ["Copy Card Settings", "Undo Change to Several Frames"]
    panel.controller.can_undo_batch.assert_called_once_with()
    assert not actions[1].enabled


def test_a_roll_card_menu_copies_that_card(monkeypatch):
    from negpy.desktop.settings_catalog import roll_card_rows

    panel, actions = _card_menu(monkeypatch, "demosaic")
    assert actions[0].enabled
    actions[0].slot()
    panel.controller.session.copy_card_settings.assert_called_once_with(roll_card_rows("demosaic"), whole_card=True)


def test_a_frame_card_menu_copies_that_card(monkeypatch):
    from negpy.desktop.settings_catalog import frame_card_rows

    panel, actions = _card_menu(monkeypatch, "lab")
    assert [a.text for a in actions] == ["Copy Card Settings", "Apply to Frames…", "Undo Change to Several Frames"]
    actions[0].slot()
    panel.controller.session.copy_card_settings.assert_called_once_with(frame_card_rows("lab"), whole_card=False)


def test_the_crop_card_copies_a_crop_with_its_auto_crop():
    """A rect copied without its Auto Crop reads as the other kind on the target frame."""
    from negpy.desktop.settings_catalog import frame_card_rows

    fields = {f for row in frame_card_rows("autocrop") for f in row.fields}
    assert {"crop_rect", "crop_detect_key", "crop_from_auto", "autocrop_ratio", "autocrop_mode"} <= fields
    assert not fields & {f for row in frame_card_rows("geometry") for f in row.fields}


def test_a_roll_card_reset_settles_its_lock():
    panel = MagicMock()
    panel.controller.state.config = DEFAULT_WORKSPACE_CONFIG

    ControlsPanel._reset_process_fields(panel, ("analysis_buffer",), ("process",))

    panel.controller.sync_roll_card_locks.assert_called_once_with(("process",), DEFAULT_WORKSPACE_CONFIG)
