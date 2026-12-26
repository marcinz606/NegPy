"""Regression test for the capture→import seam (AppController._on_capture_finished).

A finished capture must set the `rgbscan_mode` global correctly — on for an R/G/B
triplet (so NegPy merges it), off for a single frame — and hand the paths to asset
discovery. This guards that seam against an upstream rename of `rgbscan_mode` /
`request_asset_discovery`: it fails in a fast unit test instead of only showing up
as a gray frame at a real hardware scan.

Calls the capture and load seams against a mock controller (no full AppController /
GPU needed), with an AppState standing in for session hydration.
"""

import os

import pytest
from dataclasses import replace
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.display.color_spaces import WORKING_COLOR_SPACE


def _run(paths, **req_kw):
    """Invoke _on_capture_finished on a mock controller with a fake capture request."""
    fields = {"white_mode": False, "rgb_mode": True, "white_process_mode": "auto", **req_kw}
    req = SimpleNamespace(**fields)
    controller = MagicMock()
    controller.state = AppState()
    controller._pending_capture_imports = {}
    controller._last_capture_req = req
    controller._discover_scanned = MethodType(AppController._discover_scanned, controller)
    controller._save_rgb_scan_mode = MethodType(AppController._save_rgb_scan_mode, controller)
    controller._RGB_SCAN_MODE_BY_ROLL_KEY = AppController._RGB_SCAN_MODE_BY_ROLL_KEY
    AppController._on_capture_finished(controller, paths)
    return controller


def _hydrate_and_load(controller, path, process_mode):
    """Model the session selection step, then enter the controller's public load seam."""
    controller.state.config = replace(
        controller.state.config,
        process=replace(controller.state.config.process, process_mode=process_mode),
    )
    controller.state.hq_preview = False
    controller.state.workspace_color_space = WORKING_COLOR_SPACE
    controller.state.current_file_path = path
    controller._prefetch_gen = 0
    controller._file_hash_for_path.return_value = None

    AppController.load_file(controller, path)
    return controller.preview_load_requested.emit.call_args.args[0]


def test_rgb_triplet_enables_merge_and_discovers():
    c = _run(["r.ARW", "g.ARW", "b.ARW"], rgb_mode=True, white_mode=False)
    c.session.repo.save_global_setting.assert_any_call("rgbscan_mode", True)  # triplet → merge ON
    # The capture knows its own triplet, so discovery is handed it rather than asked to
    # re-derive it from the pixels -- which can only ever refuse a frame it should keep.
    c.request_asset_discovery.assert_called_once_with(["r.ARW", "g.ARW", "b.ARW"], restore_triplets={"r.ARW": ["g.ARW", "b.ARW"]})
    assert c._pending_scanned_file == "r.ARW"  # red is primary → auto-selected after discovery


def test_rgb_triplet_import_defaults_to_c41_without_autodetect():
    c = _run(["r.ARW", "g.ARW", "b.ARW"], rgb_mode=True, white_mode=False)

    task = _hydrate_and_load(c, "r.ARW", ProcessMode.E6)

    assert c.state.config.process.process_mode == ProcessMode.C41
    assert task.detect_mode is False


def test_single_capture_rgb_frame_is_an_ordinary_c41_raw():
    c = _run(["frame.ARW"], rgb_mode=True, white_mode=False, single_capture=True)
    c.session.repo.save_global_setting.assert_any_call("rgbscan_mode", False)  # one file → no merge
    c.request_asset_discovery.assert_called_once_with(["frame.ARW"], restore_triplets=None)

    task = _hydrate_and_load(c, "frame.ARW", ProcessMode.E6)

    assert c.state.config.process.process_mode == ProcessMode.C41
    assert task.detect_mode is False


def test_normal_single_scan_leaves_merge_off():
    c = _run(["frame.ARW"], rgb_mode=False)
    c.session.repo.save_global_setting.assert_any_call("rgbscan_mode", False)  # single RAW → no merge
    c.request_asset_discovery.assert_called_once_with(["frame.ARW"], restore_triplets=None)


def test_white_slide_leaves_merge_off():
    c = _run(["slide.ARW"], rgb_mode=True, white_mode=True, white_process_mode="auto")
    c.session.repo.save_global_setting.assert_any_call("rgbscan_mode", False)  # one white exposure → no merge
    c.request_asset_discovery.assert_called_once_with(["slide.ARW"], restore_triplets=None)


def test_explicit_e6_applies_to_import_after_hydration_without_detection():
    c = _run(["slide.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.E6)

    # Capture completion must not mutate whichever asset happened to be open before import.
    assert c.state.config.process.process_mode == ProcessMode.C41

    task = _hydrate_and_load(c, "slide.ARW", ProcessMode.C41)

    assert c.state.config.process.process_mode == ProcessMode.E6
    assert task.detect_mode is False


def test_explicit_bw_applies_to_import_after_hydration_without_detection():
    c = _run(["mono.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.BW)

    assert c.state.config.process.process_mode == ProcessMode.C41

    task = _hydrate_and_load(c, "mono.ARW", ProcessMode.E6)

    assert c.state.config.process.process_mode == ProcessMode.BW
    assert task.detect_mode is False


def test_a_capture_sets_the_frames_decode_for_its_light():
    # A camera under white light wants the as-shot white balance; narrowband light decodes Linear RAW.
    c = _run(["slide.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.E6)
    _hydrate_and_load(c, "slide.ARW", ProcessMode.C41)
    assert c.state.config.process.linear_raw is False

    c = _run(["r.ARW", "g.ARW", "b.ARW"], rgb_mode=True, white_mode=False)
    _hydrate_and_load(c, "r.ARW", ProcessMode.C41)
    assert c.state.config.process.linear_raw is True


def test_a_capture_sets_the_frames_print_stock_by_the_setup_rule():
    # Narrowband light prints on Pakon, white light on neutral, only over a stock the Setup rule itself picks.
    c = _run(["r.ARW", "g.ARW", "b.ARW"], rgb_mode=True, white_mode=False)
    _hydrate_and_load(c, "r.ARW", ProcessMode.C41)
    assert c.state.config.exposure.paper_profile == "pakon"

    c = _run(["neg.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.C41)
    c.state.config = replace(c.state.config, exposure=replace(c.state.config.exposure, paper_profile="pakon"))
    _hydrate_and_load(c, "neg.ARW", ProcessMode.C41)
    assert c.state.config.exposure.paper_profile == "neutral"

    c = _run(["r.ARW", "g.ARW", "b.ARW"], rgb_mode=True, white_mode=False)
    c.state.config = replace(c.state.config, exposure=replace(c.state.config.exposure, paper_profile="ilford_mg"))
    _hydrate_and_load(c, "r.ARW", ProcessMode.C41)
    assert c.state.config.exposure.paper_profile == "ilford_mg"  # a hand-picked stock stays

    c = _run(["slide.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.E6)
    c.state.config = replace(c.state.config, exposure=replace(c.state.config.exposure, paper_profile="pakon"))
    _hydrate_and_load(c, "slide.ARW", ProcessMode.C41)
    assert c.state.config.exposure.paper_profile == "pakon"  # the rule covers color negatives only


def test_a_white_light_color_negative_imports_as_c41():
    c = _run(["neg.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.C41)
    task = _hydrate_and_load(c, "neg.ARW", ProcessMode.E6)
    assert c.state.config.process.process_mode == ProcessMode.C41
    assert task.detect_mode is False


def test_automatic_white_import_requests_detection_without_forcing_mode():
    c = _run(["auto.ARW"], rgb_mode=True, white_mode=True, white_process_mode="auto")

    task = _hydrate_and_load(c, "auto.ARW", ProcessMode.E6)

    assert c.state.config.process.process_mode == ProcessMode.E6
    assert task.detect_mode is True


def test_failed_discovery_discards_capture_intent():
    c = _run(["missing.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.E6)
    c._auto_open_after_discovery = False
    c._replace_after_discovery = False
    c._reselect_after_discovery = None
    c._active_discovery_keys = frozenset({os.path.normcase(os.path.abspath("missing.ARW"))})

    AppController._on_discovery_finished(c, [])

    assert c._pending_capture_imports == {}
    assert c._pending_scanned_file is None


def test_capture_intent_is_scoped_to_captured_primary_path():
    c = _run(["slide.ARW"], rgb_mode=True, white_mode=True, white_process_mode=ProcessMode.E6)

    unrelated_task = _hydrate_and_load(c, "other.ARW", ProcessMode.BW)

    assert c.state.config.process.process_mode == ProcessMode.BW
    assert unrelated_task.detect_mode is False
    assert len(c._pending_capture_imports) == 1

    captured_task = _hydrate_and_load(c, "slide.ARW", ProcessMode.C41)
    assert c.state.config.process.process_mode == ProcessMode.E6
    assert captured_task.detect_mode is False
    assert c._pending_capture_imports == {}


def test_empty_paths_is_a_noop():
    c = _run([])
    c.request_asset_discovery.assert_not_called()  # nothing captured → no discovery


def test_capture_stamps_roll_and_frame_on_import():
    c = _run(
        ["r.ARW", "g.ARW", "b.ARW"],
        rgb_mode=True,
        white_mode=False,
        roll_name="Summer24",
        frame_number=12,
    )
    pending = c._pending_capture_imports[os.path.normcase(os.path.abspath("r.ARW"))]
    assert pending.capture_roll == "Summer24"
    assert pending.capture_frame == 12

    _hydrate_and_load(c, "r.ARW", ProcessMode.E6)

    assert c.state.config.metadata.capture_roll == "Summer24"
    assert c.state.config.metadata.capture_frame == 12


def test_normal_scan_stamps_roll_without_process_override():
    c = _run(["frame.ARW"], rgb_mode=False, roll_name="Roll001", frame_number=3)
    pending = c._pending_capture_imports[os.path.normcase(os.path.abspath("frame.ARW"))]
    assert pending.process_mode is None
    assert pending.capture_roll == "Roll001"
    assert pending.capture_frame == 3

    _hydrate_and_load(c, "frame.ARW", ProcessMode.C41)

    assert c.state.config.process.process_mode == ProcessMode.C41
    assert c.state.config.metadata.capture_roll == "Roll001"
    assert c.state.config.metadata.capture_frame == 3


def test_single_capture_frame_outside_a_roll_takes_the_sensor_profile_itself(monkeypatch):
    import negpy.desktop.controller as controller_module

    unmix = [1.0, -0.1, 0.0, -0.1, 1.0, -0.3, 0.0, -0.3, 1.0]
    monkeypatch.setattr(controller_module.SensorProfiles, "get_matrix", staticmethod(lambda _name: unmix))
    c = _run(["frame.ARW"], rgb_mode=True, white_mode=False, single_capture=True, sensor_profile="Portra")

    _hydrate_and_load(c, "frame.ARW", ProcessMode.C41)

    process = c.state.config.process
    assert (process.sensor_profile, process.sensor_matrix, process.linear_raw) == ("Portra", tuple(unmix), True)


def test_an_infrared_shot_alone_keeps_the_rolls_modes_and_import_settings(tmp_path):
    path = str(tmp_path / "Roll001_Frame001_IR.ARW")

    controller = _run([path], channels=(), infrared=True, as_roll=False)

    controller.request_asset_discovery.assert_called_once_with([path], restore_triplets=None)
    assert not controller.session.repo.save_global_setting.called  # Trichrome Mode untouched
    assert controller._pending_capture_imports == {}


def test_a_manual_rgb_channel_imports_as_c41_and_leaves_the_roll_mode_alone(tmp_path):
    path = str(tmp_path / "Roll001_Frame001_R.ARW")
    open(path, "wb").close()

    c = _run([path], channels=("R",), manual_rgb=True, as_roll=False)

    c.request_asset_discovery.assert_called_once_with([path], restore_triplets=None)
    pending = c._pending_capture_imports[os.path.normcase(os.path.abspath(path))]
    assert pending.process_mode == ProcessMode.C41
    assert not c.session.repo.save_global_setting.called  # no turntable: one channel is not a frame yet


def test_the_last_manual_rgb_channel_joins_the_trio_and_turns_merge_on(tmp_path):
    paths = [str(tmp_path / f"Roll001_Frame001_{letter}.ARW") for letter in ("R", "G", "B")]
    for p in paths:
        open(p, "wb").close()

    c = _run([paths[2]], channels=("B",), manual_rgb=True, as_roll=False)

    c.session.repo.save_global_setting.assert_any_call("rgbscan_mode", True)
    c.request_asset_discovery.assert_called_once_with(paths, restore_triplets={paths[0]: paths[1:]})
    pending = c._pending_capture_imports[os.path.normcase(os.path.abspath(paths[0]))]
    assert pending.process_mode == ProcessMode.C41


def test_a_re_shot_channel_re_enters_discovery_with_its_siblings_as_one_triplet(tmp_path):
    paths = [str(tmp_path / f"Roll001_Frame001_{letter}.ARW") for letter in ("R", "G", "B")]
    for p in paths:
        open(p, "wb").close()

    controller = _run([paths[1]], channels=("G",), as_roll=False)

    controller.request_asset_discovery.assert_called_once_with(paths, restore_triplets={paths[0]: paths[1:]})
    assert controller._pending_scanned_file == paths[0]


def test_an_infrared_exposure_rides_beside_the_triplet(tmp_path):
    paths = [str(tmp_path / f"Roll001_Frame001_{letter}.ARW") for letter in ("R", "G", "B", "IR")]

    controller = _run(paths, as_roll=False)

    controller.request_asset_discovery.assert_called_once_with(paths, restore_triplets={paths[0]: [paths[1], paths[2]]})
    assert controller._pending_scanned_file == paths[0]
    assert os.path.normcase(os.path.abspath(paths[0])) in controller._pending_capture_imports


@pytest.mark.parametrize(
    "req_kw,mode",
    [({"blend_capture": True}, "blend"), ({"single_capture": True}, "single"), ({}, None)],
)
def test_a_blend_or_single_capture_records_its_mode_for_the_film_strip(monkeypatch, req_kw, mode):
    import negpy.desktop.controller as controller_module

    recorded = []
    monkeypatch.setattr(controller_module, "record_capture_mode", lambda _repo, path, m: recorded.append((path, m)))
    paths = ["frame.ARW"] if mode else ["r.ARW", "g.ARW", "b.ARW"]
    _run(paths, rgb_mode=True, white_mode=False, **req_kw)
    assert recorded == ([("frame.ARW", mode)] if mode else [])
