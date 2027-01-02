from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

from negpy.desktop.controller import AppController
from negpy.services.assets import rolls
from negpy.services.assets.capture_facts import capture_facts, scan_film
from negpy.desktop.session import AppState
from negpy.services.assets.rolls import folder_roll_id_for_path, recognize_folder, roll_defaults, roll_for_id, saved_rolls

from negpy.services.assets import scan_setup as scan_setups


def _controller(as_roll=False, capture_req=None):
    store: dict = {}
    c = MagicMock()
    c.state = AppState()
    c.session.repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
    c.session.repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)
    c._pending_scanned_file = None
    c._pending_capture_imports = {}
    c._scan_as_roll = as_roll
    c._scan_roll_name = ""
    c._scan_film = ("", None)
    c._record_scan_facts = MethodType(AppController._record_scan_facts, c)
    c._batch_frame_selected = False
    c._last_capture_req = capture_req
    c._discover_scanned = MethodType(AppController._discover_scanned, c)
    c._save_rgb_scan_mode = MethodType(AppController._save_rgb_scan_mode, c)
    c._set_roll_sensor_profile = MethodType(AppController._set_roll_sensor_profile, c)
    c._set_roll_cards = MethodType(AppController._set_roll_cards, c)
    c._card_values = AppController._card_values
    c.session.pending_scan_setups = {}
    c._name_scan_setups = MethodType(AppController._name_scan_setups, c)
    c._scanner_setup = MethodType(AppController._scanner_setup, c)
    c._RGB_SCAN_MODE_BY_ROLL_KEY = AppController._RGB_SCAN_MODE_BY_ROLL_KEY
    c._store = store
    return c


def test_first_scan_opens_its_folder_as_a_roll_before_discovery():
    c = _controller(as_roll=True)

    AppController._on_scan_frame_done(c, 1, "/out/Roll001/a.tif")

    roll_id = folder_roll_id_for_path(c.session.repo, "/out/Roll001")
    assert roll_id is not None and c.state.active_roll_id == roll_id
    c._announce_roll_modes.assert_called_once_with(roll_id)
    c.library_cleared.emit.assert_called_once()
    c.request_asset_discovery.assert_called_once_with(
        ["/out/Roll001"], auto_open=True, replace_existing=True, reselect_path="/out/Roll001/a.tif", restore_triplets=None
    )
    assert c._pending_scanned_file is None


def test_later_batch_frames_load_without_taking_the_selection():
    c = _controller(as_roll=True)
    AppController._on_scan_frame_done(c, 1, "/out/Roll001/a.tif")
    c.request_asset_discovery.reset_mock()

    AppController._on_scan_frame_done(c, 2, "/out/Roll001/b.tif")

    c.request_asset_discovery.assert_called_once_with(["/out/Roll001/b.tif"], restore_triplets=None)
    assert c._pending_scanned_file is None
    c.scan_frame_done.emit.assert_called_with(2, "/out/Roll001/b.tif")


def test_batch_end_loads_nothing_more():
    c = _controller(as_roll=True)
    AppController._on_scan_batch_finished(c, ["/out/Roll001/a.tif"])
    c.request_asset_discovery.assert_not_called()
    c.scan_batch_finished.emit.assert_called_once_with(["/out/Roll001/a.tif"])


def test_next_scan_into_the_open_roll_appends():
    c = _controller(as_roll=True)
    roll_id = recognize_folder(c.session.repo, "/out/Roll001")
    c.state.active_roll_id = roll_id

    AppController._on_scan_finished(c, "/out/Roll001/c.tif")

    assert c.state.active_roll_id == roll_id
    c.request_asset_discovery.assert_called_once_with(["/out/Roll001/c.tif"], restore_triplets=None)
    assert c._pending_scanned_file == "/out/Roll001/c.tif"


def test_a_new_roll_name_opens_a_separate_roll():
    c = _controller(as_roll=True)
    first = recognize_folder(c.session.repo, "/out/Roll001")
    c.state.active_roll_id = first

    AppController._on_scan_finished(c, "/out/Roll002/a.tif")

    assert c.state.active_roll_id not in (None, first)
    assert roll_for_id(c.session.repo, first)["extra_paths"] == []
    assert c.request_asset_discovery.call_args.kwargs["replace_existing"] is True


def test_scan_without_as_roll_creates_no_roll():
    c = _controller(as_roll=False)

    AppController._on_scan_finished(c, "/out/a.tif")

    assert saved_rolls(c.session.repo) == {}
    assert c.state.active_roll_id is None
    c.request_asset_discovery.assert_called_once_with(["/out/a.tif"], restore_triplets=None)


@pytest.mark.parametrize("kind", ["folder", "virtual"])
def test_a_separate_scan_closes_an_open_roll_it_is_not_in(kind):
    c = _controller(as_roll=False)
    repo = c.session.repo
    roll_id = recognize_folder(repo, "/film/Roll1") if kind == "folder" else rolls.create_virtual_roll(repo, "Picks", ["/out/old.tif"])
    c.state.active_roll_id = roll_id
    before = dict(roll_for_id(repo, roll_id))

    AppController._on_scan_frame_done(c, 1, "/out/a.tif")
    AppController._on_scan_frame_done(c, 2, "/out/b.tif")

    assert c.state.active_roll_id is None
    c._announce_roll_modes.assert_called_once_with(None)
    first, second = c.request_asset_discovery.call_args_list
    assert first.args == (["/out/a.tif"],)
    assert first.kwargs["replace_existing"] is True and first.kwargs["reselect_path"] == "/out/a.tif"
    assert second.args == (["/out/b.tif"],) and "replace_existing" not in second.kwargs
    assert saved_rolls(repo) == {roll_id: before}


@pytest.mark.parametrize("removed", [False, True])
def test_a_separate_scan_into_the_open_rolls_own_folder_keeps_it_open(removed):
    c = _controller(as_roll=False)
    roll_id = recognize_folder(c.session.repo, "/out")
    if removed:
        rolls.remove_members(c.session.repo, roll_id, ["/out/a.tif"], [])
    c.state.active_roll_id = roll_id

    AppController._on_scan_finished(c, "/out/a.tif")

    assert c.state.active_roll_id == roll_id
    c.request_asset_discovery.assert_called_once_with(["/out/a.tif"], restore_triplets=None)


def test_capture_triplet_reaches_the_roll_open():
    req = SimpleNamespace(white_mode=False, rgb_mode=True, white_process_mode="auto", roll_name="R1", frame_number=1, as_roll=True)
    c = _controller(capture_req=req)
    paths = ["/hot/R1/r.ARW", "/hot/R1/g.ARW", "/hot/R1/b.ARW"]

    AppController._on_capture_finished(c, paths)

    c.request_asset_discovery.assert_called_once_with(
        ["/hot/R1"],
        auto_open=True,
        replace_existing=True,
        reselect_path=paths[0],
        restore_triplets={paths[0]: paths[1:]},
    )


def test_start_scan_remembers_as_roll():
    c = _controller()
    c._batch_frame_selected = True
    params = SimpleNamespace(film_format="66")
    AppController.start_batch(c, SimpleNamespace(as_roll=True, roll_name="Roll007", film_type="positive", params=params))
    assert c._scan_as_roll is True and c._batch_frame_selected is False
    assert (c._scan_roll_name, c._scan_film) == ("Roll007", ("positive", "66"))
    AppController.start_scan(c, SimpleNamespace(as_roll=False, roll_name="", film_type="", params=SimpleNamespace(film_format=None)))
    assert c._scan_as_roll is False and c._scan_roll_name == ""
    assert c._scan_film == ("", None)


def test_a_scan_as_roll_gives_the_roll_its_film_mode(monkeypatch):
    from negpy.features.process.models import ProcessMode

    c = _controller(as_roll=True)
    c._scan_film = ("positive", "66")
    c._roll_baseline = MethodType(AppController._roll_baseline, c)
    monkeypatch.setattr(rolls, "recognize_folder", lambda repo, folder, name="": "roll1")
    written = {}
    monkeypatch.setattr(rolls, "roll_defaults", lambda repo, roll_id: {})
    monkeypatch.setattr(rolls, "set_roll_defaults", lambda repo, roll_id, **f: written.update(roll=roll_id, **f))

    AppController._record_scan_facts(c, "/out/Roll007/b.tif", 3)

    assert (written["roll"], written["process_mode"]) == ("roll1", ProcessMode.E6)
    assert scan_film(c.session.repo, "/out/Roll007/b.tif") == (ProcessMode.E6, "66")


def test_a_scan_into_an_existing_roll_keeps_its_film_card():
    from negpy.features.process.models import ProcessMode

    c = _controller(as_roll=True)
    c._roll_baseline = MethodType(AppController._roll_baseline, c)
    c._scan_film = ("negative", None)
    AppController._record_scan_facts(c, "/out/Roll007/a.tif", 1)
    roll_id = folder_roll_id_for_path(c.session.repo, "/out/Roll007")
    assert roll_id is not None
    assert roll_defaults(c.session.repo, roll_id)["process_mode"] == ProcessMode.C41

    rolls.set_roll_defaults(c.session.repo, roll_id, process_mode=ProcessMode.BW)
    AppController._record_scan_facts(c, "/out/Roll007/b.tif", 2)

    assert roll_defaults(c.session.repo, roll_id)["process_mode"] == ProcessMode.BW


def test_a_scan_into_an_existing_roll_without_a_film_card_adds_none():
    from negpy.features.process.models import ProcessMode

    c = _controller(as_roll=True)
    c._roll_baseline = MethodType(AppController._roll_baseline, c)
    c._scan_film = ("positive", None)
    roll_id = recognize_folder(c.session.repo, "/out/Roll007")

    AppController._record_scan_facts(c, "/out/Roll007/b.tif", 2)

    assert roll_defaults(c.session.repo, roll_id) == {}
    assert scan_film(c.session.repo, "/out/Roll007/b.tif") == (ProcessMode.E6, None)


def test_a_scan_outside_a_roll_leaves_the_roll_film_alone(monkeypatch):
    c = _controller(as_roll=False)
    c._scan_film = ("positive", None)
    monkeypatch.setattr(rolls, "set_roll_defaults", lambda *a, **k: pytest.fail("no roll card"))
    AppController._record_scan_facts(c, "/out/Roll007/b.tif", None)


def test_a_scan_outside_a_roll_records_its_roll_name():
    c = _controller(as_roll=False)
    c._scan_roll_name = "Roll007"

    AppController._on_scan_finished(c, "/out/Roll007/a.tif")

    assert capture_facts(c.session.repo, "/out/Roll007/a.tif") == ("Roll007", None)
    assert c._pending_capture_imports == {}


def test_a_scan_as_roll_frame_records_its_frame_number_and_no_roll_name():
    c = _controller(as_roll=True)
    c._scan_roll_name = "Roll007"

    AppController._on_scan_frame_done(c, 12, "/out/Roll007/b.tif")

    # The Library roll names it at export, so a rename of that roll still reaches it.
    assert capture_facts(c.session.repo, "/out/Roll007/b.tif") == ("", 12)


def test_a_single_scan_as_roll_records_nothing():
    c = _controller(as_roll=True)
    c._scan_roll_name = "Roll007"

    AppController._on_scan_finished(c, "/out/Roll007/c.tif")

    assert "capture_facts" not in c._store


def test_capture_records_trichrome_mode_on_the_roll_it_lands_in():
    req = SimpleNamespace(white_mode=False, rgb_mode=True, white_process_mode="auto", roll_name="R1", frame_number=1, as_roll=True)
    c = _controller(capture_req=req)
    c._store["rgbscan_mode_by_roll"] = {"other": False}

    AppController._on_capture_finished(c, ["/hot/R1/r.ARW", "/hot/R1/g.ARW", "/hot/R1/b.ARW"])

    roll_id = folder_roll_id_for_path(c.session.repo, "/hot/R1")
    assert c._store["rgbscan_mode_by_roll"] == {"other": False, roll_id: True}
    assert c._store["rgbscan_mode"] is True


def test_capture_without_as_roll_leaves_an_open_roll_in_another_folder_alone():
    req = SimpleNamespace(white_mode=False, rgb_mode=True, white_process_mode="auto", roll_name="R2", frame_number=1, as_roll=False)
    c = _controller(capture_req=req)
    open_roll = recognize_folder(c.session.repo, "/film/Roll1")
    c.state.active_roll_id = open_roll
    c._store["rgbscan_mode_by_roll"] = {open_roll: False}

    AppController._on_capture_finished(c, ["/hot/R2/r.ARW", "/hot/R2/g.ARW", "/hot/R2/b.ARW"])

    assert c._store["rgbscan_mode_by_roll"] == {open_roll: False}
    assert c._store["rgbscan_mode"] is True


def test_capture_without_as_roll_records_on_its_folders_own_roll():
    req = SimpleNamespace(white_mode=True, rgb_mode=False, white_process_mode="auto", roll_name="R1", frame_number=1, as_roll=False)
    c = _controller(capture_req=req)
    roll_id = recognize_folder(c.session.repo, "/hot/R1")
    c._store["rgbscan_mode_by_roll"] = {roll_id: True}

    AppController._on_capture_finished(c, ["/hot/R1/w.ARW"])

    assert c._store["rgbscan_mode_by_roll"] == {roll_id: False}


def _rgb_req(roll_name, **kw):
    return SimpleNamespace(
        white_mode=False, rgb_mode=True, white_process_mode="auto", roll_name=roll_name, frame_number=1, as_roll=True, **kw
    )


def test_single_capture_records_trichrome_mode_off_on_its_roll():
    c = _controller(capture_req=_rgb_req("R1", single_capture=True))

    AppController._on_capture_finished(c, ["/hot/R1/R1_Frame001.ARW"])

    roll_id = folder_roll_id_for_path(c.session.repo, "/hot/R1")
    assert c._store["rgbscan_mode_by_roll"] == {roll_id: False}
    assert c._store["rgbscan_mode"] is False
    assert c.request_asset_discovery.call_args.kwargs["restore_triplets"] is None


def test_triplet_and_single_capture_rolls_each_keep_their_own_trichrome_mode():
    c = _controller(capture_req=_rgb_req("Triplet"))
    AppController._on_capture_finished(c, ["/hot/Triplet/r.ARW", "/hot/Triplet/g.ARW", "/hot/Triplet/b.ARW"])
    c._last_capture_req = _rgb_req("Single", single_capture=True)
    AppController._on_capture_finished(c, ["/hot/Single/Single_Frame001.ARW"])

    triplet = folder_roll_id_for_path(c.session.repo, "/hot/Triplet")
    single = folder_roll_id_for_path(c.session.repo, "/hot/Single")
    assert c._store["rgbscan_mode_by_roll"] == {triplet: True, single: False}
    assert AppController.rgb_scan_mode_for_roll(c, triplet) is True
    assert AppController.rgb_scan_mode_for_roll(c, single) is False


_UNMIX = [1.0, -0.1, 0.0, -0.1, 1.0, -0.3, 0.0, -0.3, 1.0]


def _profiles(monkeypatch, **matrices):
    import negpy.desktop.controller as controller_module

    monkeypatch.setattr(controller_module.SensorProfiles, "get_matrix", staticmethod(lambda name: matrices.get(name)))


def test_single_capture_gives_its_roll_the_presets_sensor_profile(monkeypatch):
    _profiles(monkeypatch, Portra=_UNMIX)
    c = _controller(capture_req=_rgb_req("R1", single_capture=True, sensor_profile="Portra"))

    AppController._on_capture_finished(c, ["/hot/R1/R1_Frame001.ARW"])

    defaults = roll_defaults(c.session.repo, folder_roll_id_for_path(c.session.repo, "/hot/R1"))
    assert defaults["sensor_profile"] == "Portra" and tuple(defaults["sensor_matrix"]) == tuple(_UNMIX)
    # The unmix needs Linear RAW, which the frame's narrowband camera Setup gives it.
    assert "linear_raw" not in defaults
    assert list(c.session.pending_scan_setups.values()) == [scan_setups.rig("camera", "narrowband", scan_setups.ORIGIN_CAPTURE)]
    pending = next(iter(c._pending_capture_imports.values()))
    assert pending.sensor_profile == "Portra" and pending.sensor_matrix == tuple(_UNMIX)


def test_a_missing_sensor_profile_leaves_the_roll_alone(monkeypatch):
    _profiles(monkeypatch)
    c = _controller(capture_req=_rgb_req("R1", single_capture=True, sensor_profile="Gone"))

    AppController._on_capture_finished(c, ["/hot/R1/R1_Frame001.ARW"])

    assert "sensor_profile" not in roll_defaults(c.session.repo, folder_roll_id_for_path(c.session.repo, "/hot/R1"))
    assert next(iter(c._pending_capture_imports.values())).sensor_matrix is None


def test_a_triplet_capture_never_takes_a_sensor_profile(monkeypatch):
    _profiles(monkeypatch, Portra=_UNMIX)
    c = _controller(capture_req=_rgb_req("R1", sensor_profile="Portra"))

    AppController._on_capture_finished(c, ["/hot/R1/r.ARW", "/hot/R1/g.ARW", "/hot/R1/b.ARW"])

    assert "sensor_profile" not in roll_defaults(c.session.repo, folder_roll_id_for_path(c.session.repo, "/hot/R1"))


def test_a_blend_capture_gives_its_roll_the_blend_sensor_profile_and_no_triplet(monkeypatch):
    _profiles(monkeypatch, Rig=_UNMIX)
    c = _controller(capture_req=_rgb_req("R1", blend_capture=True, sensor_profile="Rig"))

    AppController._on_capture_finished(c, ["/hot/R1/R1_Frame001.ARW"])

    roll_id = folder_roll_id_for_path(c.session.repo, "/hot/R1")
    defaults = roll_defaults(c.session.repo, roll_id)
    assert defaults["sensor_profile"] == "Rig" and "linear_raw" not in defaults
    assert list(c.session.pending_scan_setups.values()) == [scan_setups.rig("camera", "narrowband", scan_setups.ORIGIN_CAPTURE)]
    assert c._store["rgbscan_mode_by_roll"] == {roll_id: False}
    assert c.request_asset_discovery.call_args.kwargs["restore_triplets"] is None


def test_a_film_scanner_scan_holds_its_setup_for_discovery():
    c = _controller()
    c._store["scan_setup"] = {"light": "narrowband"}

    AppController._on_scan_frame_done(c, 1, "/out/Roll001/a.tif")

    assert list(c.session.pending_scan_setups.values()) == [scan_setups.rig("scanner", "narrowband", scan_setups.ORIGIN_SCAN)]


def test_a_white_light_capture_holds_a_white_camera_setup():
    req = SimpleNamespace(white_mode=False, rgb_mode=False, white_process_mode="auto", roll_name="R1", frame_number=1, as_roll=True)
    c = _controller(capture_req=req)

    AppController._on_capture_finished(c, ["/hot/R1/R1_Frame001.ARW"])

    assert list(c.session.pending_scan_setups.values()) == [scan_setups.rig("camera", "white", scan_setups.ORIGIN_CAPTURE)]


def _captured(plan=None, light="white", **req_kw):
    from negpy.desktop import new_roll

    fields = {"white_mode": False, "rgb_mode": True, "white_process_mode": "auto", "roll_name": "R1", "frame_number": 1, "as_roll": True}
    c = _controller(capture_req=SimpleNamespace(**{**fields, **req_kw}))
    c._store["scan_setup"] = {"light": light}
    if plan is not None:
        new_roll.save_plan(c.session.repo, new_roll.NewRollPlan(plan))
    AppController._on_capture_finished(
        c, ["/hot/R1/r.ARW", "/hot/R1/g.ARW", "/hot/R1/b.ARW"] if req_kw.get("rgb_mode", True) else ["/hot/R1/a.ARW"]
    )
    return c, next(iter(c._pending_capture_imports.values()))


def test_a_new_roll_plan_decides_the_film_over_the_capture():
    from negpy.desktop.new_roll import NewRollSettings

    c, pending = _captured(NewRollSettings(film="bw"))
    assert (pending.process_mode, pending.detect_mode, pending.paper_profile) == (None, False, None)
    assert pending.linear_raw
    assert roll_defaults(c.session.repo, c.state.active_roll_id)["process_mode"] == "B&W Negative"
    assert c._store["new_roll_plan"] is None


def test_a_camera_without_a_scanlight_takes_the_default_light():
    assert _captured(rgb_mode=False, light="narrowband")[1].linear_raw
    assert not _captured(rgb_mode=False, light="white")[1].linear_raw


def test_a_film_scan_gives_the_plan_to_the_roll_it_creates():
    from negpy.desktop import new_roll

    c = _controller(as_roll=True)
    c._scan_film = ("mono", "")  # the scanner's own film type gives way to the plan
    new_roll.save_plan(c.session.repo, new_roll.NewRollPlan(new_roll.NewRollSettings(film="slide", half_frame=True)))
    AppController._on_scan_frame_done(c, 1, "/out/Roll001/a.tif")
    plan = new_roll.started_plan(c.session.repo, c.state.active_roll_id)
    assert plan.settings.film == "slide"
    assert roll_defaults(c.session.repo, c.state.active_roll_id)["process_mode"] == "Transparency"
    c.new_roll_changed.emit.assert_called_once()
