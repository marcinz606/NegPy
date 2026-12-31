"""New Roll: the plan, what the roll takes from it, and the frames that start from it."""

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from negpy.desktop import new_roll
from negpy.desktop.new_roll import NewRollPlan, NewRollSettings
from negpy.desktop.session import DesktopSessionManager
from negpy.domain.models import WorkspaceConfig
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.system.config import APP_CONFIG
from negpy.services.assets import rolls
from negpy.services.assets import scan_setup as scan_setups
from negpy.services.assets.presets import Presets


@pytest.fixture
def repo(tmp_path):
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    return repo


@pytest.fixture
def session(repo, qapp):
    return DesktopSessionManager(repo)


def _asset(folder, name="a.tif", **extra) -> dict:
    return {"name": name, "path": os.path.join(folder, name), "hash": f"hash-{name}", **extra}


def _start(session, folder, settings, light="white", once=None) -> str:
    new_roll.save_plan(session.repo, NewRollPlan(settings, once or {}))
    roll_id = new_roll.open_scan_roll(session.repo, folder, light)
    session.state.active_roll_id = roll_id
    return roll_id


def test_settings_read_back_and_a_bad_value_takes_the_default(repo):
    settings = NewRollSettings(film="slide", rotation=3, metadata={"camera_make": "Olympus"})
    new_roll.save_settings(repo, settings)
    assert new_roll.load_settings(repo, WorkspaceConfig).metadata == {"camera_make": "Olympus"}
    assert NewRollSettings.from_dict({"film": "x", "rotation": "y", "crop_ratio": "?", "later": 1}) == NewRollSettings()


def test_the_first_window_reads_the_carried_settings(repo):
    base = WorkspaceConfig()
    carried = replace(
        base,
        process=replace(base.process, process_mode=ProcessMode.BW),
        geometry=replace(base.geometry, flip_horizontal=True),
    )
    settings = new_roll.load_settings(repo, lambda: carried)
    assert (settings.film, settings.flip_horizontal) == ("bw", True)


def test_the_date_and_place_are_not_remembered(repo):
    new_roll.save_plan(repo, NewRollPlan(NewRollSettings(), {"capture_date": "2026-05-01"}))
    assert new_roll.load_plan(repo).once == {"capture_date": "2026-05-01"}
    assert "once" not in repo.get_global_setting(new_roll.SETTINGS_KEY)


def test_only_the_scan_that_creates_a_roll_takes_the_plan(repo, tmp_path):
    old = rolls.recognize_folder(repo, str(tmp_path / "Old"))
    new_roll.save_plan(repo, NewRollPlan(NewRollSettings(film="bw", half_frame=True)))

    assert new_roll.open_scan_roll(repo, str(tmp_path / "Old"), "white") == old
    assert new_roll.started_plan(repo, old) is None and new_roll.load_plan(repo) is not None

    started = new_roll.open_scan_roll(repo, str(tmp_path / "New"), "white")
    assert new_roll.started_plan(repo, started).settings.film == "bw"
    assert repo.get_global_setting(new_roll.HALF_FRAME_MODE_BY_ROLL_KEY) == {started: True}
    assert new_roll.load_plan(repo) is None


def test_a_name_is_taken_by_a_roll_or_by_files_but_not_by_an_empty_folder(repo, tmp_path):
    (tmp_path / "Empty").mkdir()
    (tmp_path / "Full").mkdir()
    (tmp_path / "Full" / "a.tif").touch()
    rolls.recognize_folder(repo, str(tmp_path / "Gone"))
    taken = {n: new_roll.name_taken(repo, str(tmp_path), n) for n in ("Empty", "Full", "Gone", "Free")}
    assert taken == {"Empty": False, "Full": True, "Gone": True, "Free": False}


def test_a_new_frame_starts_with_the_film_orientation_crop_and_metadata(session, tmp_path):
    folder = str(tmp_path / "Roll001")
    settings = NewRollSettings(
        film="bw", rotation=1, flip_vertical=True, auto_crop=True, crop_ratio="3:2", metadata={"camera_make": "Olympus"}
    )
    _start(session, folder, settings, once={"location_city": "Oslo"})

    config = session.config_for_asset(_asset(folder))

    assert config.process.process_mode == ProcessMode.BW
    geometry = config.geometry
    assert (geometry.rotation, geometry.flip_vertical, geometry.crop_from_auto, geometry.autocrop_ratio.value) == (1, True, True, "3:2")
    assert (config.metadata.camera_make, config.metadata.location_city) == ("Olympus", "Oslo")


@pytest.mark.parametrize("upright, rotation", [(None, 1), (2, 2)])
def test_auto_orient_wins_over_the_rolls_rotation_only_where_it_is_sure(session, tmp_path, upright, rotation):
    folder = str(tmp_path / "Roll001")
    _start(session, folder, NewRollSettings(rotation=1))
    assert session.config_for_asset(_asset(folder, upright=upright)).geometry.rotation == rotation


def test_the_film_stock_never_changes_the_film(session, tmp_path):
    folder = str(tmp_path / "Roll001")
    stock = {"film": "Ilford HP5 Plus", "film_color_type": "bw"}
    _start(session, folder, NewRollSettings(film="slide", metadata=stock))
    config = session.config_for_asset(_asset(folder))
    assert (config.process.process_mode, config.process.slide_bw) == (ProcessMode.E6, False)
    assert config.metadata.film == "Ilford HP5 Plus"


@pytest.mark.parametrize("capture", ["blend", "single"])
def test_the_chosen_film_wins_over_the_capture_mode(session, tmp_path, capture):
    folder = str(tmp_path / "Roll001")
    _start(session, folder, NewRollSettings(film="bw"), light="narrowband")
    config = session.config_for_asset(_asset(folder, capture=capture))
    assert config.process.process_mode == ProcessMode.BW
    assert config.process.linear_raw


def test_same_as_last_edit_carries_the_look_and_defaults_drops_it(session, tmp_path):
    base = WorkspaceConfig()
    session._persist_sticky_settings(replace(base, lab=replace(base.lab, saturation=1.4)))
    assert session.carried_config().lab.saturation == 1.4
    _start(session, str(tmp_path / "A"), NewRollSettings(look="last"))
    assert session.config_for_asset(_asset(str(tmp_path / "A"))).lab.saturation == 1.4
    _start(session, str(tmp_path / "B"), NewRollSettings(look="defaults"))
    assert session.config_for_asset(_asset(str(tmp_path / "B"))).lab.saturation == base.lab.saturation


def test_an_edit_preset_sets_the_look_but_not_the_film_metadata_or_crop(session, tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path / "presets"))
    data = {"saturation": 1.4, "process_mode": ProcessMode.E6.value, "camera_make": "Leica", "crop_from_auto": True, "rotation": 2}
    Presets.save_preset("Portra", data)
    folder = str(tmp_path / "Roll001")
    _start(session, folder, NewRollSettings(film="bw", look="preset", edit_preset="Portra"))
    config = session.config_for_asset(_asset(folder))
    assert config.lab.saturation == 1.4
    assert config.process.process_mode == ProcessMode.BW
    assert (config.metadata.camera_make, config.geometry.crop_from_auto, config.geometry.rotation) == ("", False, 0)


def test_reset_returns_a_frame_to_what_its_roll_started_with(session, tmp_path):
    folder = str(tmp_path / "Roll001")
    _start(session, folder, NewRollSettings(film="bw", rotation=1))
    asset = _asset(folder)
    config = session._reset_frame(asset)
    assert (config.process.process_mode, config.geometry.rotation) == (ProcessMode.BW, 1)


def test_defaults_take_the_print_stock_of_the_light():
    settings = NewRollSettings(look="defaults")
    white, narrow = (new_roll.look_seed(settings, light)["paper_profile"] for light in (scan_setups.WHITE, scan_setups.NARROWBAND))
    assert white != narrow


def test_a_changed_plan_clears_metadata_the_roll_held(repo, tmp_path):
    new_roll.save_plan(repo, NewRollPlan(NewRollSettings(metadata={"camera_make": "Leica"})))
    roll_id = new_roll.open_scan_roll(repo, str(tmp_path / "A"), "white")
    new_roll.write_to_roll(repo, roll_id, NewRollPlan(NewRollSettings()), "white")
    assert rolls.roll_defaults(repo, roll_id)["camera_make"] == ""


# ── the window ──────────────────────────────────────────────────────────


def _dialog(repo, folder, plan=None, **kw):
    from negpy.desktop.view.widgets.new_roll_dialog import NewRollDialog
    from negpy.features.metadata.gear_models import FilmColorType, FilmStock, GearLibrary

    stock = FilmStock(id="hp5", manufacturer="Ilford", stock_name="HP5 Plus", iso=400, color_type=FilmColorType.BW_NEGATIVE)
    gear = GearLibrary(film_stocks=[stock])
    return NewRollDialog(None, plan or NewRollPlan(NewRollSettings()), gear, folder=folder, name=kw.pop("name", "Roll001"), repo=repo, **kw)


def test_the_window_gives_back_the_plan_it_shows(qapp, repo, tmp_path):
    settings = NewRollSettings(
        film="slide", source="scanner", light="narrowband", half_frame=True, rotation=3, flip_horizontal=True,
        auto_crop=True, square_first=True, crop_ratio="3:2", look="defaults", metadata={"developer": "Rodinal"},
    )  # fmt: skip
    plan = NewRollPlan(settings, {"location_city": "Oslo"})
    assert _dialog(repo, str(tmp_path), plan).plan() == plan


def test_a_film_stock_leaves_film_alone_in_the_window(qapp, repo, tmp_path):
    dlg = _dialog(repo, str(tmp_path))
    dlg.film_stock_combo.selection_changed.emit("hp5")
    assert dlg.film_btn.currentData() == "color"


def test_start_waits_for_a_real_folder_and_a_free_name(qapp, repo, tmp_path):
    (tmp_path / "Roll001").mkdir()
    (tmp_path / "Roll001" / "a.tif").touch()
    dlg = _dialog(repo, str(tmp_path))
    assert not dlg.start_btn.isEnabled()
    dlg.next_name_btn.click()
    assert (dlg.roll_name(), dlg.start_btn.isEnabled()) == ("Roll002", True)
    dlg.folder_edit.setText(str(tmp_path / "missing"))
    assert not dlg.start_btn.isEnabled()


def test_a_missing_edit_preset_is_named_and_replaced(qapp, repo, tmp_path):
    dlg = _dialog(repo, str(tmp_path), NewRollPlan(NewRollSettings(look="preset", edit_preset="Gone")))
    assert "Gone" in dlg.look_hint.text() and not dlg.look_hint.isHidden()
    assert dlg.plan().settings.look == "last"


def test_the_light_shows_only_where_nothing_else_tells_it(qapp, repo, tmp_path):
    dlg = _dialog(repo, str(tmp_path))
    assert not dlg.light_row.isHidden()
    dlg.film_btn.setCurrentIndex(dlg.film_btn.findData("bw"))
    assert dlg.light_row.isHidden()
    assert _dialog(repo, str(tmp_path), scanlight=True).light_row.isHidden()


def test_the_next_steps_follow_the_scanner(qapp, repo, tmp_path):
    dlg = _dialog(repo, str(tmp_path))
    camera = dlg.next_steps.text()
    dlg.source_btn.setCurrentIndex(dlg.source_btn.findData("scanner"))
    assert dlg.next_steps.text() != camera
    assert _dialog(repo, str(tmp_path), scanlight=True).next_steps.text() != camera


def test_a_roll_preset_holds_the_choices_without_the_date(qapp, repo, tmp_path, monkeypatch):
    from negpy.desktop.view.widgets import new_roll_dialog

    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path / "presets"))
    monkeypatch.setattr(new_roll_dialog, "QInputDialog", SimpleNamespace(getText=lambda *a, **k: ("Mine", True)))
    dlg = _dialog(repo, str(tmp_path), NewRollPlan(NewRollSettings(film="bw", rotation=1), {"location_city": "Oslo"}))
    dlg.save_preset_btn.click()
    assert "Oslo" not in str(new_roll_dialog.RollPresets.load_preset("Mine"))

    other = _dialog(repo, str(tmp_path), NewRollPlan(NewRollSettings(), {"location_city": "Bergen"}))
    other.preset_combo.setCurrentIndex(other.preset_combo.findData("Mine"))
    plan = other.plan()
    assert (plan.settings.film, plan.settings.rotation, plan.settings.roll_preset) == ("bw", 1, "Mine")
    assert plan.once == {"location_city": "Bergen"}


def test_a_started_roll_keeps_its_name_folder_and_scanner(qapp, repo, tmp_path):
    dlg = _dialog(repo, str(tmp_path), started=True)
    fixed = (dlg.name_edit, dlg.folder_edit, dlg.source_btn, dlg.half_frame_btn)
    assert not any(w.isEnabled() for w in fixed) and dlg.start_btn.isEnabled()


# ── the Output card ─────────────────────────────────────────────────────


def _output(repo, folder, name="Roll001"):
    from negpy.desktop.view.sidebar.scan_output import ScanOutputPanel

    panel = ScanOutputPanel(repo)
    panel.start_roll(folder, name)
    return panel


def test_start_roll_fills_the_output_card(qapp, repo, tmp_path):
    panel = _output(repo, str(tmp_path), "Roll004")
    assert panel.as_roll()
    assert panel.target_folder() == str(tmp_path / "Roll004")


def test_the_plan_line_follows_the_plan_to_its_roll(qapp, repo, tmp_path):
    panel = _output(repo, str(tmp_path))
    assert panel.plan_row.isHidden()
    new_roll.save_plan(repo, NewRollPlan(NewRollSettings(film="bw")))
    panel.sync_plan()
    assert not panel.plan_row.isHidden() and not panel.plan_drop_btn.isHidden()
    assert panel.started_roll() is None

    roll_id = new_roll.open_scan_roll(repo, str(tmp_path / "Roll001"), "white")
    panel.sync_plan()
    assert panel.started_roll() == roll_id and panel.plan_drop_btn.isHidden()
    panel.roll_edit.setText("Roll002")
    panel.sync_plan()
    assert panel.plan_row.isHidden()


def test_the_offered_name_is_free_and_a_roll_folder_gives_a_sibling(qapp, repo, tmp_path):
    panel = _output(repo, str(tmp_path))
    assert panel.next_roll() == (str(tmp_path), "Roll001")
    rolls.recognize_folder(repo, str(tmp_path / "Roll001"))
    assert panel.next_roll() == (str(tmp_path), "Roll002")
    panel.folder_edit.setText(str(tmp_path / "Roll001"))
    panel.roll_edit.setText("")
    assert panel.next_roll() == (str(tmp_path), "Roll002")


def test_new_roll_waits_for_a_running_scan(qapp, repo, tmp_path):
    panel = _output(repo, str(tmp_path))
    panel.set_scanning(True)
    assert not panel.new_roll_window_btn.isEnabled()
    panel.set_scanning(False)
    assert panel.new_roll_window_btn.isEnabled()
