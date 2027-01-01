"""New Roll: the plan, what the roll takes from it, and the frames that start from it."""

import os
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from negpy.desktop import new_roll
from negpy.desktop.new_roll import NewRollPlan, NewRollSettings
from negpy.desktop.session import DesktopSessionManager
from negpy.desktop.settings_catalog import all_rows
from negpy.desktop.sticky import save_sticky_rows
from negpy.domain.models import WorkspaceConfig
from negpy.features.process.models import ProcessMode, with_process_mode
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.system.config import APP_CONFIG
from negpy.services.assets import rolls
from negpy.services.assets import scan_setup as scan_setups
from negpy.services.assets.presets import Presets, RollPresets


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


def _start(session, folder, settings, once=None) -> str:
    new_roll.save_plan(session.repo, NewRollPlan(settings, once or {}))
    roll_id = new_roll.open_scan_roll(session.repo, folder, "camera")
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

    assert new_roll.open_scan_roll(repo, str(tmp_path / "Old"), "camera") == old
    assert new_roll.started_plan(repo, old) is None and new_roll.load_plan(repo) is not None

    started = new_roll.open_scan_roll(repo, str(tmp_path / "New"), "camera")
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
    _start(session, folder, NewRollSettings(film="bw"))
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


def test_a_changed_plan_clears_metadata_the_roll_held(repo, tmp_path):
    new_roll.save_plan(repo, NewRollPlan(NewRollSettings(metadata={"camera_make": "Leica"})))
    roll_id = new_roll.open_scan_roll(repo, str(tmp_path / "A"), "camera")
    new_roll.write_to_roll(repo, roll_id, NewRollPlan(NewRollSettings()), new_roll.current_plan(repo, roll_id))
    assert rolls.roll_defaults(repo, roll_id)["camera_make"] == ""


def test_a_defaults_roll_prints_with_the_current_tone(session, tmp_path):
    folder = str(tmp_path / "Roll001")
    _start(session, folder, NewRollSettings(look="defaults"))
    assert session.config_for_asset(_asset(folder)).exposure.tone_version == WorkspaceConfig().exposure.tone_version


def test_blank_metadata_lets_no_carried_value_through(session, tmp_path):
    save_sticky_rows(session.repo, [r.id for r in all_rows() if r.section == "metadata"])
    base = WorkspaceConfig()
    meta = replace(base.metadata, camera_make="Leica", capture_date="2020-01-01", location_city="Oslo")
    session._persist_sticky_settings(replace(base, metadata=meta))
    assert session.carried_config().metadata.camera_make == "Leica"
    folder = str(tmp_path / "Roll001")
    _start(session, folder, NewRollSettings())
    got = session.config_for_asset(_asset(folder)).metadata
    assert (got.camera_make, got.capture_date, got.location_city) == ("", "", "")


def test_a_changed_plan_keeps_what_the_roll_was_given_since(session, tmp_path):
    repo = session.repo
    roll_id = _start(session, str(tmp_path / "A"), NewRollSettings(metadata={"camera_make": "Leica"}))
    rolls.set_roll_defaults(repo, roll_id, process_mode=ProcessMode.BW.value, source_encoding="linear", camera_make="Olympus")
    now = new_roll.current_plan(repo, roll_id)
    assert (now.settings.film, now.settings.metadata["camera_make"]) == ("bw", "Olympus")

    new_roll.write_to_roll(repo, roll_id, replace(now, settings=replace(now.settings, rotation=1)), now)
    held = rolls.roll_defaults(repo, roll_id)
    assert (held["process_mode"], held["source_encoding"], held["camera_make"]) == (ProcessMode.BW.value, "linear", "Olympus")
    assert rolls.frame_seed(repo, roll_id)["rotation"] == 1


@pytest.mark.parametrize("light, stock", [("white", "neutral"), ("narrowband", "pakon")])
@pytest.mark.parametrize("look", ["defaults", "preset"])
def test_each_frame_prints_on_the_stock_of_its_own_light(session, tmp_path, monkeypatch, look, light, stock):
    """One roll can hold both: the Scanlight may connect, or drop out, after the first frame."""
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path / "presets"))
    Presets.save_preset("Mine", {"paper_profile": "pakon" if light == "white" else "neutral"})
    folder = str(tmp_path / "A")
    _start(session, folder, NewRollSettings(look=look, edit_preset="Mine"))
    asset = _asset(folder)
    session.set_scan_setup([asset], scan_setups.rig(scan_setups.CAMERA, light, scan_setups.ORIGIN_CAPTURE))
    config = session.config_for_asset(asset)
    assert (config.exposure.paper_profile, config.process.linear_raw) == (stock, light == "narrowband")


@pytest.mark.parametrize("look", ["defaults", "last"])
@pytest.mark.parametrize("first, then", [("slide", ProcessMode.C41), ("color", ProcessMode.E6)])
def test_a_film_changed_on_the_film_card_brings_its_own_defaults(session, tmp_path, look, first, then):
    folder = str(tmp_path / "A")
    roll_id = _start(session, folder, NewRollSettings(film=first, look=look))
    rolls.set_roll_defaults(session.repo, roll_id, process_mode=then.value)
    fresh = with_process_mode(WorkspaceConfig(), then).exposure
    for config in (session.config_for_asset(_asset(folder)), session._reset_frame(_asset(folder))):
        got = config.exposure
        assert (got.auto_exposure, got.auto_normalize_contrast, got.cast_removal_strength) == (
            fresh.auto_exposure,
            fresh.auto_normalize_contrast,
            fresh.cast_removal_strength,
        )


@pytest.mark.parametrize("made_by, positive", [("camera", False), ("scanner", True)])
def test_the_scanner_that_made_the_first_scan_decides_positive(repo, tmp_path, made_by, positive):
    new_roll.save_plan(repo, NewRollPlan(NewRollSettings(film="slide", source="scanner" if made_by == "camera" else "camera")))
    roll_id = new_roll.open_scan_roll(repo, str(tmp_path / "A"), made_by)
    assert rolls.roll_defaults(repo, roll_id)["positive_source"] is positive


def test_a_name_the_disk_refuses_ends_the_search_and_is_named(qapp, repo, tmp_path):
    long = "x" * 300
    assert not new_roll.name_taken(repo, str(tmp_path), long)
    (tmp_path / "file").touch()
    assert not new_roll.name_taken(repo, str(tmp_path / "file"), "Roll001")
    dlg = _dialog(repo, str(tmp_path), name=long)
    dlg.next_name_btn.click()
    assert not dlg.start_btn.isEnabled() and "already used" not in dlg.target_hint.text()


def test_the_pen_shows_the_light_of_the_next_scan(session, tmp_path):
    roll_id = _start(session, str(tmp_path / "A"), NewRollSettings(light="white"))
    session.repo.save_global_setting("scan_setup", {"light": "narrowband"})
    assert new_roll.current_plan(session.repo, roll_id).settings.light == "narrowband"


def test_a_turn_carried_by_hand_does_not_keep_auto_orient_off(session, tmp_path):
    save_sticky_rows(session.repo, ["geometry.rotation"])
    base = WorkspaceConfig()
    session._persist_sticky_settings(replace(base, geometry=replace(base.geometry, rotation=1, rotated_by_hand=True)))
    folder = str(tmp_path / "Roll001")
    _start(session, folder, NewRollSettings())
    assert not session.config_for_asset(_asset(folder)).geometry.rotated_by_hand


# ── the window ──────────────────────────────────────────────────────────


def _dialog(repo, folder, plan=None, **kw):
    from negpy.desktop.view.widgets.new_roll_dialog import NewRollDialog
    from negpy.features.metadata.gear_models import FilmColorType, FilmStock, GearLibrary

    stock = FilmStock(id="hp5", manufacturer="Ilford", stock_name="HP5 Plus", iso=400, color_type=FilmColorType.BW_NEGATIVE)
    gear = GearLibrary(film_stocks=[stock])
    return NewRollDialog(None, plan or NewRollPlan(NewRollSettings()), gear, folder=folder, name=kw.pop("name", "Roll001"), repo=repo, **kw)


def test_the_window_gives_back_the_plan_it_shows(qapp, repo, tmp_path):
    settings = NewRollSettings(
        film="slide", source="scanner", light="narrowband", half_frame=True, rotation=3, flip_horizontal=True, auto_orient=False,
        auto_crop=True, square_first=True, crop_ratio="3:2", look="defaults", metadata={"developer": "Rodinal"},
    )  # fmt: skip
    plan = NewRollPlan(settings, {"location_city": "Oslo"})
    assert _dialog(repo, str(tmp_path), plan).plan() == plan


def test_a_film_stock_leaves_film_alone_in_the_window(qapp, repo, tmp_path):
    dlg = _dialog(repo, str(tmp_path))
    dlg.film_stock_combo.selection_changed.emit("hp5")
    assert dlg.film_btn.currentData() == "color"


def test_a_cleared_film_stock_leaves_no_film_name(qapp, repo, tmp_path):
    plan = NewRollPlan(NewRollSettings(metadata={"film_stock_id": "hp5", "film": "Ilford HP5 Plus"}))
    dlg = _dialog(repo, str(tmp_path), plan)
    dlg.film_stock_combo.set_selected_id("")
    dlg._on_gear_changed("film_stock_id", dlg.film_stock_combo)
    assert "film" not in dlg.plan().settings.metadata


@pytest.mark.parametrize("text, once", [("", {}), ("59.9, 10.7", {"gps_latitude": 59.9, "gps_longitude": 10.7})])
def test_an_edited_place_drops_the_old_one(qapp, repo, tmp_path, text, once):
    old = {"location_city": "Bergen", "location_country": "Norway", "gps_latitude": 60.4, "gps_longitude": 5.3}
    dlg = _dialog(repo, str(tmp_path), NewRollPlan(NewRollSettings(), old))
    assert dlg.plan().once == old
    dlg.place_edit.setText(text)
    assert dlg.plan().once == once


@pytest.mark.parametrize("downloads", [True, False])
def test_auto_orient_gets_its_model_or_goes_off(qapp, repo, tmp_path, monkeypatch, downloads):
    from negpy.desktop.view.widgets import new_roll_dialog

    monkeypatch.setattr(new_roll_dialog, "orient_model_available", lambda: False)
    monkeypatch.setattr(new_roll_dialog, "OrientDownloadDialog", lambda *a, **k: SimpleNamespace(exec=lambda: int(downloads)))
    dlg = _dialog(repo, str(tmp_path))
    dlg.start_btn.click()
    assert dlg.auto_orient_btn.isChecked() is downloads
    assert bool(dlg.result()) is downloads


def test_the_rotate_tooltip_follows_auto_orient(qapp, repo, tmp_path):
    dlg = _dialog(repo, str(tmp_path), NewRollPlan(NewRollSettings(auto_orient=True)))
    for on in (True, False, True):
        dlg.auto_orient_btn.setChecked(on)
        assert ("not sure about" in dlg.rotate_btn.toolTip()) is on
        assert ("every frame" in dlg.rotate_btn.toolTip()) is not on
        assert any(dlg.rotate_btn._tips) is not on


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


def test_the_light_shows_for_a_color_film_or_a_slide(qapp, repo, tmp_path):
    dlg = _dialog(repo, str(tmp_path))
    assert not dlg.light_row.isHidden() and not dlg.light_hint.isHidden()
    dlg.source_btn.setCurrentIndex(dlg.source_btn.findData("scanner"))
    assert not dlg.light_row.isHidden() and dlg.light_hint.isHidden()
    dlg.film_btn.setCurrentIndex(dlg.film_btn.findData("bw"))
    assert dlg.light_row.isHidden()


def test_the_next_steps_follow_the_scanner(qapp, repo, tmp_path):
    dlg = _dialog(repo, str(tmp_path))
    assert "Scanlight" in dlg.next_steps.text()
    dlg.source_btn.setCurrentIndex(dlg.source_btn.findData("scanner"))
    assert "Scanlight" not in dlg.next_steps.text()


def test_a_hint_starts_under_its_field(qapp, repo, tmp_path):
    from PyQt6.QtCore import QPoint
    from PyQt6.QtTest import QTest

    dlg = _dialog(repo, str(tmp_path), NewRollPlan(NewRollSettings(look="preset", edit_preset="Gone")))
    dlg.show()
    QTest.qWait(50)
    left = lambda w: w.mapTo(dlg, QPoint(0, 0)).x()  # noqa: E731
    for hint, field in ((dlg.target_hint, dlg.name_edit), (dlg.light_hint, dlg.source_btn), (dlg.look_hint, dlg.look_combo)):
        assert hint.isVisible() and left(hint) == left(field)
    dlg.close()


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


def _preset_text(dlg) -> str:
    return dlg.preset_combo.currentText()


def test_a_roll_preset_shows_as_edited_until_the_choices_match_it(qapp, repo, tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path / "presets"))
    saved = NewRollSettings(film="bw", rotation=1, light="narrowband", crop_ratio="3:2", metadata={"developer": "Rodinal"})
    RollPresets.save_preset("Mine", asdict(saved))
    dlg = _dialog(repo, str(tmp_path))
    dlg.preset_combo.setCurrentIndex(dlg.preset_combo.findData("Mine"))
    assert _preset_text(dlg) == "Mine"

    dlg.flip_h_btn.click()
    assert _preset_text(dlg) == "Mine (edited)"
    assert dlg.plan().settings.roll_preset == "Mine"
    again = _dialog(repo, str(tmp_path), dlg.plan())
    assert _preset_text(again) == "Mine (edited)"

    dlg.flip_h_btn.click()
    assert _preset_text(dlg) == "Mine"
    dlg.developer_edit.setText("D-76")
    dlg.developer_edit.textEdited.emit("D-76")
    assert _preset_text(dlg) == "Mine (edited)"

    dlg.preset_combo.setCurrentIndex(dlg.preset_combo.findData("Mine"))
    assert (_preset_text(dlg), dlg.developer_edit.text()) == ("Mine", "Rodinal")
    assert [dlg.preset_combo.itemText(i) for i in range(dlg.preset_combo.count())] == ["None", "Mine"]


def test_a_choice_that_is_fixed_or_hidden_does_not_edit_a_roll_preset(qapp, repo, tmp_path, monkeypatch):
    monkeypatch.setattr(APP_CONFIG, "presets_dir", str(tmp_path / "presets"))
    saved = NewRollSettings(film="bw", light="narrowband", source="scanner", half_frame=True)
    RollPresets.save_preset("Mine", asdict(saved))
    now = replace(saved, light="white", source="camera", half_frame=False, roll_preset="Mine")
    assert _preset_text(_dialog(repo, str(tmp_path), NewRollPlan(now), started=True)) == "Mine"
    assert _preset_text(_dialog(repo, str(tmp_path), NewRollPlan(now))) == "Mine (edited)"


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

    roll_id = new_roll.open_scan_roll(repo, str(tmp_path / "Roll001"), "camera")
    panel.sync_plan()
    assert panel.started_roll() == roll_id and panel.plan_drop_btn.isHidden()
    panel.roll_edit.setText("Roll002")
    panel.sync_plan()
    assert panel.plan_row.isHidden()


def test_the_plan_line_warns_when_the_name_is_a_roll_already(qapp, repo, tmp_path):
    panel = _output(repo, str(tmp_path))
    rolls.recognize_folder(repo, str(tmp_path / "Roll001"))
    new_roll.save_plan(repo, NewRollPlan(NewRollSettings(film="bw")))
    panel.sync_plan()
    assert "already a roll" in panel.plan_line.text()
    panel.roll_edit.setText("Roll002")
    panel.sync_plan()
    assert panel.plan_line.text().startswith("Next roll: Roll002")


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
    panel.set_scanning("film", True)
    panel.set_scanning("camera", False)
    assert not panel.new_roll_window_btn.isEnabled()
    panel.set_scanning("film", False)
    assert panel.new_roll_window_btn.isEnabled()


@pytest.mark.parametrize("film, told", [("slide", ["slide"]), ("color", [])])
def test_a_film_changed_with_the_pen_reaches_the_film_scanner(repo, tmp_path, monkeypatch, film, told):
    from PyQt6.QtWidgets import QDialog

    from negpy.desktop.view.sidebar.right_panel import RightPanel

    new_roll.save_plan(repo, NewRollPlan(NewRollSettings()))
    roll_id = new_roll.open_scan_roll(repo, str(tmp_path / "A"), "scanner")
    heard: list[str] = []
    dialog = SimpleNamespace(exec=lambda: QDialog.DialogCode.Accepted, plan=lambda: NewRollPlan(NewRollSettings(film=film)))
    panel = SimpleNamespace(
        scan_output=SimpleNamespace(started_roll=lambda: roll_id, folder=str, roll_name=str),
        controller=SimpleNamespace(session=SimpleNamespace(repo=repo), update_started_roll=lambda *_a: None),
        scan_sidebar=SimpleNamespace(set_film=heard.append),
        _new_roll_dialog=lambda *_a, **_k: dialog,
    )
    RightPanel.edit_roll_plan(panel)
    assert heard == told
