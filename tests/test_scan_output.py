import os

import pytest

from negpy.desktop.view.sidebar.scan_output import SETTINGS_KEY, ScanOutputPanel, load_scan_output_settings
from negpy.services.assets.rolls import recognize_folder


class _Repo:
    def __init__(self, store=None):
        self.store = dict(store or {})

    def get_global_setting(self, key, default=None):
        return self.store.get(key, default)

    read_global_setting = get_global_setting

    def save_global_setting(self, key, value):
        self.store[key] = value


def _panel(folder="", store=None):
    repo = _Repo(store)
    panel = ScanOutputPanel(repo)
    panel.folder_edit.setText(str(folder))
    return panel, repo


def test_first_run_takes_the_folder_a_scanner_kept_and_saves_it():
    repo = _Repo({"scanlight_settings": {"output_folder": "/cam", "roll_name": "Portra"}, "scanner_settings": {"output_folder": "/scan"}})
    settings = load_scan_output_settings(repo)
    assert (settings.output_folder, settings.roll_name, settings.scan_as_roll) == ("/cam", "", True)
    assert repo.store[SETTINGS_KEY]["output_folder"] == "/cam"


def test_the_film_scanner_folder_is_used_when_the_camera_kept_none():
    repo = _Repo({"scanner_settings": {"output_folder": "/scan"}})
    assert load_scan_output_settings(repo).output_folder == "/scan"


@pytest.mark.parametrize("as_roll", [True, False])
@pytest.mark.parametrize("roll_is_folder", [True, False])
def test_settings_with_a_folder_toggle_keep_the_folder_scans_land_in(qapp, tmp_path, as_roll, roll_is_folder):
    (tmp_path / "Portra").mkdir()
    saved = {"output_folder": str(tmp_path), "roll_name": "Portra", "scan_as_roll": as_roll, "roll_is_folder": roll_is_folder}
    repo = _Repo({SETTINGS_KEY: saved})

    panel = ScanOutputPanel(repo)

    assert panel.target_folder() == str(tmp_path if roll_is_folder else tmp_path / "Portra")
    assert panel.as_roll() is as_roll
    assert "roll_is_folder" not in repo.store[SETTINGS_KEY]
    assert ScanOutputPanel(repo).target_folder() == panel.target_folder()


def test_separate_photos_never_point_at_a_subfolder_that_does_not_exist(tmp_path):
    saved = {"output_folder": str(tmp_path), "roll_name": "Gone", "scan_as_roll": False, "roll_is_folder": False}
    assert load_scan_output_settings(_Repo({SETTINGS_KEY: saved})).output_folder == str(tmp_path)


def test_one_roll_with_no_name_is_the_folder_itself(qapp):
    panel, _ = _panel("/scans/Portra 400/")
    assert panel.as_roll()
    assert panel.target_folder() == "/scans/Portra 400/"
    assert panel.roll_name() == "Portra 400"
    assert "Portra 400" in panel.destination_hint.text()


def test_a_roll_name_is_a_subfolder_and_an_unsafe_one_is_refused(qapp):
    panel, _ = _panel("/scans")
    panel.roll_edit.setText("Roll 7")
    assert panel.target_folder() == os.path.join("/scans", "Roll 7")
    assert os.path.join("scans", "Roll 7") in panel.destination_hint.text()
    panel.roll_edit.setText("../out")
    assert panel.roll_name() is None and panel.target_folder() is None
    assert panel.destination_hint.property("hint") == "error"


def test_separate_photos_hide_and_ignore_the_roll_name(qapp):
    panel, _ = _panel("/scans")
    panel.roll_edit.setText("../out")
    panel.set_as_roll(False)
    assert panel.roll_edit.isHidden() and panel.new_roll_btn.isHidden() and not panel.new_roll_btn.isEnabled()
    assert panel.target_folder() == "/scans"
    panel.set_as_roll(True)
    assert not panel.roll_edit.isHidden() and panel.new_roll_btn.isEnabled()


def test_separate_photos_warn_in_a_folder_that_is_a_roll(qapp):
    panel, repo = _panel("/scans")
    recognize_folder(repo, "/scans/Roll002")
    panel.set_as_roll(False)
    assert panel.destination_hint.property("hint") == "muted"
    panel.folder_edit.setText("/scans/Roll002")
    assert panel.destination_hint.property("hint") == "warning"
    panel.set_as_roll(True)
    assert panel.destination_hint.property("hint") == "muted"


def test_edits_persist(qapp):
    panel, repo = _panel("/scans")
    panel.roll_edit.setText(" Box 3 ")
    panel.set_as_roll(False)
    assert repo.store[SETTINGS_KEY] == {"output_folder": "/scans", "roll_name": "Box 3", "scan_as_roll": False}
    assert ScanOutputPanel(repo).as_roll() is False


def test_new_roll_steps_past_used_names_only(qapp, tmp_path):
    panel, repo = _panel(tmp_path)
    panel.new_roll_btn.click()
    panel.new_roll_btn.click()
    assert panel.roll_edit.text() == "Roll001"
    (tmp_path / "Roll001").mkdir()
    (tmp_path / "Roll002").mkdir()
    panel.new_roll_btn.click()
    panel.new_roll_btn.click()
    assert panel.roll_edit.text() == "Roll003"
    assert repo.store[SETTINGS_KEY]["roll_name"] == "Roll003"
    assert panel.target_folder() == os.path.join(str(tmp_path), "Roll003")


def test_canceled_typing_puts_the_saved_folder_and_roll_back(qapp):
    panel = ScanOutputPanel(_Repo({SETTINGS_KEY: {"output_folder": "/scans", "roll_name": "Portra"}}))
    panel.folder_edit.setText("/sc")
    panel.folder_edit.cancel_typing()
    panel.roll_edit.setText("Po")
    panel.roll_edit.cancel_typing()
    assert (panel.folder_edit.text(), panel.roll_edit.text()) == ("/scans", "Portra")
