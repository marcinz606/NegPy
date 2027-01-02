"""Add Flat Field Profile: one row per exposure, and a failed save keeps the picks."""

from unittest.mock import MagicMock

import pytest

from negpy.desktop.view.widgets import flatfield_profile_dialog as mod
from negpy.desktop.view.widgets.flatfield_profile_dialog import FlatFieldProfileDialog


@pytest.fixture
def pick(monkeypatch):
    def _pick(dlg, slot, path):
        monkeypatch.setattr(mod.QFileDialog, "getOpenFileName", lambda *a: (path, ""))
        dlg._browse(slot, slot)

    return _pick


def _dialog(trichrome: bool, error: str = "") -> FlatFieldProfileDialog:
    controller = MagicMock()
    controller.save_flatfield_profile.return_value = error
    return FlatFieldProfileDialog(None, controller, trichrome=trichrome)


def test_one_exposure_names_the_profile_and_saves(qapp, pick):
    dlg = _dialog(False)
    assert dlg.band_rows.isHidden() and not dlg.single_rows.isHidden()
    assert not dlg.save_btn.isEnabled()
    pick(dlg, "single", "/f/light.arw")
    dlg.save_btn.click()
    dlg._controller.save_flatfield_profile.assert_called_once_with("light", "/f/light.arw")
    assert dlg.result() == dlg.DialogCode.Accepted


def test_trichrome_saves_red_green_blue_whatever_the_order_of_picking(qapp, pick):
    dlg = _dialog(True)
    assert dlg.single_rows.isHidden() and not dlg.band_rows.isHidden()
    dlg.name_edit.setText("Rig")
    for slot in ("B", "R", "G"):
        assert not dlg.save_btn.isEnabled()
        pick(dlg, slot, f"/f/{slot}.arw")
    dlg.save_btn.click()
    dlg._controller.save_flatfield_profile.assert_called_once_with("Rig", ("/f/R.arw", "/f/G.arw", "/f/B.arw"))


def test_a_failed_save_stays_open_with_the_reason_until_the_next_pick(qapp, pick):
    dlg = _dialog(True, error="wrong light in Green")
    dlg.name_edit.setText("Rig")
    for slot in "RGB":
        pick(dlg, slot, f"/f/{slot}.arw")
    dlg.save_btn.click()
    assert dlg.result() != dlg.DialogCode.Accepted
    assert dlg.error_label.text() == "wrong light in Green" and not dlg.error_label.isHidden()
    assert dlg.save_btn.isEnabled() and dlg.save_btn.text() == "Save"
    pick(dlg, "G", "/f/G2.arw")
    assert dlg.error_label.isHidden()


def test_switching_the_mode_asks_for_its_own_files(qapp, pick):
    dlg = _dialog(False)
    pick(dlg, "single", "/f/light.arw")
    dlg.mode.setCurrentIndex(1)
    assert not dlg.save_btn.isEnabled()
    dlg.mode.setCurrentIndex(0)
    assert dlg.save_btn.isEnabled()
