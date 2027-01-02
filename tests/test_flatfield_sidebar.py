from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from negpy.desktop.view.sidebar.flatfield import FlatFieldSidebar
from negpy.domain.models import WorkspaceConfig


def _sidebar(profile_id: str, apply: bool) -> FlatFieldSidebar:
    base = WorkspaceConfig()
    config = replace(base, flatfield=replace(base.flatfield, profile_id=profile_id, apply=apply))
    controller = MagicMock()
    controller.state = SimpleNamespace(config=config, active_roll_id=None)
    with patch("negpy.services.assets.flatfield.FlatFieldProfiles.list_profiles", return_value=[("ff-35", "35mm"), ("ff-120", "120")]):
        sb = FlatFieldSidebar(controller)
        sb.sync_ui()
    return sb


def test_the_picker_shows_the_frames_own_profile(qapp):
    sb = _sidebar("ff-120", True)
    assert sb.profile_combo.currentData() == "ff-120"
    assert sb.enable_btn.isEnabled() and sb.enable_btn.isChecked()


def test_a_deleted_profile_reads_as_none(qapp):
    sb = _sidebar("gone", True)
    assert sb.profile_combo.currentData() == ""
    assert not sb.enable_btn.isEnabled()
    assert not sb.enable_btn.isChecked()


def test_the_estimate_note_stays_with_its_roll(qapp):
    sb = _sidebar("", False)
    sb.state.active_roll_id = "a"
    sb._show_estimate_note("Estimated.", "muted")
    assert sb.estimate_hint.text() == "Estimated." and not sb.estimate_hint.isHidden()
    sb.state.active_roll_id = "b"
    sb.sync_ui()
    assert sb.estimate_hint.isHidden()
    sb.state.active_roll_id = "a"
    sb._show_estimate_note("Too few.", "warning")
    assert sb.estimate_hint.property("hint") == "warning"


def test_the_estimate_note_goes_with_the_profile_it_was_about(qapp):
    """After a refusal the note asks for a shot of the bare light; once that is picked, the note is done."""
    sb = _sidebar("ff-35", True)
    sb._show_estimate_note("Too few. Add a shot of the bare light instead.", "warning")
    flat = sb.state.config.flatfield
    sb.state.config = replace(sb.state.config, flatfield=replace(flat, profile_id="ff-120"))
    sb.sync_ui()
    assert sb.estimate_hint.isHidden()
    sb.state.config = replace(sb.state.config, flatfield=replace(flat, apply=False))
    sb.sync_ui()
    assert not sb.estimate_hint.isHidden()


def test_the_card_starts_the_estimate_and_shows_its_note(qapp):
    sb = _sidebar("ff-35", True)
    sb.estimate_btn.click()
    sb.controller.estimate_flatfield_from_roll.assert_called_once()
    sb.controller.flatfield_roll_hint.connect.assert_called_once_with(sb._show_estimate_note)
    assert sb.hint.isHidden() and not _sidebar("", False).hint.isHidden()
