"""The album's AI settings: what a new album asks for, and what one frame keeps
to itself.
"""

from __future__ import annotations

import os
import tempfile

import pytest

from negpy.services.assets import rolls
from tests.conftest import FakeRepo


@pytest.fixture
def repo():
    with tempfile.TemporaryDirectory() as tmp:
        yield FakeRepo(), tmp


def _roll(repo, tmp, name: str = "Roll A") -> str:
    folder = os.path.join(tmp, name)
    os.makedirs(folder, exist_ok=True)
    return rolls.recognize_folder(repo, folder, name)


def test_a_new_album_recognizes_its_frames_and_measures_around_the_subject(repo) -> None:
    """The album's own settings live on the album, so every frame of it follows."""
    store, tmp = repo
    roll_id = _roll(store, tmp)

    rolls.set_roll_ai_recognition(store, roll_id, True)
    rolls.set_roll_defaults(store, roll_id, ai_metering_region=True)

    assert rolls.roll_ai_recognition(store, roll_id) is True
    assert rolls.roll_defaults(store, roll_id)["ai_metering_region"] is True


def test_an_album_made_before_the_switch_recognizes_no_frame(repo) -> None:
    """A roll that never answered the question does not recognize, so the frames it
    had keep the behavior they had."""
    store, tmp = repo
    roll_id = _roll(store, tmp)

    assert rolls.roll_ai_recognition(store, roll_id) is False


def test_a_frame_keeps_its_own_answer_to_the_recognition_question(repo) -> None:
    """The frame's own answer wins over the album's, so one frame can be left out."""
    store, tmp = repo
    roll_id = _roll(store, tmp)
    rolls.set_roll_ai_recognition(store, roll_id, True)

    rolls.set_frame_ai_recognition(store, roll_id, "frame-a", False)
    rolls.set_frame_ai_recognition(store, roll_id, "frame-b", True)

    assert rolls.frame_ai_recognition(store, roll_id, "frame-a") is False
    assert rolls.frame_ai_recognition(store, roll_id, "frame-b") is True
    # A frame that never answered follows the album.
    assert rolls.frame_ai_recognition(store, roll_id, "frame-c") is None


def test_a_frame_outside_an_album_keeps_its_answer_on_its_own_album(repo) -> None:
    """A frame in no open album belongs to the album its folder makes, so its own
    answer lands there."""
    store, tmp = repo
    roll_id = _roll(store, tmp, "Home")
    rolls.set_roll_ai_recognition(store, roll_id, True)

    rolls.set_frame_ai_recognition(store, roll_id, "frame-a", False)

    assert rolls.frame_ai_recognition(store, roll_id, "frame-a") is False


def test_dropping_a_frame_own_answer_sends_it_back_to_the_album(repo) -> None:
    """Turning the frame's own answer off lets the album's answer rule again."""
    store, tmp = repo
    roll_id = _roll(store, tmp)
    rolls.set_frame_ai_recognition(store, roll_id, "frame-a", False)

    rolls.set_frame_ai_recognition(store, roll_id, "frame-a", None)

    assert rolls.frame_ai_recognition(store, roll_id, "frame-a") is None


def test_the_ai_metering_region_sits_on_a_card_of_its_own() -> None:
    """A frame that turns the region off must not lock the roll's auto metering
    and its insets, so the region needs a card that holds nothing else."""
    ai_fields = rolls.card_fields("ai")
    process_fields = rolls.card_fields("process")

    assert "ai_metering_region" in ai_fields
    assert "ai_metering_expand" in ai_fields
    assert "ai_metering_region" not in process_fields
    assert "auto_metering" in process_fields


def test_a_frame_that_turns_the_region_off_locks_only_the_ai_card(repo) -> None:
    """The region sits on its own card, so the frame keeps following the roll on the
    auto metering and the insets."""
    store, tmp = repo
    roll_id = _roll(store, tmp)
    rolls.set_roll_defaults(store, roll_id, ai_metering_region=True, auto_metering=True)

    rolls.settle_card_lock(store, roll_id, "frame-a", "ai", {"ai_metering_region": False, "ai_metering_expand": 3.0})
    rolls.settle_card_lock(store, roll_id, "frame-a", "process", {"auto_metering": True})

    assert rolls.frame_override_cards(store, roll_id, "frame-a") == {"ai"}


def test_resetting_the_album_drops_its_ai_settings(repo) -> None:
    """A reset takes the recognition and the region with it."""
    store, tmp = repo
    roll_id = _roll(store, tmp)
    rolls.set_roll_ai_recognition(store, roll_id, True)
    rolls.set_frame_ai_recognition(store, roll_id, "frame-a", False)

    dropped = rolls.reset_roll_settings(store, roll_id)

    assert "ai_recognition" in dropped
    assert "frame_ai_recognition" in dropped
    assert rolls.roll_ai_recognition(store, roll_id) is False


def test_a_copied_album_takes_the_recognition_of_its_source(repo) -> None:
    """Saving the loaded frames as a new album carries the recognition over."""
    store, tmp = repo
    source = _roll(store, tmp, "Source")
    target = rolls.create_virtual_roll(store, "Copy", [])
    rolls.set_roll_ai_recognition(store, source, True)
    rolls.set_frame_ai_recognition(store, source, "frame-a", False)

    rolls.copy_roll_settings(store, source, target, ["frame-a"])

    assert rolls.roll_ai_recognition(store, target) is True
    assert rolls.frame_ai_recognition(store, target, "frame-a") is False


def _dialog(qapp):
    from negpy.desktop.view.albums.create_dialog import CreateAlbumDialog

    return CreateAlbumDialog(library=None)


def test_the_new_album_asks_for_its_ai_settings(qapp) -> None:
    """The dialog opens with the recognition on and the region waiting for it."""
    dialog = _dialog(qapp)
    try:
        assert dialog.ai_recognition_enabled() is True
        assert dialog.ai_metering_enabled() is True
        assert dialog.ai_metering_toggle.isEnabled()
    finally:
        dialog.deleteLater()


def test_turning_the_recognition_off_waits_the_region(qapp) -> None:
    """A frame nobody recognized has no subject to measure around, so the region
    goes with it."""
    dialog = _dialog(qapp)
    try:
        dialog.ai_recognition_toggle.setChecked(False)

        assert dialog.ai_metering_enabled() is False
        assert not dialog.ai_metering_toggle.isEnabled()
    finally:
        dialog.deleteLater()


def test_the_recognition_brings_the_region_back(qapp) -> None:
    """Turning the recognition on again offers the region again."""
    dialog = _dialog(qapp)
    try:
        dialog.ai_recognition_toggle.setChecked(False)
        dialog.ai_recognition_toggle.setChecked(True)

        assert dialog.ai_metering_enabled() is True
        assert dialog.ai_metering_toggle.isEnabled()
    finally:
        dialog.deleteLater()
