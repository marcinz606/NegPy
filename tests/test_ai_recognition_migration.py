"""The move of the AI recognition switches out of the albums and into the frames."""

from __future__ import annotations

import os
import tempfile

from negpy.services.ai import recognition as ai_recognition
from negpy.services.assets import rolls
from negpy.services.assets.migrations.ai_recognition import migrate_ai_recognition_to_frames
from tests.conftest import FakeRepo


def _roll(repo, tmp, name: str) -> str:
    folder = os.path.join(tmp, name)
    os.makedirs(folder, exist_ok=True)
    return rolls.recognize_folder(repo, folder, name)


def _pin(repo, roll_id: str, file_hash: str, enabled: bool) -> None:
    """The frame answer the old code kept in the album."""
    store = repo.get_global_setting("rolls_by_id")
    frames = dict(store[roll_id].get("frame_ai_recognition") or {})
    frames[file_hash] = enabled
    store[roll_id]["frame_ai_recognition"] = frames
    repo.save_global_setting("rolls_by_id", store)


def test_the_frame_answers_move_out_of_the_albums() -> None:
    """The switch belongs to the frame, so its answers move to the frame store."""
    repo = FakeRepo()
    with tempfile.TemporaryDirectory() as tmp:
        roll_id = _roll(repo, tmp, "Roll A")
        _pin(repo, roll_id, "frame-a", True)
        _pin(repo, roll_id, "frame-b", False)

        migrate_ai_recognition_to_frames(repo)

        assert ai_recognition.frame_recognition(repo, "frame-a") is True
        assert ai_recognition.frame_recognition(repo, "frame-b") is False


def test_an_album_the_dialog_made_keeps_its_answer() -> None:
    """The dialog is what wrote the album's answer, so the album keeps it."""
    repo = FakeRepo()
    with tempfile.TemporaryDirectory() as tmp:
        roll_id = _roll(repo, tmp, "Roll A")
        rolls.set_roll_defaults(repo, roll_id, ai_metering_region=True)
        rolls.set_roll_ai_recognition(repo, roll_id, True)

        migrate_ai_recognition_to_frames(repo)

        assert rolls.roll_ai_recognition(repo, roll_id) is True


def test_an_album_a_frame_switch_wrote_on_its_way_stops_recognizing() -> None:
    """A frame switch never changes the album, so an album the dialog never touched
    does not recognize until the user says so."""
    repo = FakeRepo()
    with tempfile.TemporaryDirectory() as tmp:
        roll_id = _roll(repo, tmp, "Roll A")
        rolls.set_roll_ai_recognition(repo, roll_id, True)
        _pin(repo, roll_id, "frame-a", True)

        migrate_ai_recognition_to_frames(repo)

        assert rolls.roll_ai_recognition(repo, roll_id) is False, "the album never answered"
        assert ai_recognition.frame_recognition(repo, "frame-a") is True, "the frame keeps its answer"


def test_the_migration_runs_once() -> None:
    """A second run changes nothing, so the answers are not written twice."""
    repo = FakeRepo()
    with tempfile.TemporaryDirectory() as tmp:
        roll_id = _roll(repo, tmp, "Roll A")
        _pin(repo, roll_id, "frame-a", True)

        migrate_ai_recognition_to_frames(repo)
        migrate_ai_recognition_to_frames(repo)

        assert ai_recognition.frame_recognition(repo, "frame-a") is True
