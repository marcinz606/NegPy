"""Stack Scans and Find Duplicates' review against a real session and database."""

import os
import types
from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest
from PyQt6.QtWidgets import QApplication

from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.assets import rolls, scan_setup
from negpy.services.assets.composites import saved_composites


@pytest.fixture
def env(tmp_path):
    app = QApplication.instance() or QApplication([])
    repo = StorageRepository(str(tmp_path / "e.db"), str(tmp_path / "s.db"))
    repo.initialize()
    session = DesktopSessionManager(repo)
    files = []
    for n in "abcdef":
        path = tmp_path / f"{n}.nef"
        path.write_bytes(n.encode() * 50)
        files.append({"name": path.name, "path": str(path), "hash": n * 64, "scanner_source": False})
    session.state.uploaded_files = files
    ctrl = MagicMock()
    ctrl.session, ctrl.state = session, session.state
    ctrl._active_batch, ctrl._active_batch_title, ctrl._discovery_running = None, "", False
    ctrl._waiting_duplicate_decisions = []
    for m in (
        "stack_frames",
        "_batch_busy",
        "_composite_process_mode",
        "apply_duplicate_decisions",
        "_apply_waiting_duplicate_decisions",
        "_trash_frames",
    ):
        setattr(ctrl, m, types.MethodType(getattr(AppController, m), ctrl))
    yield types.SimpleNamespace(ctrl=ctrl, session=session, repo=repo, files=files, paths=[f["path"] for f in files], app=app)


def _edit(env, i, **exposure):
    config = env.session.config_for_asset(env.files[i])
    config = replace(config, exposure=replace(config.exposure, **exposure))
    env.repo.save_file_settings(env.files[i]["hash"], config, file_path=env.paths[i])
    return config


def _apply(env, decisions):
    moved = []
    with patch("negpy.desktop.controller.move_to_trash", side_effect=lambda p: moved.append(p) or ""):
        env.ctrl.apply_duplicate_decisions(decisions)
    return moved


class TestStackInherits:
    def test_the_edit_of_its_reference(self, env):
        _edit(env, 1, density=1.7)
        assert env.ctrl.stack_frames(env.paths[:2], reference=env.paths[1])
        assert env.session.state.config.exposure.density == 1.7

    def test_a_stack_made_before_keeps_its_own_edit(self, env):
        _edit(env, 0, density=1.7)
        files = [dict(f) for f in env.files]
        assert env.ctrl.stack_frames(env.paths[:2])
        stack = env.session.state.uploaded_files[0]
        env.repo.save_file_settings(
            stack["hash"], replace(env.session.state.config, exposure=replace(env.session.state.config.exposure, density=0.4))
        )
        env.session.state.uploaded_files = files
        env.session.state.current_file_hash = None
        assert env.ctrl.stack_frames(env.paths[:2])
        assert env.session.state.config.exposure.density == 0.4

    def test_the_cards_its_reference_locks_from_the_roll(self, env):
        roll = rolls.create_virtual_roll(env.repo, "R", env.paths)
        env.session.state.active_roll_id = roll
        rolls.set_roll_defaults(env.repo, roll, process_mode="B&W")
        config = _edit(env, 0)
        env.repo.save_file_settings(env.files[0]["hash"], replace(config, process=replace(config.process, process_mode=ProcessMode.E6)))
        rolls.set_frame_override(env.repo, roll, env.files[0]["hash"], "film", True)
        env.files[0]["process_mode"] = env.files[1]["process_mode"] = "E-6"
        assert env.ctrl.stack_frames(env.paths[:2])
        assert env.session.state.config.process.process_mode == ProcessMode.E6

    def test_no_default_of_the_roll_it_is_made_in(self, env):
        made_in, other = (rolls.create_virtual_roll(env.repo, name, env.paths) for name in "AB")
        config = _edit(env, 0)
        env.repo.save_file_settings(env.files[0]["hash"], replace(config, process=replace(config.process, process_mode=ProcessMode.E6)))
        env.session.state.active_roll_id = made_in
        rolls.set_roll_defaults(env.repo, made_in, process_mode=ProcessMode.BW.value)
        assert env.ctrl.stack_frames(env.paths[:2])
        stack = {k: v for k, v in env.session.state.uploaded_files[0].items() if k != "process_mode"}
        env.session.state.active_roll_id = other
        assert env.session.config_for_asset(stack).process.process_mode == ProcessMode.E6

    def test_the_setup_picked_for_its_reference(self, env):
        now = env.session.scan_setup_for(env.files[0])
        light = "narrowband" if now.light == "white" else "white"
        picked = replace(now, linear_raw=not now.linear_raw, light=light, origin=scan_setup.ORIGIN_PICKED)
        env.session.set_scan_setup(env.files[:2], picked)
        assert env.ctrl.stack_frames(env.paths[:2])
        assert env.session.current_scan_setup() == picked

    def test_the_mark_of_its_reference(self, env):
        env.session.mark_paths([env.paths[0]], "keeper")
        assert env.ctrl.stack_frames(env.paths[:2])
        assert env.session.state.uploaded_files[0]["keeper"]

    def test_a_rolls_own_edit_only_in_that_roll(self, env):
        roll = rolls.create_virtual_roll(env.repo, "R", env.paths)
        env.session.state.active_roll_id = roll
        config = _edit(env, 0, density=1.0)
        shared = env.files[0]["hash"]
        own = replace(config, exposure=replace(config.exposure, density=1.9))
        env.files[0]["hash"] = rolls.fork_edit(env.repo, roll, shared, env.paths[0], own)
        assert env.ctrl.stack_frames(env.paths[:2])
        assert env.session.state.config.exposure.density == 1.9
        entry = saved_composites(env.repo)[env.paths[0]]
        assert entry["hash"] == rolls.unforked_hash(env.session.state.current_file_hash)
        # What another roll opens from the same membership record.
        env.session.state.active_roll_id = rolls.create_virtual_roll(env.repo, "Other", env.paths)
        other = {
            "path": env.paths[0],
            "hash": entry["hash"],
            "hdr_paths": tuple(entry["paths"]),
            "hdr_ratios": (1.0, 1.0),
            "hdr_stack": True,
        }
        assert env.session.config_for_asset(other).exposure.density == 1.0


class TestReview:
    def test_trash_beside_stacks_takes_only_the_frames_not_kept(self, env):
        p = env.paths
        moved = _apply(env, [((p[0], p[1]), p[1], "stack"), ((p[2], p[3]), p[2], "trash"), ((p[4], p[5]), p[4], "stack")])
        assert moved == [p[3]]
        assert [f["path"] for f in env.session.state.uploaded_files] == [p[1], p[2], p[4]]

    def test_trash_keeps_everything_when_the_kept_file_is_gone(self, env):
        os.remove(env.paths[0])
        assert _apply(env, [((env.paths[0], env.paths[1]), env.paths[0], "trash")]) == []
        assert "a.nef" in env.ctrl.set_status.call_args.args[0]

    def test_with_a_batch_running_marks_apply_and_the_rest_follows(self, env):
        p = env.paths
        env.ctrl._active_batch, env.ctrl._active_batch_title = "discovery", "Hashing files"
        assert _apply(env, [((p[0], p[1]), p[0], "reject"), ((p[2], p[3]), p[2], "trash"), ((p[4], p[5]), p[4], "stack")]) == []
        assert env.files[1]["excluded"]
        assert len(env.session.state.uploaded_files) == 6
        env.ctrl._active_batch = None
        with patch("negpy.desktop.controller.move_to_trash", return_value="") as moved:
            env.ctrl._apply_waiting_duplicate_decisions()
        moved.assert_called_once_with(p[3])
        assert [f["path"] for f in env.session.state.uploaded_files] == [p[0], p[1], p[2], p[4]]
        assert env.ctrl._waiting_duplicate_decisions == []

    def test_waiting_decisions_stay_in_their_roll(self, env):
        p = env.paths
        first, second = (rolls.create_virtual_roll(env.repo, name, p) for name in "AB")
        env.session.state.active_roll_id = first
        env.ctrl._active_batch, env.ctrl._active_batch_title = "export", "Exporting"
        _apply(env, [((p[0], p[1]), p[0], "stack")])
        env.session.state.active_roll_id = second
        env.ctrl._active_batch = None
        env.ctrl._apply_waiting_duplicate_decisions()
        assert len(env.session.state.uploaded_files) == 6
        assert "Another roll" in env.ctrl.set_status.call_args.args[0]

    def test_a_group_that_cannot_stack_is_reported(self, env):
        env.session.state.uploaded_files = env.files[1:]
        _apply(env, [((env.paths[0], env.paths[1]), env.paths[1], "stack")])
        assert "b.nef" in env.ctrl.set_status.call_args.args[0]
