"""Each scan's Setup: its store, how a scan with none is read, when it is stored, and the
move of White Balance off the roll's Raw Decode card."""

import os
import tempfile
import unittest
from dataclasses import replace

from negpy.desktop.session import DesktopSessionManager
from negpy.desktop.settings_catalog import CATALOG, WHITE_BALANCE_ROW_ID
from negpy.desktop.sticky import ALWAYS_STICKY_ROW_IDS
from negpy.domain.models import WorkspaceConfig
from negpy.features.process.models import ProcessMode, with_process_mode
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from negpy.services.assets import rolls
from negpy.services.assets import scan_setup as scan_setups
from negpy.services.assets.migrations.white_balance_setup import migrate_white_balance_to_setup

PICKED = scan_setups.ORIGIN_PICKED


def _repo(tmp: str) -> StorageRepository:
    repo = StorageRepository(f"{tmp}/edits.db", f"{tmp}/settings.db")
    repo.initialize()
    return repo


def _c41(paper: str = "neutral", linear_raw: bool = False) -> WorkspaceConfig:
    config = with_process_mode(WorkspaceConfig(), ProcessMode.C41)
    return replace(config, process=replace(config.process, linear_raw=linear_raw), exposure=replace(config.exposure, paper_profile=paper))


class _WithRepo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = _repo(self.tmp.name)


class TestStore(_WithRepo):
    def test_round_trip_shared_by_forks_and_halves(self):
        setup = scan_setups.ScanSetup("camera", "narrowband", True, PICKED)
        scan_setups.save(self.repo, {"abc#roll:r1": (setup, "/a.nef")})
        for key in ("abc", "abc#roll:r1", "abc#1", "abc#2"):
            self.assertEqual(scan_setups.load(self.repo, [key]), {"abc": setup}, key)

    def test_rehome_and_copy_carry_the_record(self):
        setup = scan_setups.ScanSetup("scanner", "white", True, PICKED)
        self.repo.save_file_settings("old", WorkspaceConfig(), file_path="/a.tif")
        scan_setups.save(self.repo, {"old": (setup, "/a.tif")})
        self.repo.copy_file_edits("old", "copy", "/a.tif", lambda c: c)
        self.repo.rehome_file_settings("old", "new", "/a.tif")
        self.assertEqual(scan_setups.load(self.repo, ["new", "copy", "old"]), {"new": setup, "copy": setup})

    def test_clearing_saved_edits_clears_the_records(self):
        scan_setups.save(self.repo, {"a": (scan_setups.rig("camera", "white", PICKED), "/a.nef")})
        self.repo.clear_saved_edits()
        self.assertEqual(scan_setups.load(self.repo, ["a"]), {})


class TestInferred(unittest.TestCase):
    def test_no_edit_takes_the_rig_rule_and_the_default_light(self):
        self.assertEqual(scan_setups.inferred("camera", None, "white"), scan_setups.ScanSetup("camera", "white", False, "file"))
        self.assertEqual(scan_setups.inferred("scanner", None, "narrowband"), scan_setups.ScanSetup("scanner", "narrowband", True, "file"))

    def test_a_pakon_edit_reads_narrowband(self):
        for capture in ("camera", "scanner"):
            setup = scan_setups.inferred(capture, _c41("pakon", linear_raw=True), "white")
            self.assertEqual((setup.light, setup.origin), ("narrowband", "edit"), capture)

    def test_a_camera_edit_on_its_own_white_balance_reads_white(self):
        setup = scan_setups.inferred("camera", _c41(linear_raw=False), "narrowband")
        self.assertEqual((setup.light, setup.linear_raw), ("white", False))

    def test_a_color_print_on_neutral_reads_white(self):
        setup = scan_setups.inferred("camera", _c41("neutral", linear_raw=True), "narrowband")
        self.assertEqual((setup.light, setup.linear_raw), ("white", True))
        self.assertEqual(setup.paper, "neutral")

    def test_an_edit_that_does_not_settle_it_takes_the_default_and_keeps_its_white_balance(self):
        bw = with_process_mode(WorkspaceConfig(), ProcessMode.BW)
        bw = replace(bw, process=replace(bw.process, linear_raw=True))
        setup = scan_setups.inferred("camera", bw, "narrowband")
        self.assertEqual((setup.light, setup.linear_raw), ("narrowband", True))


class TestSession(_WithRepo):
    def setUp(self):
        super().setUp()
        self.session = DesktopSessionManager(self.repo)
        self.raw = {"name": "a.nef", "path": f"{self.tmp.name}/a.nef", "hash": "h1", "scanner_source": False}
        self.tif = {"name": "b.tif", "path": f"{self.tmp.name}/b.tif", "hash": "h2", "scanner_source": True}

    def _light(self, light: str) -> None:
        self.repo.save_global_setting("scan_setup", {"light": light})

    def test_reading_stores_nothing(self):
        self.session.config_for_asset(self.raw)
        self.assertEqual(scan_setups.load(self.repo, ["h1"]), {})

    def test_stored_frames_keep_their_light_when_the_default_changes(self):
        self._light("white")
        self.session.store_scan_setups([self.raw, self.tif])
        self._light("narrowband")
        before = self.session.config_for_asset(self.raw)
        self.assertEqual(self.session.scan_setup_for(self.raw), scan_setups.ScanSetup("camera", "white", False, "file"))
        self.assertFalse(before.process.linear_raw)

        later = {"name": "c.nef", "path": f"{self.tmp.name}/c.nef", "hash": "h3", "scanner_source": False}
        self.session.store_scan_setups([later])
        self.assertEqual(self.session.scan_setup_for(later).light, "narrowband")

    def test_a_fresh_frame_decodes_by_its_own_setup_whatever_was_saved_last(self):
        self._light("white")
        self.session.store_scan_setups([self.raw, self.tif])
        self.repo.save_global_settings({"last_linear_raw": True})
        self.assertFalse(self.session.config_for_asset(self.raw).process.linear_raw)
        self.assertTrue(self.session.config_for_asset(self.tif).process.linear_raw)

    def test_a_capture_record_wins_over_the_file(self):
        self._light("white")
        key = os.path.normcase(os.path.abspath(self.raw["path"]))
        self.session.pending_scan_setups[key] = scan_setups.rig("camera", "narrowband", scan_setups.ORIGIN_CAPTURE)
        self.session.store_scan_setups([self.raw])
        self.assertEqual(self.session.scan_setup_for(self.raw).origin, scan_setups.ORIGIN_CAPTURE)
        self.assertEqual(self.session.pending_scan_setups, {})
        self.assertTrue(self.session.config_for_asset(self.raw).process.linear_raw)

    def test_an_edited_frame_is_stored_from_its_edit_and_left_unchanged(self):
        edit = _c41("pakon", linear_raw=True)
        self.repo.save_file_settings("h1", edit, file_path=self.raw["path"])
        self.session.store_scan_setups([self.raw])
        self.assertEqual(self.session.scan_setup_for(self.raw).light, "narrowband")
        self.assertEqual(self.repo.load_file_settings("h1"), edit)

    def test_a_merge_and_a_stitch_take_the_setup_of_their_first_frame(self):
        from unittest.mock import MagicMock

        from negpy.desktop.controller import AppController

        other = {**self.raw, "name": "c.nef", "path": f"{self.tmp.name}/c.nef", "hash": "h3"}
        self._light("white")
        linear = scan_setups.ScanSetup("camera", "white", True, PICKED)
        controller = MagicMock(session=self.session, state=self.session.state)
        controller._composite_process_mode.return_value = str(ProcessMode.C41)
        identity = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        merge = {"files": [self.raw, other], "reference": 0, "ratios": [1.0, 0.5]}
        stitch = {"files": [other, self.raw], "transforms": (identity,) * 2, "canvas": (9, 9), "sizes": ((9, 9),) * 2}
        for finish, payload in ((AppController._on_hdr_solved, merge), (AppController._on_stitch_registered, stitch)):
            self.session.state.uploaded_files = [dict(self.raw), dict(other)]
            self.session.set_scan_setup([self.raw, other], linear)
            finish(controller, payload)
            controller._queue_first_look.assert_called_once()  # Auto Orient has not seen the merged picture
            controller._queue_first_look.reset_mock()
            composite = self.session.state.uploaded_files[0]
            self.assertEqual(len(self.session.state.uploaded_files), 1)
            self.assertEqual(self.session.scan_setup_for(composite), linear)
            self.assertTrue(self.session.config_for_asset(composite).process.linear_raw)

            self.session.set_scan_setup([composite], scan_setups.rig("camera", "white", PICKED))
            self.session.inherit_scan_setup(composite, self.raw)
            self.assertFalse(self.session.scan_setup_for(composite).linear_raw)

    def test_a_reset_keeps_a_picked_white_balance(self):
        self.session.store_scan_setups([self.raw])
        self.session.set_scan_setup([self.raw], scan_setups.ScanSetup("camera", "white", True, PICKED))
        self.assertTrue(self.session._reset_frame(self.raw).process.linear_raw)

    def test_a_pasted_white_balance_reaches_the_other_half_of_the_scan(self):
        left = {"name": "a.nef", "path": self.raw["path"], "hash": "h1#1", "scanner_source": False}
        right = {"name": "a.nef", "path": self.raw["path"], "hash": "h1#2", "scanner_source": False}
        self.session.state.uploaded_files = [left, right]
        self.session.store_scan_setups([left, right])
        self.repo.save_file_settings("h1#2", _c41(linear_raw=False), file_path=right["path"])
        clip = replace(DEFAULT_WORKSPACE_CONFIG, process=replace(DEFAULT_WORKSPACE_CONFIG.process, linear_raw=True))
        rows = [r for _group, group_rows in CATALOG for r in group_rows if r.id == WHITE_BALANCE_ROW_ID]

        self.session._paste_white_balance(clip, rows, [left])

        self.assertTrue(self.session.scan_setup_for(right).linear_raw)
        self.assertTrue(self.repo.load_file_settings("h1#2").process.linear_raw)


class TestWhiteBalanceRow(unittest.TestCase):
    def test_it_is_in_the_setup_group_and_never_carries(self):
        setup_rows = dict(CATALOG)["Setup"]
        self.assertIn(WHITE_BALANCE_ROW_ID, [r.id for r in setup_rows])
        self.assertIn(WHITE_BALANCE_ROW_ID, ALWAYS_STICKY_ROW_IDS)

    def test_presets_and_replace_leave_it_out(self):
        from negpy.desktop.view.sidebar import presets

        self.assertNotIn(WHITE_BALANCE_ROW_ID, presets._PRESET_ROW_IDS)
        self.assertNotIn(WHITE_BALANCE_ROW_ID, [r.id for r in presets._LOOK_ROWS])

    def test_it_left_the_raw_decode_roll_card(self):
        self.assertNotIn("linear_raw", rolls.card_fields("demosaic"))


class TestMigration(_WithRepo):
    def _roll(self, defaults: dict, locks: dict) -> str:
        roll_id = rolls.create_virtual_roll(self.repo, "R", [])
        rolls.set_roll_defaults(self.repo, roll_id, **defaults)
        for file_hash in locks:
            rolls.set_frame_override(self.repo, roll_id, file_hash, "demosaic", True)
        return roll_id

    def test_drops_the_roll_value_and_locks_held_only_for_it(self):
        roll_id = self._roll({}, ["only_wb", "own_recovery"])
        store = rolls._read(self.repo)
        store[roll_id]["defaults"] = {"linear_raw": True, "highlight_reconstruction": 0}
        rolls._write(self.repo, store)
        process = DEFAULT_WORKSPACE_CONFIG.process
        self.repo.save_file_settings("only_wb", replace(DEFAULT_WORKSPACE_CONFIG, process=replace(process, linear_raw=False)))
        self.repo.save_file_settings(
            "own_recovery", replace(DEFAULT_WORKSPACE_CONFIG, process=replace(process, highlight_reconstruction=2))
        )
        self.repo.save_global_settings({"scan_setup": {"capture": "scanner", "light": "narrowband"}, "last_linear_raw": True})

        migrate_white_balance_to_setup(self.repo)

        self.assertNotIn("linear_raw", rolls._read(self.repo)[roll_id]["defaults"])
        self.assertEqual(rolls.frame_override_cards(self.repo, roll_id, "only_wb"), set())
        self.assertEqual(rolls.frame_override_cards(self.repo, roll_id, "own_recovery"), {"demosaic"})
        self.assertEqual(self.repo.get_global_setting("scan_setup"), {"light": "narrowband"})
        self.assertIsNone(self.repo.get_global_setting("last_linear_raw"))
        self.assertEqual(self.repo.get_global_setting(scan_setups.ROLL_WHITE_BALANCE_KEY), {roll_id: True})

    def test_a_frame_that_followed_the_roll_keeps_the_white_balance_it_rendered_with(self):
        session = DesktopSessionManager(self.repo)
        raw = {"name": "a.nef", "path": f"{self.tmp.name}/a.nef", "hash": "u1", "scanner_source": False}
        edited = {"name": "b.nef", "path": f"{self.tmp.name}/b.nef", "hash": "e1", "scanner_source": False}
        roll_id = rolls.create_virtual_roll(self.repo, "R", [raw["path"], edited["path"]])
        store = rolls._read(self.repo)
        store[roll_id]["defaults"] = {"linear_raw": True}
        rolls._write(self.repo, store)
        self.repo.save_file_settings("e1", _c41("neutral", linear_raw=False), file_path=edited["path"])
        self.repo.save_global_setting("scan_setup", {"light": "white"})

        migrate_white_balance_to_setup(self.repo)
        session.state.active_roll_id = roll_id
        session.store_scan_setups([raw, edited])

        self.assertTrue(session.scan_setup_for(raw).linear_raw)
        self.assertTrue(session.config_for_asset(raw).process.linear_raw)
        self.assertTrue(session.scan_setup_for(edited).linear_raw)
        self.assertTrue(session.config_for_asset(edited).process.linear_raw)

    def test_a_lock_stays_on_a_value_the_roll_has_no_default_for(self):
        roll_id = self._roll({}, ["own_recovery", "only_wb"])
        rolls.set_frame_override(self.repo, roll_id, "back", "demosaic", True, baseline={"demosaic_export": "AHD"})
        process = DEFAULT_WORKSPACE_CONFIG.process
        for file_hash, own in (("own_recovery", {"highlight_reconstruction": 2}), ("only_wb", {}), ("back", {"demosaic_export": "AHD"})):
            self.repo.save_file_settings(file_hash, replace(DEFAULT_WORKSPACE_CONFIG, process=replace(process, linear_raw=True, **own)))

        migrate_white_balance_to_setup(self.repo)

        self.assertEqual(rolls.frame_override_cards(self.repo, roll_id, "own_recovery"), {"demosaic"})
        self.assertEqual(rolls.frame_override_cards(self.repo, roll_id, "only_wb"), set())
        self.assertEqual(rolls.frame_override_cards(self.repo, roll_id, "back"), set())

    def _followers(self, **process):
        """One saved Camera WB edit in a Linear RAW roll, with its half, its fork and a locked frame."""
        paths = [f"{self.tmp.name}/{n}.nef" for n in ("a", "locked")]
        roll_id = rolls.create_virtual_roll(self.repo, "R", paths)
        config = _c41("neutral", linear_raw=False)
        config = replace(config, process=replace(config.process, local_floors=(0.1, 0.1, 0.1), local_ceils=(1.0, 1.0, 1.0), **process))
        fork = rolls.roll_edit_hash("a1", roll_id)
        for file_hash, path in (("a1", paths[0]), ("a1#2", paths[0]), (fork, paths[0]), ("l1", paths[1])):
            self.repo.save_file_settings(file_hash, config, file_path=path)
        rolls.set_frame_override(self.repo, roll_id, "l1", "demosaic", True)
        store = rolls._read(self.repo)
        store[roll_id]["defaults"] = {"linear_raw": True}
        rolls._write(self.repo, store)
        migrate_white_balance_to_setup(self.repo)
        return {h: self.repo.load_file_settings(h).process for h in ("a1", "a1#2", fork, "l1")}

    def test_halves_and_forks_take_the_roll_value_and_a_locked_frame_keeps_its_own(self):
        migrated = self._followers()
        self.assertEqual([p.linear_raw for p in migrated.values()], [True, True, True, False])
        self.assertEqual([p.local_floors[0] for p in migrated.values()], [0.0, 0.0, 0.0, 0.1])

    def test_locked_bounds_stay(self):
        self.assertEqual(self._followers(lock_bounds=True)["a1"].local_floors, (0.1, 0.1, 0.1))

    def test_a_run_that_stops_part_way_keeps_the_values_and_runs_again(self):
        from unittest.mock import patch

        first = self._roll({}, [])
        second = self._roll({}, [])
        store = rolls._read(self.repo)
        store[first]["defaults"] = {"linear_raw": True}
        store[second]["defaults"] = {"linear_raw": False}
        rolls._write(self.repo, store)
        real = rolls.restore_roll_fields
        calls = []

        def fails_on_the_second(repo, roll_id, fields):
            calls.append(roll_id)
            if len(calls) == 2:
                raise RuntimeError("disk full")
            return real(repo, roll_id, fields)

        with patch.object(rolls, "restore_roll_fields", fails_on_the_second):
            migrate_white_balance_to_setup(self.repo)
        self.assertEqual(self.repo.get_global_setting(scan_setups.ROLL_WHITE_BALANCE_KEY), {first: True, second: False})
        self.assertFalse(self.repo.get_global_setting("white_balance_to_setup_v1"))

        migrate_white_balance_to_setup(self.repo)
        self.assertEqual(self.repo.get_global_setting(scan_setups.ROLL_WHITE_BALANCE_KEY), {first: True, second: False})
        self.assertNotIn("linear_raw", rolls._read(self.repo)[second]["defaults"])
        self.assertTrue(self.repo.get_global_setting("white_balance_to_setup_v1"))

    def test_runs_once(self):
        migrate_white_balance_to_setup(self.repo)
        self.repo.save_global_setting("scan_setup", {"capture": "camera", "light": "white"})
        migrate_white_balance_to_setup(self.repo)
        self.assertEqual(self.repo.get_global_setting("scan_setup"), {"capture": "camera", "light": "white"})


if __name__ == "__main__":
    unittest.main()
