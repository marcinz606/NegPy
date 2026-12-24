"""Find Duplicates: grouping frames scanned more than once, the review's defaults, and the
decisions it hands the controller."""

from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from negpy.desktop.workers.duplicates import DuplicateWorker
from negpy.services.assets.duplicates import DuplicateGroup, find_groups, fingerprint


def _scene(seed, h=600, w=900):
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 0.3, np.float32)
    for _ in range(60):
        y, x = rng.integers(0, h), rng.integers(0, w)
        img[max(0, y - 20) : y + 20, max(0, x - 30) : x + 30] += rng.uniform(0.05, 0.3)
    return cv2.GaussianBlur(img, (0, 0), 2)


def _rescan(scene, dy, dx, noise, seed):
    rng = np.random.default_rng(seed)
    crop = scene[20 + dy : 560 + dy, 30 + dx : 850 + dx]
    return np.clip(crop + rng.normal(0, noise, crop.shape), 0, 1).astype(np.float32)


def _toned(img):
    """A frame with a full tonal range, dark at one edge and bright at the other."""
    return (img * np.linspace(0.05, 0.9, img.shape[1], dtype=np.float32)[None, :]).astype(np.float32)


def _display_u8(linear):
    return (np.clip(linear, 0, 1) ** (1 / 2.2) * 255).round().astype(np.uint8)


class TestGrouping:
    def test_rescans_group_and_other_frames_stay_apart(self):
        a, b = _scene(1), _scene(2)
        prints = {
            "/r/a1.tif": fingerprint(_rescan(a, 0, 0, 0.05, 1)),
            "/r/a2.tif": fingerprint(_rescan(a, 6, -9, 0.05, 2)),
            "/r/a3.tif": fingerprint(_rescan(a, -5, 7, 0.05, 3)),
            "/r/b1.tif": fingerprint(_rescan(b, 0, 0, 0.01, 4)),
        }
        groups = find_groups(prints)
        assert [g.paths for g in groups] == [("/r/a1.tif", "/r/a2.tif", "/r/a3.tif")]
        assert not groups[0].same_scan

    def test_a_resized_copy_is_the_same_scan(self):
        scan = _rescan(_scene(3), 0, 0, 0.01, 1)
        copy = cv2.resize(scan, (scan.shape[1] // 2, scan.shape[0] // 2), interpolation=cv2.INTER_AREA)
        groups = find_groups({"/r/x.tif": fingerprint(scan), "/r/x.jpg": fingerprint(copy)})
        assert len(groups) == 1 and groups[0].same_scan

    def test_exposures_of_one_bracket_stay_apart(self):
        scan = _toned(_rescan(_scene(5), 0, 0, 0.005, 1))
        for encode in (lambda x: x, _display_u8):
            for ev in (-2, -1, 1, 2):
                other = np.clip(scan * 2.0**ev, 0, 1)
                assert find_groups({"/r/a.tif": fingerprint(encode(scan)), "/r/b.tif": fingerprint(encode(other))}) == [], ev

    def test_rescans_a_little_apart_in_level_still_group(self):
        scene = _scene(6)
        a = _toned(_rescan(scene, 0, 0, 0.01, 1))
        b = _toned(_rescan(scene, 4, -3, 0.01, 2)) * 1.1
        assert len(find_groups({"/r/a.tif": fingerprint(_display_u8(a)), "/r/b.tif": fingerprint(_display_u8(b))})) == 1

    def test_a_gamma_encoded_copy_is_the_same_scan(self):
        scan = _toned(_rescan(_scene(7), 0, 0, 0.005, 1))
        linear = (scan * 65535).astype(np.uint16)
        groups = find_groups({"/r/x.tif": fingerprint(linear), "/r/x.jpg": fingerprint(_display_u8(scan))})
        assert len(groups) == 1 and groups[0].same_scan

    def test_thin_frames_that_share_only_the_holder_and_the_lamp_stay_apart(self):
        """A thin negative's picture is far weaker than the holder's edge and the lamp's falloff."""

        def thin(seed, noise_seed):
            picture = _scene(seed)
            h, w = picture.shape
            y, x = np.mgrid[0:h, 0:w]
            falloff = 1.0 - 0.8 * ((x / w - 0.5) ** 2 + (y / h - 0.5) ** 2)
            scan = (0.4 + 0.05 * (picture - picture.mean())) * falloff
            scan = scan + np.random.default_rng(noise_seed).normal(0, 0.001, scan.shape)
            for edge in (np.s_[:45], np.s_[-45:], np.s_[:, :45], np.s_[:, -45:]):
                scan[edge] = 0.01
            return fingerprint(scan.astype(np.float32))

        prints = {f"/r/{i}.tif": thin(i, 100 + i) for i in range(10, 16)}
        prints["/r/10b.tif"] = thin(10, 200)
        assert [g.paths for g in find_groups(prints)] == [("/r/10.tif", "/r/10b.tif")]

    def test_a_chain_of_matches_does_not_join_its_ends(self):
        matches = {("a", "b"): 0.99, ("b", "c"): 0.97}
        with patch("negpy.services.assets.duplicates.match_score", side_effect=lambda p, q: matches.get((p, q), -1.0)):
            assert [g.paths for g in find_groups({"a": "a", "b": "b", "c": "c"})] == [("a", "b")]

    def test_a_rescan_with_a_narrower_field_still_groups(self):
        scene = _scene(8)
        scan = _rescan(scene, 0, 0, 0.01, 1)
        for width in (0.98, 0.96):
            narrow = _rescan(scene, 0, 0, 0.01, 2)[:, : int(scan.shape[1] * width)]
            assert len(find_groups({"/r/a.tif": fingerprint(scan), "/r/b.tif": fingerprint(narrow)})) == 1, width

    def test_stop_ends_the_grouping(self):
        prints = {f"/r/{i}.tif": fingerprint(_rescan(_scene(i), 0, 0, 0.01, i)) for i in (1, 2)}
        with pytest.raises(InterruptedError):
            find_groups(prints, lambda: True)

    def test_a_different_crop_shape_never_matches(self):
        scan = _rescan(_scene(4), 0, 0, 0.01, 1)
        assert find_groups({"/r/a.tif": fingerprint(scan), "/r/b.tif": fingerprint(scan[:, :300])}) == []


class TestReviewDefaults:
    def test_rescans_stack_and_copies_or_mixed_types_reject(self):
        from negpy.desktop.view.widgets.duplicates_dialog import default_action

        assert default_action(DuplicateGroup(("/r/a.tif", "/r/b.tif"), 0.97)) == "stack"
        assert default_action(DuplicateGroup(("/r/a.tif", "/r/b.tif"), 0.999)) == "reject"
        assert default_action(DuplicateGroup(("/r/a.tif", "/r/a.jpg"), 0.97)) == "reject"

    def test_scans_at_two_resolutions_are_not_averaged_by_default(self, tmp_path):
        from negpy.desktop.view.widgets.duplicates_dialog import default_action

        low, high = tmp_path / "a.tif", tmp_path / "b.tif"
        low.write_bytes(b"x" * 100)
        high.write_bytes(b"x" * 400)
        assert default_action(DuplicateGroup((str(low), str(high)), 0.97)) == "reject"

    def test_keeps_the_largest_file(self, tmp_path):
        from negpy.desktop.view.widgets.duplicates_dialog import default_keep

        small, big = tmp_path / "a.jpg", tmp_path / "a.tif"
        small.write_bytes(b"x" * 10)
        big.write_bytes(b"x" * 100)
        assert default_keep([str(small), str(big)]) == str(big)


class TestWorker:
    def test_a_failure_reports_an_error_so_the_batch_ends(self):
        worker = DuplicateWorker()
        errors, found = [], []
        worker.error.connect(errors.append)
        worker.found.connect(found.append)
        with patch("negpy.desktop.workers.duplicates.find_groups", side_effect=RuntimeError("boom")):
            worker.run(())
        assert len(errors) == 1 and "boom" in errors[0] and not found

    def test_a_frame_that_cannot_be_measured_is_left_out(self):
        worker = DuplicateWorker()
        found = []
        worker.found.connect(found.append)
        with (
            patch("negpy.desktop.workers.duplicates.decode_bounded_source_preview", return_value=np.zeros((4, 4, 3), np.uint8)),
            patch("negpy.desktop.workers.duplicates.fingerprint", side_effect=ValueError("degenerate")),
        ):
            worker.run(("/r/a.tif", "/r/b.tif"))
        assert found == [[]]

    def test_the_controller_releases_the_batch_on_an_error(self):
        from negpy.desktop.controller import AppController

        ctrl = MagicMock()
        AppController._on_duplicates_error.__get__(ctrl)("Find Duplicates failed: boom")
        ctrl._end_batch.assert_called_once_with("duplicates")


class TestDecisions:
    def _controller(self, files):
        from negpy.desktop.controller import AppController

        ctrl = MagicMock()
        ctrl._active_batch = None
        ctrl.state.uploaded_files = files
        ctrl.stack_frames.return_value = True
        ctrl.session.mark_paths.return_value = 1
        ctrl._trash_frames = AppController._trash_frames.__get__(ctrl)
        return ctrl, AppController.apply_duplicate_decisions.__get__(ctrl)

    def test_each_action_reaches_the_frames_not_kept(self, tmp_path):
        trash_me = tmp_path / "c2.tif"
        trash_me.write_bytes(b"x")
        kept = tmp_path / "c1.tif"
        kept.write_bytes(b"x")
        ctrl, apply = self._controller([{"path": str(kept), "hash": "c1"}, {"path": str(trash_me), "hash": "c2"}])
        with patch("negpy.desktop.controller.move_to_trash", return_value="") as moved:
            apply(
                [
                    (("/r/a1.tif", "/r/a2.tif"), "/r/a2.tif", "stack"),
                    (("/r/b1.tif", "/r/b2.tif"), "/r/b1.tif", "reject"),
                    ((str(kept), str(trash_me)), str(kept), "trash"),
                    (("/r/d1.tif", "/r/d2.tif"), "/r/d1.tif", "skip"),
                ]
            )
        ctrl.stack_frames.assert_called_once_with(["/r/a1.tif", "/r/a2.tif"], reference="/r/a2.tif")
        ctrl.session.mark_paths.assert_called_once_with(["/r/b2.tif"], "excluded")
        moved.assert_called_once_with(str(trash_me))
        ctrl.session.remove_files.assert_called_once_with([1])

    def test_a_file_the_trash_refuses_stays_loaded(self, tmp_path):
        keep, stuck = tmp_path / "a.tif", tmp_path / "b.tif"
        keep.write_bytes(b"x")
        stuck.write_bytes(b"x")
        ctrl, apply = self._controller([{"path": str(keep), "hash": "a"}, {"path": str(stuck), "hash": "b"}])
        with patch("negpy.desktop.controller.move_to_trash", return_value="locked"):
            apply([((str(keep), str(stuck)), str(keep), "trash")])
        ctrl.session.remove_files.assert_called_once_with([])
        assert "locked" in ctrl.set_status.call_args.args[0]
