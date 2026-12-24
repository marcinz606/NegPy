"""Stack Scans: rescans of one frame averaged through the HDR merge at ratio 1.0, placed on
the reference's canvas, keeping the autos a bracket switches off."""

from dataclasses import replace
from unittest.mock import MagicMock, patch

import cv2
import negpy_core
import numpy as np
import pytest
import tifffile

from negpy.desktop.session import composite_summary, resolve_asset_hdr
from negpy.domain.models import WorkspaceConfig
from negpy.features.hdr import placement
from negpy.features.hdr.logic import _place, merge_providers
from negpy.features.hdr.models import HdrConfig, hdr_bracket, hdr_hash, hdr_name
from negpy.services.assets.composites import composite_entry
from negpy.services.rendering.image_processor import ImageProcessor


def _picture(seed=0, h=900, w=1300):
    """A picture with detail at every size, as film has."""
    noise = np.random.default_rng(seed).normal(0, 1, (h, w)).astype(np.float32)
    sum_ = sum(cv2.GaussianBlur(noise, (0, 0), k) * k for k in (1.2, 3, 8, 25, 60))
    return np.clip(0.4 + 0.12 * (sum_ - sum_.mean()) / sum_.std(), 0.02, 0.85).astype(np.float32)


def _scan(scene, y0, x0, h, w, noise, seed):
    rng = np.random.default_rng(seed)
    crop = scene[y0 : y0 + h, x0 : x0 + w] + rng.normal(0, noise, (h, w)).astype(np.float32)
    return np.repeat(crop[..., None], 3, 2).astype(np.float32)


class TestStackMerge:
    def test_rescans_of_other_sizes_are_placed_and_averaged(self):
        scene = _picture()
        ref = _scan(scene, 40, 40, 800, 1200, 0.02, 1)
        others = [_scan(scene, 52, 30, 790, 1220, 0.02, 2), _scan(scene, 30, 50, 812, 1180, 0.02, 3)]
        merged = merge_providers([lambda f=f: f for f in [ref, *others]], [1.0, 1.0, 1.0], stack=True)
        assert merged.shape == ref.shape
        truth = scene[40:840, 40:1240]
        inner = np.s_[40:-40, 40:-40]
        assert np.abs(merged[..., 0] - truth)[inner].mean() < 0.7 * np.abs(ref[..., 0] - truth)[inner].mean()

    def test_canvas_a_scan_does_not_reach_takes_only_the_scans_that_do(self):
        scene = _picture()
        ref = _scan(scene, 40, 40, 800, 1200, 0.0, 1)
        narrow = _scan(scene, 40, 40, 800, 1130, 0.0, 2) * 0.9
        merged = merge_providers([lambda: ref, lambda: narrow], [1.0, 1.0], stack=True)
        np.testing.assert_allclose(merged[:, 1140:], ref[:, 1140:], atol=1e-6)
        assert np.abs(merged - 0.95 * ref)[40:-40, 40:1100].mean() < 0.005

    @pytest.mark.parametrize("scale", [0.5, 0.9, 0.95, 1.05, 1.11, 2.0])
    def test_a_scan_at_another_resolution_and_crop_lines_up(self, scale):
        scene = _picture()
        ref = np.repeat(scene[30:830, 40:1240, None], 3, 2)
        crop = scene[36:836, 52:1230]
        size = (round(crop.shape[1] * scale), round(crop.shape[0] * scale))
        other = np.repeat(cv2.resize(crop, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)[..., None], 3, 2)
        placed = _place(negpy_core.mean_channels(ref), other)
        assert placed is not None
        inner = np.s_[60:-60, 60:-60, 1]
        wrong = np.abs(np.roll(ref, 1, axis=1) - ref)[inner].mean()
        assert np.abs(placed - ref)[inner].mean() < 0.7 * wrong

    def test_a_scan_of_another_frame_is_left_out(self):
        """Two frames in one holder: its edge is the strongest thing they share."""

        def framed(seed):
            scan = _picture(seed)[30:830, 40:1240].copy()
            for edge in (np.s_[:60], np.s_[-60:], np.s_[:, :60], np.s_[:, -60:]):
                scan[edge] = 0.01
            return np.repeat(scan[..., None], 3, 2)

        ref, left_out = framed(0), []
        merged = merge_providers([lambda: ref, lambda: framed(1)], [1.0, 1.0], stack=True, left_out=left_out)
        np.testing.assert_allclose(merged, ref, atol=1e-6)
        assert left_out == [1]

    def test_a_second_shot_of_one_scene_is_left_out(self):
        """The picture agrees, the grain does not."""
        scene = cv2.GaussianBlur(_picture(), (0, 0), 6)[30:830, 40:1240]

        def shot(seed):
            grain = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, scene.shape).astype(np.float32), (0, 0), 1.2)
            return np.repeat(np.clip(scene * (1 + 0.15 * grain), 0.001, 1)[..., None], 3, 2)

        one, two = shot(1), shot(2)
        gray = negpy_core.mean_channels(one)
        assert _place(gray, two) is None
        noise = np.random.default_rng(3).normal(0, 0.002, one.shape).astype(np.float32)
        assert _place(gray, one + noise) is not None

    def test_a_scan_that_fits_only_when_stretched_is_left_out(self):
        ref = np.repeat(_picture()[30:830, 40:1240, None], 3, 2)
        gray = negpy_core.mean_channels(ref)
        for stretch, joins in ((1.008, True), (1.035, False)):
            size = (round(1200 * stretch), 800)
            assert (_place(gray, cv2.resize(ref, size, interpolation=cv2.INTER_CUBIC)) is not None) == joins, stretch

    def test_noise_does_not_part_the_preview_and_the_export(self):
        scene = _picture(h=2000, w=3000)

        def noisy(seed):
            noise = np.random.default_rng(seed).normal(0, 0.3, scene.shape).astype(np.float32)
            return np.clip(scene * (1 + noise), 0, 1).astype(np.float32)

        scans = noisy(1), noisy(2)
        grain = placement.measure(*scans)[1]
        through_preview = placement.measure(*(placement.shrink(s, 1600) for s in scans))[1]
        assert abs(grain - through_preview) < 0.05

    def test_a_preview_and_a_full_size_scan_take_one_placement(self):
        scene = _picture(h=1700, w=2500)
        ref, mov = scene[40:1640, 40:2440], scene[52:1640, 60:2440]
        *full, full_matrix = placement.measure(ref.copy(), mov.copy())
        half = [cv2.resize(p, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for p in (ref, mov)]
        *small, small_matrix = placement.measure(*half)
        np.testing.assert_allclose(small, full, atol=0.05)
        corner = np.array([200.0, 1400.0, 1.0])
        at_half = small_matrix @ [(200.0 - 0.5) / 2, (1400.0 - 0.5) / 2, 1.0]
        np.testing.assert_allclose(full_matrix @ corner, 2 * at_half + 0.5, atol=0.5)

    def test_the_export_merges_each_scan_upright(self, tmp_path):
        """A scan can be turned and carry the tag that puts it upright."""
        scene = (_picture()[30:830, 40:1240] * 65535).astype(np.uint16)
        paths = []
        for name, turned, tag in (("a", scene, 1), ("b", np.rot90(scene, 1), 6), ("c", np.rot90(scene, 1), 6)):
            path = str(tmp_path / f"{name}.tif")
            pixels = np.ascontiguousarray(np.repeat(turned[..., None], 3, 2))
            tifffile.imwrite(path, pixels, photometric="rgb", extratags=[(274, "H", 1, tag, True)])
            paths.append(path)
        for ref, other in ((paths[0], paths[1]), (paths[1], paths[0]), (paths[1], paths[2])):
            hdr = HdrConfig(hdr_enabled=True, hdr_paths=(other,), hdr_ratios=(1.0, 1.0), hdr_stack=True)
            alone = ImageProcessor()._decode_oriented_f32(ref, WorkspaceConfig())[0]
            with patch("negpy.features.hdr.logic.logger.warning") as warned:
                merged = ImageProcessor()._decode_oriented_f32(ref, replace(WorkspaceConfig(), hdr=hdr))[0]
            warned.assert_not_called()
            assert merged.shape == alone.shape == (800, 1200, 3)
            assert np.abs(merged - alone)[40:-40, 40:-40].mean() < 0.005


class TestStackConfig:
    def test_a_stack_keeps_the_autos_and_a_bracket_does_not(self):
        base = WorkspaceConfig()
        autos = replace(base.exposure, auto_exposure=True, auto_normalize_contrast=True)
        stack = HdrConfig(hdr_enabled=True, hdr_paths=("/b.tif",), hdr_ratios=(1.0, 1.0), hdr_stack=True)
        bracket = replace(stack, hdr_stack=False)
        assert WorkspaceConfig(exposure=autos, hdr=stack).exposure.auto_exposure
        assert not WorkspaceConfig(exposure=autos, hdr=bracket).exposure.auto_exposure
        assert not hdr_bracket(stack) and hdr_bracket(bracket)

    def test_a_stack_keeps_highlight_reconstruction_and_a_bracket_does_not(self):
        base = WorkspaceConfig()
        process = replace(base.process, highlight_reconstruction=2)
        stack = HdrConfig(hdr_enabled=True, hdr_paths=("/b.tif",), hdr_ratios=(1.0, 1.0), hdr_stack=True)
        assert WorkspaceConfig(process=process, hdr=stack).process.highlight_reconstruction == 2
        assert WorkspaceConfig(process=process, hdr=replace(stack, hdr_stack=False)).process.highlight_reconstruction == 0

    def test_flat_round_trip(self):
        cfg = WorkspaceConfig(hdr=HdrConfig(hdr_enabled=True, hdr_paths=("/b.tif",), hdr_ratios=(1.0, 1.0), hdr_stack=True))
        assert WorkspaceConfig.from_flat_dict(cfg.to_dict()).hdr.hdr_stack


class TestStackAsset:
    def _asset(self):
        return {
            "path": "/r/a.tif",
            "hash": hdr_hash(["h1", "h2", "h3"], stack=True),
            "hdr_paths": ("/r/b.tif", "/r/c.tif"),
            "hdr_ratios": (1.0, 1.0, 1.0),
            "hdr_stack": True,
        }

    def test_name_hash_and_summary_say_stack(self):
        asset = self._asset()
        assert hdr_name(["/r/a.tif", "/r/b.tif", "/r/c.tif"], stack=True) == "a +2 (Stack)"
        assert asset["hash"].endswith("#stack") and asset["hash"].split("#")[0] == hdr_hash(["h1", "h2", "h3"]).split("#")[0]
        assert composite_summary(asset) == "Stack of 3 scans"

    def test_the_flag_reaches_the_config_and_the_store(self):
        asset = self._asset()
        assert resolve_asset_hdr(WorkspaceConfig(), asset).hdr.hdr_stack
        assert composite_entry(asset)["stack"] is True


class TestStackFrames:
    def _controller(self, files):
        from negpy.desktop.controller import AppController

        ctrl = MagicMock()
        ctrl.state.uploaded_files = files
        ctrl._composite_process_mode.return_value = "C41"
        ctrl._batch_busy.return_value = False
        ctrl.session.seed_stack.side_effect = lambda ref, stack: stack
        return ctrl, AppController.stack_frames.__get__(ctrl)

    def test_builds_a_stack_on_the_chosen_reference(self):
        files = [{"path": f"/r/{n}.tif", "hash": f"h{n}"} for n in "abc"]
        ctrl, stack = self._controller(files)
        assert stack(["/r/a.tif", "/r/b.tif", "/r/c.tif"], reference="/r/b.tif")
        indices, composite = ctrl.session.apply_composite.call_args.args
        assert sorted(indices) == [0, 1, 2]
        assert composite["path"] == "/r/b.tif"
        assert composite["hdr_paths"] == ("/r/a.tif", "/r/c.tif")
        assert composite["hdr_ratios"] == (1.0, 1.0, 1.0)
        assert composite["hdr_stack"] is True
        assert composite["name"] == "a +2 (Stack)"

    def test_waits_for_a_running_batch(self):
        ctrl, stack = self._controller([{"path": f"/r/{n}.tif", "hash": f"h{n}"} for n in "ab"])
        ctrl._batch_busy.return_value = True
        assert not stack(["/r/a.tif", "/r/b.tif"])
        ctrl.session.apply_composite.assert_not_called()

    def test_refuses_a_composite_or_a_lone_frame(self):
        ctrl, stack = self._controller([{"path": "/r/a.tif", "hash": "h", "hdr_paths": ("/r/x.tif",)}, {"path": "/r/b.tif", "hash": "g"}])
        assert not stack(["/r/a.tif", "/r/b.tif"])
        assert not stack(["/r/b.tif"])
        ctrl.session.apply_composite.assert_not_called()


class TestStackElsewhere:
    def _controller(self, files):
        from negpy.desktop.controller import AppController

        ctrl = MagicMock()
        ctrl.state.uploaded_files = files
        ctrl.state.selected_indices = list(range(len(files)))
        ctrl._batch_busy.return_value = False
        return ctrl, AppController

    def test_stitch_refuses_a_stack(self):
        files = [{"path": "/r/a.tif", "hash": "s", "hdr_paths": ("/r/b.tif",), "hdr_stack": True}, {"path": "/r/c.tif", "hash": "c"}]
        ctrl, cls = self._controller(files)
        cls.request_stitch_selected.__get__(ctrl)()
        ctrl.stitch_requested.emit.assert_not_called()
        assert "stacked" in ctrl.set_status.call_args.args[0]

    def test_merge_to_tiff_names_a_stack_as_a_stack(self):
        files = [{"name": "a +1 (Stack)", "path": "/r/a.tif", "hash": "s", "hdr_paths": ("/r/b.tif",), "hdr_stack": True}]
        ctrl, cls = self._controller(files)
        mergeable, skipped = cls.frame_merge_plan.__get__(ctrl)()
        assert mergeable == [] and skipped == ["a +1 (Stack): a stack cannot merge"]
