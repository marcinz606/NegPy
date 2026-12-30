"""Tests for content-based Auto Orient and Orient After Crop."""

from __future__ import annotations

from dataclasses import replace
import os
import threading
from types import SimpleNamespace
from typing import Optional, Sequence
from unittest.mock import MagicMock, patch

import numpy as np
from photo_upright import MODELS, OrientPrediction, auto_orient
from photo_upright._predict import decide
from PIL import Image
import pytest
import tifffile

from conftest import FakeRepo
from negpy.desktop import headless, main
from negpy.desktop.controller import AppController, _found_upright
from negpy.desktop.headless import render_config
from negpy.desktop.launch import parse_launch_args
from negpy.desktop.session import AppState, DesktopSessionManager
from negpy.desktop.sticky import STICKY_ROWS_KEY, migrate_orient_after_crop_sticky_row
from negpy.desktop.workers import render as render_module
from negpy.desktop.workers.render import (
    BatchAutoCropInput,
    BatchAutoCropResult,
    BatchAutoCropTask,
    BatchAutoCropWorker,
    BatchOrientInput,
    BatchOrientResult,
    BatchOrientTask,
    BatchOrientWorker,
)
from negpy.domain.models import WorkspaceConfig
from negpy.domain.types import AppConfig
from negpy.features.geometry import orient
from negpy.features.geometry.batch_autocrop import CropEvidence, ResolvedCrop
from negpy.features.geometry.logic import BORDER_SIDES, autocrop_detection_key, rotate_geometry_and_analysis, rotate_normalized_rect
from negpy.features.geometry.models import AutocropMode, GeometryConfig, orients_on_arm, with_auto_crop
from negpy.features.geometry.orient import (
    linear_crop_to_positive_u8,
    orient_model_available,
    orient_model_path,
    orient_prediction_for_linear,
    orient_turns_for_linear,
    predict_upright_linear,
    prepare_orient_positive,
    use_saved_orient_model,
    upright_rotation,
)
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.image.logic import apply_exif_orientation, calculate_file_hash
from negpy.kernel.system.override import OverrideConfig
from negpy.services.assets import orient_model
from negpy.services.rendering.image_processor import ArmedCrop, _resolve_armed_autocrop
from negpy.services.rendering.preview_manager import PreviewManager


def _sky_ground_positive(h: int = 160, w: int = 240) -> np.ndarray:
    """Synthetic positive image whose top half is bright blue sky and bottom half is dark textured ground."""
    rng = np.random.default_rng(7)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[: h // 2] = (170, 205, 245)
    img[h // 2 :] = (45, 70, 35)
    noise = rng.integers(-12, 13, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _sky_ground_negative_linear(h: int = 160, w: int = 240) -> np.ndarray:
    """Linear C-41 negative of `_sky_ground_positive` (dense sky at top, thin ground at bottom)."""
    pos = _sky_ground_positive(h, w).astype(np.float32) / 255.0
    # Invert in density with an orange-mask offset so R > G > B in transmittance.
    trans = np.power(10.0, -(0.2 + 1.2 * pos))
    trans[:, :, 0] *= 0.85
    trans[:, :, 1] *= 0.55
    trans[:, :, 2] *= 0.35
    return np.ascontiguousarray(np.clip(trans, 1e-3, 1.0), dtype=np.float32)


def _mock_gravity_runner(batch: np.ndarray) -> np.ndarray:
    """Deterministic 4-class oracle on foveated `(6, 288, 288)` views: locates the active
    non-zero letterbox region in periphery channels `0..2` and scores which side is brightest:
    bright top -> class 0 (upright), bright right -> class 1 (needs 1 CCW turn),
    bright bottom -> class 2 (needs 2 CCW turns), bright left -> class 3 (needs 3 CCW turns)."""
    logits = np.zeros((batch.shape[0], 4), dtype=np.float32)
    for i, view in enumerate(batch):
        periph = view[:3]
        mask = np.any(np.abs(periph) > 1e-5, axis=0)
        ys = np.where(mask.any(axis=1))[0]
        xs = np.where(mask.any(axis=0))[0]
        sub = periph[:, ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1] if (len(ys) and len(xs)) else periph
        lum = sub.mean(axis=0)
        h, w = lum.shape
        scores = np.array(
            [
                lum[: max(1, h // 3), :].mean(),  # top bright -> upright (0 turns needed)
                lum[:, w - max(1, w // 3) :].mean(),  # right bright -> rotated 90 CW, needs 1 CCW turn
                lum[h - max(1, h // 3) :, :].mean(),  # bottom bright -> upside down, needs 2 CCW turns
                lum[:, : max(1, w // 3)].mean(),  # left bright -> rotated 90 CCW, needs 3 CCW turns
            ],
            dtype=np.float32,
        )
        logits[i] = scores * 6.0
    return logits


def test_orient_prediction_for_linear_returns_none_when_inference_fails() -> None:
    def broken(_b: np.ndarray) -> np.ndarray:
        raise RuntimeError("session failed to load")

    neg = _sky_ground_negative_linear()
    geo = WorkspaceConfig().geometry
    assert orient_prediction_for_linear(neg, geo, ProcessMode.C41, run_logits=broken) is None
    assert orient_turns_for_linear(neg, geo, ProcessMode.C41, run_logits=broken) == 0
    with patch("negpy.features.geometry.orient.orient_model_available", return_value=False):
        assert orient_prediction_for_linear(neg, geo, ProcessMode.C41) is None


def _film_mode_prediction(set_to: ProcessMode, sure_in: Sequence[ProcessMode]) -> tuple[OrientPrediction, list[str]]:
    """The answer for a scan detected as a color negative under Film Mode *set_to*, from a model that is
    sure in the *sure_in* modes alone, one turn per mode, and the modes it was shown."""
    shown: list[str] = []

    def positive(_src, _geo, mode, _rect=None) -> np.ndarray:
        shown.append(mode)
        return np.full((8, 8, 3), list(ProcessMode).index(ProcessMode(mode)), dtype=np.uint8)

    def predict(pos: np.ndarray, **_kw) -> OrientPrediction:
        i = int(pos[0, 0, 0])
        return OrientPrediction(i + 1, 0.9, 0.8) if list(ProcessMode)[i] in sure_in else OrientPrediction(0, 0.4, 0.05, unsure=True)

    with (
        patch("negpy.features.geometry.orient.prepare_orient_positive", side_effect=positive),
        patch("negpy.features.geometry.orient.auto_orient", side_effect=predict),
        patch("negpy.features.geometry.orient.detect_process_mode", return_value=ProcessMode.C41),
    ):
        return predict_upright_linear(_sky_ground_negative_linear(), WorkspaceConfig().geometry, set_to), shown


def test_a_doubt_under_a_wrong_film_mode_is_settled_in_the_detected_one() -> None:
    pred, shown = _film_mode_prediction(ProcessMode.E6, sure_in=[ProcessMode.C41])
    assert shown == [ProcessMode.E6, ProcessMode.C41]
    assert not pred.unsure and pred.turns_ccw == list(ProcessMode).index(ProcessMode.C41) + 1


def test_the_set_film_mode_decides_whenever_it_is_sure() -> None:
    pred, shown = _film_mode_prediction(ProcessMode.E6, sure_in=[ProcessMode.E6, ProcessMode.C41])
    assert shown == [ProcessMode.E6]  # no second look, so no second model run either
    assert pred.turns_ccw == list(ProcessMode).index(ProcessMode.E6) + 1


def test_a_doubt_in_both_film_types_or_in_the_detected_one_stays_a_doubt() -> None:
    assert _film_mode_prediction(ProcessMode.E6, sure_in=[])[0].unsure
    pred, shown = _film_mode_prediction(ProcessMode.C41, sure_in=[])
    assert pred.unsure and shown == [ProcessMode.C41]


@pytest.mark.parametrize("flip_h", [False, True])
@pytest.mark.parametrize("flip_v", [False, True])
@pytest.mark.parametrize("initial_turn", [0, 1, 2, 3])
def test_orient_turns_for_linear_is_idempotent_under_flips(flip_h: bool, flip_v: bool, initial_turn: int) -> None:
    neg = _sky_ground_negative_linear()
    if initial_turn:
        neg = np.rot90(neg, k=-initial_turn)
    geo = WorkspaceConfig().geometry
    geo = replace(geo, flip_horizontal=flip_h, flip_vertical=flip_v)

    turns = orient_turns_for_linear(neg, geo, ProcessMode.C41, run_logits=_mock_gravity_runner)
    turned_geo, _ = rotate_geometry_and_analysis(geo, None, turns)
    second = orient_turns_for_linear(neg, turned_geo, ProcessMode.C41, run_logits=_mock_gravity_runner)
    assert second == 0


def test_linear_crop_to_positive_handles_c41_bw_and_slide() -> None:
    neg = _sky_ground_negative_linear(80, 120)
    c41 = linear_crop_to_positive_u8(neg, ProcessMode.C41)
    assert c41.dtype == np.uint8 and c41[:30].mean() > c41[-30:].mean()

    bw = linear_crop_to_positive_u8(neg, ProcessMode.BW)
    assert np.array_equal(bw[:, :, 0], bw[:, :, 1]) and np.array_equal(bw[:, :, 1], bw[:, :, 2])
    assert bw[:30].mean() > bw[-30:].mean()

    slide_lin = np.power(_sky_ground_positive(80, 120).astype(np.float32) / 255.0, 2.2)
    e6 = linear_crop_to_positive_u8(slide_lin, ProcessMode.E6)
    assert e6[:30].mean() > e6[-30:].mean()


@pytest.mark.parametrize("cropped", [True, False])
def test_prepare_orient_positive_strips_crop_border_before_stretching(cropped: bool) -> None:
    # Surround a rotated negative with a bright lightbox border that would invert to black at the top
    # and bias an uncropped detector; crop_rect isolates the inner picture. Without a crop, the film is found.
    inner = np.rot90(_sky_ground_negative_linear(100, 140), k=-1)
    canvas = np.full((180, 200, 3), 0.98, dtype=np.float32)
    canvas[20:160, 50:150] = inner
    rect = (50 / 200, 20 / 180, 150 / 200, 160 / 180) if cropped else None
    pos = prepare_orient_positive(canvas, WorkspaceConfig().geometry, ProcessMode.C41, crop_rect=rect)
    assert pos.shape[0] < 170 and pos.shape[1] < 150
    assert auto_orient(pos, run_logits=_mock_gravity_runner).turns_ccw == 1


def test_rotate_geometry_and_analysis_keeps_a_valid_auto_crop_key() -> None:
    base = WorkspaceConfig().geometry
    auto = replace(base, crop_from_auto=True, crop_rect=(0.1, 0.2, 0.9, 0.8))
    auto = replace(auto, crop_detect_key=autocrop_detection_key(auto))

    turned, _ = rotate_geometry_and_analysis(auto, None, 1)
    assert turned.crop_rect == rotate_normalized_rect((0.1, 0.2, 0.9, 0.8), 1)
    assert turned.crop_detect_key == autocrop_detection_key(turned)


def test_a_film_edge_crop_loses_its_rebate_before_the_model_looks() -> None:
    """A FILM crop goes to the film's edge, and the lettering there reads along the film, not upright."""
    scan = _sky_ground_negative_linear(400, 600)
    base = replace(WorkspaceConfig().geometry, crop_from_auto=True)
    shapes = {
        mode: prepare_orient_positive(scan, replace(base, autocrop_mode=mode), ProcessMode.C41, crop_rect=(0.1, 0.1, 0.9, 0.9)).shape
        for mode in (AutocropMode.IMAGE, AutocropMode.FILM)
    }
    assert shapes[AutocropMode.FILM][0] < shapes[AutocropMode.IMAGE][0] and shapes[AutocropMode.FILM][1] < shapes[AutocropMode.IMAGE][1]


def test_armed_orient_after_crop_crops_then_turns_once() -> None:
    img = np.zeros((60, 80, 3), dtype=np.float32)
    base = WorkspaceConfig()
    armed = replace(
        base,
        geometry=replace(base.geometry, crop_from_auto=True, autocrop_orient=True),
        process=replace(base.process, analysis_rect=(0.2, 0.1, 0.8, 0.5)),
    )

    with (
        patch("negpy.services.rendering.image_processor.resolve_autocrop_rect", return_value=(0.1, 0.2, 0.9, 0.8)),
        patch("negpy.services.rendering.image_processor.orient_turns_for_linear", return_value=1) as orient_mock,
    ):
        settings, resolved = _resolve_armed_autocrop(img, armed)
        # Calling a second time (as export does) must not re-run orientation or crop detection.
        again, again_resolved = _resolve_armed_autocrop(img, settings)

    orient_mock.assert_called_once()
    assert orient_mock.call_args.kwargs["crop_rect"] == (0.1, 0.2, 0.9, 0.8)  # the model sees the cropped picture
    assert again_resolved is None and again == settings
    assert resolved is not None
    assert resolved.oriented and resolved.turn == 1
    assert resolved.key == autocrop_detection_key(settings.geometry)  # else the crop would never be stored
    assert settings.geometry.rotation == 1
    assert settings.geometry.autocrop_oriented
    assert settings.geometry.crop_rect == rotate_normalized_rect((0.1, 0.2, 0.9, 0.8), 1)
    assert settings.geometry.crop_detect_key == autocrop_detection_key(settings.geometry)
    assert settings.process.analysis_rect == rotate_normalized_rect((0.2, 0.1, 0.8, 0.5), 1)


@pytest.mark.parametrize("rotation", [2, 0])  # 0: turned back by hand
def test_orient_after_crop_leaves_a_manually_rotated_frame_alone(rotation: int) -> None:
    img = np.zeros((60, 80, 3), dtype=np.float32)
    base = WorkspaceConfig()
    rotated = replace(base, geometry=replace(base.geometry, autocrop_orient=True, rotation=rotation, rotated_by_hand=not rotation))
    armed = with_auto_crop(rotated, True)
    assert not orients_on_arm(armed.geometry)

    with (
        patch("negpy.services.rendering.image_processor.resolve_autocrop_rect", return_value=(0.1, 0.2, 0.9, 0.8)),
        patch("negpy.services.rendering.image_processor.orient_turns_for_linear") as orient_mock,
    ):
        settings, resolved = _resolve_armed_autocrop(img, armed)

    orient_mock.assert_not_called()
    assert resolved is not None and not resolved.oriented and resolved.turn == 0
    assert settings.geometry.rotation == rotation
    assert not with_auto_crop(settings, True).geometry.autocrop_oriented


@pytest.mark.parametrize("by_hand", [False, True])  # True: turned there and back while it rendered
def test_freeze_resolved_auto_crop_persists_orient_turn_without_re_rendering(by_hand: bool) -> None:
    controller = AppController.__new__(AppController)
    session = MagicMock(spec=DesktopSessionManager)
    state = AppState()
    armed_geo = replace(state.config.geometry, crop_from_auto=True, autocrop_orient=True)
    state.current_file_hash = "ha"
    controller._orient_unseen = {"ha", "hb"}
    state.config = replace(
        state.config,
        geometry=replace(armed_geo, rotated_by_hand=by_hand),
        process=replace(state.config.process, analysis_rect=(0.1, 0.2, 0.5, 0.6)),
    )
    session.state = state
    controller.session = session
    controller.state = state
    controller._carry_render_identity = MagicMock()
    controller.config_updated = MagicMock()
    controller.request_render = MagicMock()

    turned_geo, _ = rotate_geometry_and_analysis(replace(armed_geo, autocrop_oriented=True), None, 3)
    expected_rect = rotate_normalized_rect((0.1, 0.2, 0.9, 0.8), 3)
    key = autocrop_detection_key(turned_geo)
    metrics = {"autocrop_resolved": ArmedCrop(expected_rect, key, None, False, 3, True)}

    AppController._freeze_resolved_auto_crop(controller, metrics)

    if by_hand:
        session.update_config.assert_not_called()
        session.store_upright.assert_not_called()
        return
    session.store_upright.assert_called_once_with({"ha": 3})
    assert controller._orient_unseen == {"hb"}
    saved = session.update_config.call_args.args[0]
    assert saved.geometry.rotation == 3
    assert saved.geometry.autocrop_oriented
    assert saved.geometry.crop_rect == expected_rect
    assert saved.geometry.crop_detect_key == key
    assert saved.process.analysis_rect == rotate_normalized_rect((0.1, 0.2, 0.5, 0.6), 3)
    assert session.update_config.call_args.kwargs["record_history"] is False
    controller.request_render.assert_not_called()


@pytest.mark.parametrize(("mirror", "fails", "turns"), [(False, False, 1), (True, False, 3), (False, True, 0)])
def test_batch_autocrop_worker_pools_roll_crop_before_orienting(mirror: bool, fails: bool, turns: int) -> None:
    """The model sees the cropped picture as it is shown, mirror included. A look that fails was still the frame's one try."""
    worker = BatchAutoCropWorker(preview_service=None)
    base = WorkspaceConfig()
    cfg = replace(base, geometry=replace(base.geometry, crop_from_auto=True, autocrop_orient=True, flip_horizontal=mirror))
    frame = BatchAutoCropInput(file_info={"hash": "h1", "name": "f1"}, config=cfg, fingerprint=())
    task = BatchAutoCropTask(frames=[frame], workspace_color_space="Adobe RGB", generation=1)

    # Portrait shot (120x80) lying sideways in a landscape holder scan (80x120).
    rot_neg = np.rot90(_sky_ground_negative_linear(120, 80), k=-1)

    def fake_detect(key: str, image: np.ndarray, **_kw) -> CropEvidence:
        h, w = image.shape[:2]
        return CropEvidence(
            key=key,
            canvas_shape=(h, w),
            roi=(4, 4, w - 4, h - 4),
            correction_angle=0.0,
            confidence=0.95,
            supported_sides=frozenset(BORDER_SIDES),
        )

    results_holder: list[list[BatchAutoCropResult]] = []
    worker.finished.connect(results_holder.append)
    seen: list[tuple[int, ...]] = []

    def look(pos: np.ndarray, **_kw) -> OrientPrediction:
        seen.append(pos.shape[:2])
        if fails:
            raise RuntimeError("broken model")
        return auto_orient(pos, run_logits=_mock_gravity_runner)

    with (
        patch.object(worker, "_decode", return_value=(rot_neg, {})),
        patch("negpy.desktop.workers.render.orient_model_available", return_value=True),
        patch("negpy.desktop.workers.render.detect_crop_candidate", side_effect=fake_detect),
        patch(
            "negpy.desktop.workers.render.resolve_roll_crops",
            return_value=[ResolvedCrop("0:h1", (0.1, 0.1, 0.9, 0.9), 0.25, 0.95, True)],
        ),
        patch("negpy.features.geometry.orient.auto_orient", side_effect=look),
    ):
        worker.process(task)

    assert len(results_holder) == 1 and len(results_holder[0]) == 1
    res = results_holder[0][0]
    assert res.oriented and res.orient_turns == turns and res.calibrated
    assert seen[0] == (64, 96)  # the crop of the 80 x 120 scan, not all of it


def _batch_orient_finish_controller(tmp_path, names: Sequence[str] = ("a", "b")):
    """A controller with an Auto Orient batch running over *names*, the first one open."""
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    session = DesktopSessionManager(repo)
    session.state.uploaded_files = [{"name": f"{n}.tif", "path": str(tmp_path / f"{n}.tif"), "hash": f"h{n}"} for n in names]
    session.select_file(0)

    controller = AppController.__new__(AppController)
    controller.session = session
    controller.state = session.state
    controller._nobody_asked = False
    controller._active_batch = "orient"
    controller._active_batch_token = 7
    controller._orient_batch_token = 7
    controller._orient_cancel_requested = False
    controller.thumbnail_turn_snapshot = MagicMock(return_value={})
    controller.rotate_thumbnails = MagicMock()
    controller._straighten_thumbnails = MagicMock()
    controller._end_batch = MagicMock()
    controller.status_progress_requested = MagicMock()
    controller.set_status = MagicMock()
    controller.config_updated = MagicMock()
    controller.rerender_active_view = MagicMock()
    controller._carry_peek = MagicMock()
    controller._orient_unseen = set()
    controller._thumbnail_render_pending, controller._thumbnail_render_resume = set(), set()
    controller._thumbnail_render_user_cancelled = False
    controller.rotate_active_display = MagicMock()
    controller._transform_active_thumbnail = MagicMock()
    session.state.last_metrics = {"source_hash": session.state.current_file_hash}
    return controller, session, repo


def test_batch_orient_finish_rotates_frames_and_thumbnails(tmp_path) -> None:
    controller, session, repo = _batch_orient_finish_controller(tmp_path)

    AppController._on_batch_orient_finished(
        controller,
        [
            BatchOrientResult(session.state.uploaded_files[0], 2, (0, False, False)),
            BatchOrientResult(session.state.uploaded_files[1], 1, (0, False, False)),
        ],
    )

    assert session.state.config.geometry.rotation == 2
    assert repo.load_file_settings("hb") is None
    assert session.config_for_asset(session.state.uploaded_files[1]).geometry.rotation == 1
    assert [c.args[:2] for c in controller.rotate_thumbnails.call_args_list if c.args[0]] == [(["hb-v3"], 1)]
    controller.rotate_active_display.assert_called_once_with(2)
    controller.rerender_active_view.assert_called_once()
    assert controller.set_status.call_args.args[0] == "Auto Orient: rotated 2, upright 0, not sure 0, kept 0"


def test_batch_orient_finish_leaves_another_photo_on_the_canvas_alone(tmp_path) -> None:
    """While the open photo loads, the canvas still shows the one before it."""
    controller, session, _repo = _batch_orient_finish_controller(tmp_path)
    session.state.last_metrics = {"source_hash": "the-photo-before"}

    AppController._on_batch_orient_finished(controller, [BatchOrientResult(session.state.uploaded_files[0], 1, (0, False, False))])

    assert session.state.config.geometry.rotation == 1
    controller.rotate_active_display.assert_not_called()
    controller._transform_active_thumbnail.assert_called_once()


def test_batch_orient_finish_keeps_a_frame_turned_during_the_run_and_counts_each_outcome(tmp_path) -> None:
    controller, session, repo = _batch_orient_finish_controller(tmp_path, ("a", "b", "c", "d", "e"))
    files = session.state.uploaded_files
    # Frame b was turned by hand while the batch ran: its prediction was made at rotation 0.
    turned = replace(WorkspaceConfig(), geometry=replace(WorkspaceConfig().geometry, rotation=1))
    repo.save_file_settings("hb", turned, file_path=files[1]["path"])
    edited = replace(WorkspaceConfig(), exposure=replace(WorkspaceConfig().exposure, density=1.5))
    repo.save_file_settings("he", edited, file_path=files[4]["path"])

    AppController._on_batch_orient_finished(
        controller,
        [
            BatchOrientResult(files[0], 0, (0, False, False)),
            BatchOrientResult(files[1], 2, (0, False, False)),
            BatchOrientResult(files[2], 0, (0, False, False), unsure=True),
            BatchOrientResult(files[3], 0, (0, False, False), failed=True),
            BatchOrientResult(files[4], 3, (0, False, False)),
        ],
    )

    saved_b = repo.load_file_settings("hb")
    assert saved_b is not None and saved_b.geometry.rotation == 1
    saved_e = repo.load_file_settings("he")
    assert saved_e is not None and saved_e.geometry.rotation == 3 and saved_e.exposure.density == 1.5
    assert repo.load_file_settings("hc") is None and repo.load_file_settings("hd") is None
    assert session.state.config.geometry.rotation == 0
    controller.set_status.assert_called_once()
    message, _timeout = controller.set_status.call_args.args
    assert message == "Auto Orient: rotated 1, upright 1, not sure 1, kept 1, failed 1"
    assert controller.set_status.call_args.kwargs["kind"] == "warning"


def test_batch_orient_worker_reports_failed_and_unsure_frames() -> None:
    worker = BatchOrientWorker(preview_service=None)
    frames = [BatchOrientInput(file_info={"hash": f"h{i}", "name": f"f{i}"}, config=WorkspaceConfig()) for i in range(3)]
    task = BatchOrientTask(frames=frames, workspace_color_space="Adobe RGB", generation=1)

    def decode(_service, file_info, _config, _color_space, **_kw):
        if file_info["hash"] == "h0":
            raise OSError("unreadable file")
        return np.full((8, 8, 3), int(file_info["hash"][1]), dtype=np.float32), {}

    # Frames run on a thread pool, so each prediction is picked by the frame its pixels came from.
    preds = {1: OrientPrediction(0, 0.4, 0.05, unsure=True), 2: OrientPrediction(1, 0.9, 0.8)}
    results_holder: list[list[BatchOrientResult]] = []
    worker.finished.connect(results_holder.append)
    with (
        patch("negpy.desktop.workers.render.orient_model_available", return_value=True),
        patch("negpy.desktop.workers.render._decode_asset_preview_with_meta", side_effect=decode),
        patch("negpy.desktop.workers.render.flatfield_source", side_effect=lambda raw, *_a, **_k: raw),
        patch("negpy.desktop.workers.render.predict_upright_linear", side_effect=lambda src, _geo, _mode: preds[int(src[0, 0, 0])]),
    ):
        worker.process(task)

    (results,) = results_holder
    by_hash = {r.file_info["hash"]: r for r in results}
    assert by_hash["h0"].failed and by_hash["h0"].turns_ccw == 0
    assert by_hash["h1"].unsure and not by_hash["h1"].failed
    assert by_hash["h2"].turns_ccw == 1 and by_hash["h2"].orientation == (0, False, False)


def _auto_orient_frame_controller() -> AppController:
    controller = AppController.__new__(AppController)
    controller.state = AppState()
    controller.state.preview_raw = np.zeros((8, 8, 3), dtype=np.float32)
    controller.session = MagicMock(spec=DesktopSessionManager)
    controller.set_status = MagicMock()
    controller.rerender_active_view = MagicMock()
    controller._preview_gain_slices = MagicMock(return_value=())
    controller.active_diptych = MagicMock(return_value=None)
    controller._orient_unseen = set()
    controller.orient_model_needed = MagicMock()
    return controller


@pytest.mark.parametrize(
    ("pred", "message", "kind"),
    [
        (None, "Auto Orient failed; see the log", "error"),
        (OrientPrediction(0, 0.4, 0.05, unsure=True), "Auto Orient cannot tell which way is up; turn the frame by hand", "info"),
        (OrientPrediction(0, 0.9, 0.8), "Auto Orient: the frame is already upright", "info"),
    ],
)
def test_auto_orient_frame_tells_a_failure_and_a_doubt_from_an_upright_frame(
    pred: Optional[OrientPrediction], message: str, kind: str
) -> None:
    controller = _auto_orient_frame_controller()
    with (
        patch("negpy.desktop.controller.orient_model_available", return_value=True),
        patch("negpy.desktop.controller.orient_prediction_for_linear", return_value=pred),
        patch("negpy.desktop.controller.flatfield_source", side_effect=lambda raw, *_a, **_k: raw),
        patch("negpy.desktop.controller.QApplication"),
    ):
        AppController.auto_orient_frame(controller)

    assert controller.set_status.call_args.args[0] == message
    assert controller.set_status.call_args.kwargs.get("kind", "info") == kind
    controller.session.update_config.assert_not_called()


def test_auto_orient_frame_reads_the_photo_with_its_flat_field() -> None:
    controller = _auto_orient_frame_controller()
    corrected = np.ones((8, 8, 3), dtype=np.float32)
    with (
        patch("negpy.desktop.controller.orient_model_available", return_value=True),
        patch("negpy.desktop.controller.orient_prediction_for_linear", return_value=None) as predict,
        patch("negpy.desktop.controller.flatfield_source", return_value=corrected),
        patch("negpy.desktop.controller.QApplication"),
    ):
        AppController.auto_orient_frame(controller)
    assert predict.call_args.args[0] is corrected


def test_auto_orient_refuses_a_scan_joined_from_two_halves() -> None:
    """Each half has its own turn, and the print reads none from the whole scan."""
    controller = _auto_orient_frame_controller()
    controller.active_diptych = MagicMock(return_value=({}, (WorkspaceConfig(), WorkspaceConfig())))
    with patch("negpy.desktop.controller.orient_prediction_for_linear") as predict:
        AppController.auto_orient_frame(controller)
    predict.assert_not_called()
    controller.session.update_config.assert_not_called()
    assert "Half Frame Mode" in controller.set_status.call_args.args[0]


@pytest.mark.parametrize("turns", [1, 2, 3])
def test_auto_orient_frame_turns_the_picture_on_screen_before_the_render(turns: int) -> None:
    controller = _auto_orient_frame_controller()
    controller.state.last_metrics = {"source_hash": controller.state.current_file_hash}
    controller.config_updated = MagicMock()
    steps = MagicMock()
    controller.session.update_config, controller.rotate_active_display = steps.save, steps.turn
    controller.rerender_active_view = steps.render
    with (
        patch("negpy.desktop.controller.orient_model_available", return_value=True),
        patch("negpy.desktop.controller.orient_prediction_for_linear", return_value=OrientPrediction(turns, 0.9, 0.8)),
        patch("negpy.desktop.controller.flatfield_source", side_effect=lambda raw, *_a, **_k: raw),
        patch("negpy.desktop.controller.QApplication"),
    ):
        AppController.auto_orient_frame(controller)

    assert [c[0] for c in steps.mock_calls] == ["save", "turn", "render"]
    assert steps.save.call_args.args[0].geometry.rotation == turns
    steps.turn.assert_called_once_with(turns)
    controller.config_updated.emit.assert_called_once()


def test_batch_auto_orient_dispatches_a_selection_in_film_strip_order() -> None:
    controller = AppController.__new__(AppController)
    controller.state = AppState()
    controller.state.uploaded_files = [{"name": f"{n}.tif", "path": f"/r/{n}.tif", "hash": f"h{n}"} for n in "abcd"]
    controller._active_batch = None
    controller._begin_batch = MagicMock(return_value=3)
    controller._config_for_batch_asset = MagicMock(return_value=WorkspaceConfig())
    controller.set_status = MagicMock()
    controller.batch_orient_requested = MagicMock()
    files = controller.state.uploaded_files
    # A scan joined from two halves is left out: each half has its own turn.
    controller.diptych_pair = MagicMock(side_effect=lambda f: (WorkspaceConfig(),) * 2 if f is files[1] else None)

    with patch("negpy.desktop.controller.orient_model_available", return_value=True):
        assert AppController.request_batch_auto_orient(controller, assets=[files[3], files[1], files[0], files[2]])
        assert not AppController.request_batch_auto_orient(controller, assets=[files[1]])
    controller._active_batch, controller._active_batch_title = "export", "Exporting"
    with patch("negpy.desktop.controller.orient_model_available", return_value=False):  # no download offered meanwhile
        assert not AppController.request_batch_auto_orient(controller)

    task = controller.batch_orient_requested.emit.call_args.args[0]
    assert [f.file_info["hash"] for f in task.frames] == ["ha", "hc", "hd"]


@pytest.mark.parametrize(("flip_h", "flip_v"), [(False, False), (True, False), (False, True), (True, True)])
def test_a_roll_is_smoothed_as_it_looks_on_screen(flip_h: bool, flip_v: bool) -> None:
    """The first look stood nine frames of a roll upright and left three as scanned. Then Auto Orient Roll runs."""
    probs = np.full(4, 0.01, dtype=np.float32)
    up = GeometryConfig(rotation=1, flip_horizontal=flip_h, flip_vertical=flip_v)
    left = {3, 6, 9}
    frames = []
    for i in range(12):
        geometry = replace(up, rotation=0) if i in left else up
        turns = next(t for t in range(4) if rotate_geometry_and_analysis(geometry, None, t)[0].rotation == 1)
        answer = probs.copy()
        answer[turns], answer[(turns + 2) % 4] = (0.55, 0.40) if i in left else (0.97, 0.01)
        frame = BatchOrientInput({"hash": f"h{i}"}, replace(WorkspaceConfig(), geometry=geometry))
        frames.append((frame, decide(answer / answer.sum(), 0.05)))

    with patch.object(render_module, "smooth_roll", wraps=render_module.smooth_roll) as pool:
        results = render_module._orient_results(frames)

    assert pool.call_args.kwargs["mirrors"] == [(flip_h, flip_v)] * 12
    assert [r.unsure for r in results] == [False] * 12
    assert {_found_upright(r) for r in results} == {upright_rotation(up)}


def test_batch_autocrop_worker_smooths_orientation_in_frame_order() -> None:
    """Frames without Orient After Crop, or turned by hand, are cropped and not looked at."""
    worker = BatchAutoCropWorker(preview_service=None)
    base = WorkspaceConfig()
    cfg = replace(base, geometry=replace(base.geometry, crop_from_auto=True, autocrop_orient=True, flip_vertical=True))
    widths = (120, 140, 160, 180, 200)
    frames = [BatchAutoCropInput(file_info={"hash": f"h{i}", "name": f"f{i}"}, config=cfg, fingerprint=()) for i in range(3)]
    for geometry in ({"autocrop_orient": False}, {"rotated_by_hand": True}):
        plain = replace(cfg, geometry=replace(cfg.geometry, **geometry))
        frames.append(BatchAutoCropInput(file_info={"hash": f"h{len(frames)}", "name": "plain"}, config=plain, fingerprint=()))
    results: list[list[BatchAutoCropResult]] = []
    worker.finished.connect(results.append)
    task = BatchAutoCropTask(frames=frames, workspace_color_space="Adobe RGB", generation=1)

    def decode(frame, _color_space):
        return _sky_ground_negative_linear(80, widths[int(frame.file_info["hash"][1])]), {}

    def fake_detect(key: str, image: np.ndarray, **_kw) -> CropEvidence:
        h, w = image.shape[:2]
        return CropEvidence(
            key=key,
            canvas_shape=(h, w),
            roi=(0, 0, w, h),
            correction_angle=0.0,
            confidence=0.95,
            supported_sides=frozenset(BORDER_SIDES),
        )

    # Each frame's prediction carries its width, so the smoothing input shows the order it got.
    def predict(pos: np.ndarray, **_kw) -> OrientPrediction:
        return OrientPrediction(0, float(pos.shape[1]), 0.5)

    # Resolution returns frames out of scan order, as it does for portrait canvases.
    resolved = [ResolvedCrop(f"{i}:h{i}", (0.0, 0.0, 1.0, 1.0), 0.0, 0.95, True) for i in (2, 4, 0, 3, 1)]
    pool = MagicMock(side_effect=lambda preds, **_kw: list(preds))
    with (
        patch.object(worker, "_decode", side_effect=decode),
        patch("negpy.desktop.workers.render.orient_model_available", return_value=True),
        patch("negpy.desktop.workers.render.detect_crop_candidate", side_effect=fake_detect),
        patch("negpy.desktop.workers.render.resolve_roll_crops", return_value=resolved),
        patch("negpy.features.geometry.orient.auto_orient", side_effect=predict),
        patch("negpy.desktop.workers.render.smooth_roll", pool),
    ):
        worker.process(task)

    pool.assert_called_once()
    assert [p.confidence for p in pool.call_args.args[0]] == [float(w) for w in widths[:3]]
    assert pool.call_args.kwargs["mirrors"] == [(False, True)] * 3
    assert {r.file_info["hash"]: r.oriented for r in results[0]} == {"h0": True, "h1": True, "h2": True, "h3": False, "h4": False}


def _orient_crop_batch(count: int):
    """A Crop All Frames worker and task over *count* frames, and the patches that skip its decode and detection."""
    worker = BatchAutoCropWorker(preview_service=None)
    base = WorkspaceConfig()
    cfg = replace(base, geometry=replace(base.geometry, crop_from_auto=True, autocrop_orient=True))
    frames = [BatchAutoCropInput(file_info={"hash": f"h{i}", "name": f"f{i}"}, config=cfg, fingerprint=()) for i in range(count)]
    task = BatchAutoCropTask(frames=frames, workspace_color_space="Adobe RGB", generation=1)

    def fake_detect(key: str, image: np.ndarray, **_kw) -> CropEvidence:
        h, w = image.shape[:2]
        return CropEvidence(
            key=key,
            canvas_shape=(h, w),
            roi=(0, 0, w, h),
            correction_angle=0.0,
            confidence=0.95,
            supported_sides=frozenset(BORDER_SIDES),
        )

    resolved = [ResolvedCrop(f"{i}:h{i}", (0.0, 0.0, 1.0, 1.0), 0.0, 0.95, True) for i in range(count)]
    patches = patch.multiple(
        "negpy.desktop.workers.render",
        APP_CONFIG=SimpleNamespace(max_workers=4),
        orient_model_available=lambda: True,
        detect_crop_candidate=fake_detect,
        resolve_roll_crops=lambda _evidence: resolved,
    )
    return worker, task, patches


def test_batch_autocrop_worker_orients_frames_side_by_side() -> None:
    worker, task, patches = _orient_crop_batch(2)
    finished: list[list[BatchAutoCropResult]] = []
    worker.finished.connect(finished.append)
    # Neither prediction returns until both have started.
    both_started = threading.Barrier(2, timeout=5)

    def predict(_pos: np.ndarray, **_kw) -> OrientPrediction:
        both_started.wait()
        return OrientPrediction(1, 0.95, 0.9)

    with (
        patches,
        patch.object(worker, "_decode", return_value=(_sky_ground_negative_linear(), {})),
        patch("negpy.features.geometry.orient.auto_orient", side_effect=predict),
    ):
        worker.process(task)

    assert [(r.file_info["name"], r.orient_turns) for r in finished[0]] == [("f0", 1), ("f1", 1)]


def test_batch_autocrop_worker_stops_orienting_when_cancelled() -> None:
    worker, task, patches = _orient_crop_batch(12)
    finished: list[list[BatchAutoCropResult]] = []
    cancelled: list[bool] = []
    worker.finished.connect(finished.append)
    worker.cancelled.connect(lambda: cancelled.append(True))

    def predict(_pos: np.ndarray, **_kw) -> OrientPrediction:
        worker.cancel(1)
        return OrientPrediction(1, 0.95, 0.9)

    with (
        patches,
        patch.object(worker, "_decode", return_value=(_sky_ground_negative_linear(), {})),
        patch("negpy.features.geometry.orient.auto_orient", side_effect=predict) as predicted,
    ):
        worker.process(task)

    assert cancelled == [True] and not finished
    assert predicted.call_count <= 4  # only what was already running


def test_headless_auto_orient_flag_works_alone_and_with_auto_crop() -> None:
    req = parse_launch_args(["--render", "--auto-crop", "--auto-orient", "scan.tif"])
    assert req.recipe.auto_crop and req.recipe.auto_orient

    cfg_both = render_config(None, req.recipe, lambda: None, orient=lambda _c: 2)
    assert cfg_both.geometry.crop_from_auto and cfg_both.geometry.autocrop_orient

    req_only = parse_launch_args(["--render", "--auto-orient", "scan.tif"])
    cfg_only = render_config(None, req_only.recipe, lambda: None, orient=lambda _c: 3)
    assert cfg_only.geometry.rotation == 3 and not cfg_only.geometry.crop_from_auto

    # Saved non-zero rotation is respected.
    edited = replace(WorkspaceConfig(), geometry=replace(WorkspaceConfig().geometry, rotation=1))
    assert render_config(edited, req_only.recipe, lambda: None, orient=lambda _c: 3).geometry.rotation == 1
    # So is a frame that was turned back to 0 by hand.
    back = replace(edited, geometry=replace(edited.geometry, rotation=0, rotated_by_hand=True))
    assert render_config(back, req_only.recipe, lambda: None, orient=lambda _c: 3) == back
    # The crop of an edit is looked at again, also when Orient After Crop has seen it.
    seen = GeometryConfig(crop_from_auto=True, autocrop_orient=True, autocrop_oriented=True)
    assert orients_on_arm(render_config(replace(WorkspaceConfig(), geometry=seen), req_only.recipe, lambda: None).geometry)


def test_headless_auto_orient_needs_its_model(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(headless, "orient_model_available", lambda: False)
    monkeypatch.setattr(headless, "_ReadOnlyEdits", MagicMock())
    said: list[str] = []
    request = parse_launch_args(["--render", "--auto-orient", str(tmp_path)])
    assert headless.run_render(request, emit=said.append) == headless.EXIT_FAILED
    assert len(said) == 1 and "--auto-orient needs its model" in said[0]


def test_headless_reads_a_library_from_before_auto_orient_quietly(monkeypatch, tmp_path) -> None:
    for key in ("edits_db_path", "settings_db_path"):
        monkeypatch.setattr(headless.APP_CONFIG, key, str(tmp_path / f"{key}.db"))
        (tmp_path / f"{key}.db").touch()
    with patch.object(headless.logger, "warning") as logged:
        assert headless._ReadOnlyEdits().upright_for("ha") is None
    logged.assert_not_called()


@pytest.mark.parametrize("edited", [False, True])
def test_headless_shows_a_photo_the_way_the_first_look_left_it(monkeypatch, tmp_path, edited: bool) -> None:
    for key in ("edits_db_path", "settings_db_path"):
        monkeypatch.setattr(headless.APP_CONFIG, key, str(tmp_path / f"{key}.db"))
    repo = StorageRepository(headless.APP_CONFIG.edits_db_path, headless.APP_CONFIG.settings_db_path)
    repo.initialize()
    scan = tmp_path / "scan.tif"
    tifffile.imwrite(scan, (_sky_ground_negative_linear() * 65535).astype(np.uint16), photometric="rgb")
    file_hash = calculate_file_hash(str(scan))
    repo.save_upright_turns({file_hash: 1})
    if edited:  # the edit alone decides
        repo.save_file_settings(file_hash, WorkspaceConfig(), file_path=str(scan))

    out = tmp_path / "out"
    request = parse_launch_args(["--render", str(scan), "--format", "jpeg", "--long-edge", "120", "--output-dir", str(out)])
    assert headless.run_render(request, emit=lambda _m: None) == headless.EXIT_OK
    with Image.open(out / "scan.jpg") as im:
        assert (im.height > im.width) is not edited


@pytest.fixture
def headless_orient(tmp_path, monkeypatch):
    """Render a stored scan with *flags* and the stand-in model; gives the picture's brightness."""
    monkeypatch.setattr(headless.APP_CONFIG, "edits_db_path", str(tmp_path / "edits.db"))
    monkeypatch.setattr(headless.APP_CONFIG, "settings_db_path", str(tmp_path / "settings.db"))
    monkeypatch.setattr(orient, "auto_orient", lambda pos, **_kw: auto_orient(pos, run_logits=_mock_gravity_runner))
    monkeypatch.setattr(orient, "orient_model_available", lambda: True)
    monkeypatch.setattr(headless, "orient_model_available", lambda: True)

    def render(stored: np.ndarray, flags: list[str], tag: int = 1) -> np.ndarray:
        scan, out = tmp_path / "scan.tif", tmp_path / "out"
        tifffile.imwrite(scan, (stored * 65535).astype(np.uint16), photometric="rgb", extratags=[(274, "H", 1, tag, True)])
        request = parse_launch_args(["--render", *flags, str(scan), "--format", "jpeg", "--long-edge", "120", "--output-dir", str(out)])
        assert headless.run_render(request, emit=lambda _m: None) == headless.EXIT_OK
        with Image.open(out / "scan.jpg") as im:
            return np.asarray(im.convert("L"), dtype=np.float32)

    return render


@pytest.mark.parametrize("tag, stored_as", [(1, 1), (3, 3), (6, 8), (8, 6)])
def test_headless_auto_orient_turns_on_top_of_the_exif_rotation(headless_orient, tag: int, stored_as: int) -> None:
    """The render bakes in the EXIF rotation, so the turns must be predicted with it baked in too."""
    rendered = headless_orient(apply_exif_orientation(_sky_ground_negative_linear(), stored_as), ["--auto-orient"], tag)
    h, w = rendered.shape
    assert w > h and rendered[: h // 3].mean() > rendered[-(h // 3) :].mean() + 20


@pytest.mark.parametrize("flags", [["--auto-orient"], ["--auto-orient", "--auto-crop"]])  # by itself, and after the crop
@pytest.mark.parametrize("turns", [1, 2, 3])
def test_headless_auto_orient_turns_a_scan_that_lies_wrong(headless_orient, flags: list[str], turns: int) -> None:
    rendered = headless_orient(np.ascontiguousarray(np.rot90(_sky_ground_negative_linear(), turns)), flags)
    h, w = rendered.shape
    assert w > h and rendered[: h // 3].mean() > rendered[-(h // 3) :].mean() + 20


def test_headless_auto_orient_reads_a_scan_in_its_film_mode(headless_orient) -> None:
    """Read as a negative, a slide's sky is its darkest part."""
    slide = np.power(_sky_ground_positive().astype(np.float32) / 255.0, 2.2)
    rendered = headless_orient(np.ascontiguousarray(np.rot90(slide, 1)), ["--auto-orient", "--film-mode", "slide"])
    h, w = rendered.shape
    assert w > h and rendered[: h // 3].mean() > rendered[-(h // 3) :].mean() + 20


def test_orient_sticky_row_migration_adds_row_once() -> None:
    repo = FakeRepo()
    repo.save_global_setting(STICKY_ROWS_KEY, ["geometry.crop_from_auto"])
    migrate_orient_after_crop_sticky_row(repo)
    assert "geometry.autocrop_orient" in repo.get_global_setting(STICKY_ROWS_KEY)

    repo.save_global_setting(STICKY_ROWS_KEY, ["geometry.crop_from_auto"])
    migrate_orient_after_crop_sticky_row(repo)
    assert "geometry.autocrop_orient" not in repo.get_global_setting(STICKY_ROWS_KEY)


def test_full_runs_unless_preferences_chose_another_model_this_version_knows(monkeypatch) -> None:
    assert AppConfig.orient_model == "full"
    for saved, used in ((None, "full"), ("lite", "lite"), ("full", "full"), ("retired", "full"), (3, "full")):
        monkeypatch.setattr(orient.APP_CONFIG, "orient_model", "full")
        use_saved_orient_model(FakeRepo(**({} if saved is None else {"orient_model": saved})).get_global_setting)
        assert orient.APP_CONFIG.orient_model == used


def test_a_headless_render_uses_the_model_chosen_in_preferences(monkeypatch, tmp_path) -> None:
    for key in ("edits_db_path", "settings_db_path"):
        monkeypatch.setattr(main.APP_CONFIG, key, str(tmp_path / f"{key}.db"))
    monkeypatch.setattr(main.APP_CONFIG, "orient_model", "full")
    repo = StorageRepository(main.APP_CONFIG.edits_db_path, main.APP_CONFIG.settings_db_path)
    repo.initialize()
    repo.save_global_setting("orient_model", "lite")
    monkeypatch.setattr("PyQt6.QtCore.QCoreApplication", MagicMock())
    monkeypatch.setattr(headless, "run_render", lambda _launch: MODELS[main.APP_CONFIG.orient_model].bytes)

    assert main._run_headless_render(None, OverrideConfig()) == MODELS["lite"].bytes


@pytest.mark.parametrize("name", MODELS)
def test_the_chosen_model_looks_at_the_frame_from_its_own_file(name: str, monkeypatch, tmp_path) -> None:
    """Both tries, the set Film Mode and the detected one, go to the same model."""
    monkeypatch.setattr(orient.APP_CONFIG, "cache_dir", str(tmp_path))
    monkeypatch.setattr(orient.APP_CONFIG, "orient_model", name)
    asked = []

    def look(_pos, *, model, path, run_logits):
        asked.append((model, path))
        return OrientPrediction(0, 0.4, 0.0, unsure=True)

    monkeypatch.setattr(orient, "auto_orient", look)
    predict_upright_linear(_sky_ground_negative_linear(), WorkspaceConfig().geometry, ProcessMode.E6.value)

    own = os.path.join(str(tmp_path), "orient_model", MODELS[name].version, MODELS[name].file)
    assert asked == [(name, own)] * 2


@pytest.mark.parametrize("name", MODELS)
def test_a_download_puts_that_model_where_auto_orient_looks_for_it(name: str, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(orient.APP_CONFIG, "cache_dir", str(tmp_path))
    other = next(m for m in MODELS if m != name)
    monkeypatch.setattr(orient.APP_CONFIG, "orient_model", other)
    fetched, progress = [], []

    def fetch(url, dest, on_bytes, is_cancelled, sha256):
        fetched.append((url, sha256))
        on_bytes(5)
        open(dest, "wb").close()

    monkeypatch.setattr(orient_model, "download_file", fetch)
    orient_model.download_orient_model(name, on_progress=lambda *step: progress.append(step))

    assert fetched == [(MODELS[name].url, MODELS[name].sha256)] and progress == [(5, MODELS[name].bytes)]
    assert orient_model_available(name) and not orient_model_available(other) and not orient_model_available()


@pytest.mark.parametrize("name", MODELS)
def test_the_downloaded_model_runs_from_negpys_cache(name: str, monkeypatch) -> None:
    monkeypatch.setattr(orient.APP_CONFIG, "orient_model", name)
    if not orient_model_available():
        pytest.skip(f"The {name} Auto Orient model is not downloaded")
    assert os.path.getsize(orient_model_path()) == MODELS[name].bytes
    pred = orient_prediction_for_linear(_sky_ground_negative_linear(), WorkspaceConfig().geometry, ProcessMode.C41.value)
    assert pred is not None and pred.turns_ccw in (0, 1, 2, 3)
    assert 0.0 <= pred.confidence <= 1.0


def test_a_crop_kept_from_before_is_not_reported_as_found() -> None:
    """Auto Crop that finds nothing leaves the old rect in place, still to be looked for."""
    geometry = replace(WorkspaceConfig().geometry, crop_from_auto=True, crop_rect=(0.1, 0.1, 0.9, 0.9), autocrop_square=True)
    config = replace(WorkspaceConfig(), geometry=geometry)
    with (
        patch("negpy.services.rendering.image_processor.resolve_autocrop_rect", return_value=None),
        patch("negpy.services.rendering.image_processor.squared_geometry", return_value=None),
    ):
        _settings, armed = _resolve_armed_autocrop(np.zeros((200, 300, 3), np.float32), config)
    assert armed is not None and armed.rect is None


@pytest.mark.parametrize("tag, stored_as", [(1, 1), (6, 8)])
def test_film_detection_reads_a_scan_as_it_stands(tmp_path, tag: int, stored_as: int) -> None:
    stored = apply_exif_orientation(_sky_ground_negative_linear(), stored_as)
    scan = tmp_path / "scan.tif"
    tifffile.imwrite(scan, (stored * 65535).astype(np.uint16), photometric="rgb", extratags=[(274, "H", 1, tag, True)])

    as_stored = PreviewManager().decode_for_detection(str(scan))
    turned = PreviewManager().decode_for_detection(str(scan), turned=True)

    assert as_stored is not None and as_stored.shape == stored.shape
    assert turned is not None and turned.shape == _sky_ground_negative_linear().shape
