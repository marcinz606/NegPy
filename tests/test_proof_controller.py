"""The proof view on a real session: what a pick, Keep, Esc and an outside edit do to the photo's edit."""

import gc
from dataclasses import replace
from functools import partial
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager, ToolMode
from negpy.features.exposure.papers import profiles_for_mode
from negpy.features.process.models import ProcessMode
from negpy.features.proof.logic import ProofKind
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.rendering.preview_manager import PreviewManager


@pytest.fixture
def ctl(tmp_path):
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    session = DesktopSessionManager(repo)
    session.state.uploaded_files = [{"name": n, "path": str(tmp_path / n), "hash": f"h{n[0]}"} for n in ("a.tif", "b.tif")]
    session.select_file(0)
    with patch("negpy.desktop.controller.RenderWorker") as worker, patch("negpy.desktop.controller.PreviewManager") as pm:
        worker.return_value = MagicMock()
        pm.return_value = MagicMock(spec=PreviewManager)
        pm.return_value.load_linear_preview.return_value = (None, (0, 0), {})
        c = AppController(session)
    c.state.preview_raw = np.zeros((8, 8, 3), np.float32)
    c.state.config = replace(c.state.config, process=replace(c.state.config.process, process_mode=ProcessMode.C41))
    c.jobs = []
    c.renders = []
    c.proof_requested.connect(c.jobs.append)
    c.request_render_calls = c.renders
    c.render_requested.connect(c.renders.append)
    yield c
    for thread in (
        c.render_thread,
        c.export_thread,
        c.thumb_thread,
        c.norm_thread,
        c.discovery_thread,
        c.preview_load_thread,
        c.prefetch_load_thread,
        c.scan_thread,
    ):
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()
    repo.close()
    gc.collect()


def _print(ctl, only=None):
    """Stand in for the worker: hand back the pictures of the last round."""
    job = ctl.jobs[-1]
    for exposure in job.exposures[:only]:
        ctl.on_proof_frame(job.request, exposure, np.zeros((6, 9, 3), np.float32))


def _open(ctl, kind=ProofKind.TONE):
    ctl.toggle_proof(kind)
    _print(ctl)
    return ctl.state.proof


def _index(proof, slot):
    return next(i for i, cell in enumerate(proof.cells) if cell.slot == slot)


LIGHTER, HARDER = (0, -1), (1, 0)


def test_the_view_comes_up_on_the_center_and_fills_as_cells_arrive(ctl):
    ctl.toggle_test_strip()
    proof = ctl.state.proof
    assert len(ctl.jobs[-1].exposures) == 9 and ctl.jobs[-1].exposures[0] == ctl.state.config.exposure
    assert not proof.up
    _print(ctl, only=1)
    assert proof.up and proof.frame(1) is None


def test_a_pick_moves_the_edit_without_a_history_step(ctl):
    proof = _open(ctl)
    steps, density = ctl.state.undo_index, ctl.state.config.exposure.density
    ctl.pick_proof_cell(_index(proof, LIGHTER))
    assert ctl.state.config.exposure.density == pytest.approx(density - 0.2)
    assert proof.cells[0].exposure == ctl.state.config.exposure
    assert ctl.state.undo_index == steps
    assert not ctl.renders


def test_a_round_prints_only_the_versions_it_does_not_have(ctl):
    proof = _open(ctl)
    ctl.pick_proof_cell(_index(proof, LIGHTER))
    assert len(ctl.jobs[-1].exposures) == 3
    _print(ctl)
    assert all(proof.frame(i) is not None for i in range(9))


def test_keep_is_one_undo_step_for_the_whole_session(ctl):
    start, steps = ctl.state.config, ctl.state.undo_index
    for slot in (LIGHTER, HARDER, LIGHTER):
        proof = ctl.state.proof or _open(ctl)
        ctl.pick_proof_cell(_index(proof, slot))
        _print(ctl)
    kept = ctl.state.config
    ctl.keep_proof()
    assert ctl.state.proof is None and ctl.state.config == kept != start
    assert ctl.state.undo_index == steps + 1
    assert ctl.session.repo.load_file_settings("ha").exposure == kept.exposure
    ctl.undo()
    assert ctl.state.config == start


def test_escape_puts_back_the_edit_it_opened_on(ctl):
    exposure = replace(ctl.state.config.exposure, density=0.7)
    ctl.session.update_config(replace(ctl.state.config, exposure=exposure), persist=False, render=False)
    start = ctl.state.config
    proof = _open(ctl)
    ctl.pick_proof_cell(_index(proof, HARDER))
    ctl.cancel_proof()
    assert ctl.state.proof is None and ctl.state.config == start


def test_an_edit_elsewhere_closes_the_view_and_keeps_the_picks(ctl):
    proof = _open(ctl)
    ctl.pick_proof_cell(_index(proof, LIGHTER))
    picked = ctl.state.config.exposure.density
    ctl.session.update_config(replace(ctl.state.config, exposure=replace(ctl.state.config.exposure, toe=0.3)), persist=False, render=False)
    ctl.request_render()
    assert ctl.state.proof is None
    saved = ctl.session.repo.load_file_settings("ha").exposure
    assert (saved.density, saved.toe) == (pytest.approx(picked), 0.3)


def test_another_photo_leaves_the_picks_on_the_one_they_were_made_on(ctl):
    proof = _open(ctl)
    ctl.pick_proof_cell(_index(proof, LIGHTER))
    picked = ctl.state.config.exposure.density
    ctl.session.select_file(1)
    untouched = ctl.state.config
    ctl._close_proof()
    assert ctl.session.repo.load_file_settings("ha").exposure.density == pytest.approx(picked)
    assert ctl.state.config == untouched and untouched.exposure.density != pytest.approx(picked)


def test_undo_takes_back_picks_first(ctl):
    ctl.session.update_config(replace(ctl.state.config, exposure=replace(ctl.state.config.exposure, toe=0.2)), persist=True)
    proof = _open(ctl)
    start = ctl.state.config.exposure
    ctl.pick_proof_cell(_index(proof, LIGHTER))
    ctl.undo()
    assert ctl.state.proof is proof and ctl.state.config.exposure == start
    ctl.undo()
    assert ctl.state.config.exposure.toe != 0.2


def test_a_late_picture_of_an_earlier_round_is_dropped(ctl):
    proof = _open(ctl)
    ctl.pick_proof_cell(_index(proof, LIGHTER))
    old = ctl.jobs[-1]
    ctl.pick_proof_cell(0)  # the center is no pick
    assert ctl.jobs[-1] is old
    ctl.set_proof_step(2)
    ctl.on_proof_frame(old.request, old.exposures[0], np.zeros((6, 9, 3), np.float32))
    assert old.exposures[0] not in proof.frames
    assert ctl.render_worker.proof_request == ctl.jobs[-1].request != old.request


def test_a_cell_without_a_picture_takes_no_click(ctl):
    ctl.toggle_test_strip()
    _print(ctl, only=1)
    before = ctl.state.config
    ctl.pick_proof_cell(3)
    assert ctl.state.config == before


def test_a_failed_print_closes_the_view(ctl):
    ctl.toggle_test_strip()
    ctl.on_proof_failed(ctl.jobs[-1].request - 1)
    assert ctl.state.proof is not None
    ctl.on_proof_failed(ctl.jobs[-1].request)
    assert ctl.state.proof is None


def test_a_pick_marks_another_paper_and_moves_none(ctl):
    proof = _open(ctl, ProofKind.PAPER)
    first, jobs = ctl.state.config.exposure.paper_profile, len(ctl.jobs)
    places = {cell.exposure.paper_profile: cell.slot for cell in proof.cells}
    second = proof.cells[4].exposure.paper_profile
    ctl.pick_proof_cell(4)
    assert ctl.state.config.exposure.paper_profile == second == proof.cells[0].exposure.paper_profile
    assert {cell.exposure.paper_profile: cell.slot for cell in proof.cells} == places
    ctl.undo_proof_pick()
    assert ctl.state.config.exposure.paper_profile == first
    assert len(ctl.jobs) == jobs, "every paper is already printed"


def test_the_papers_follow_the_print_stock_list(ctl):
    proof = _open(ctl, ProofKind.PAPER)
    listed = [key for key, _ in profiles_for_mode(ctl.state.config.process.process_mode)]
    assert [cell.exposure.paper_profile for cell in sorted(proof.cells, key=lambda cell: cell.slot[::-1])] == listed
    assert list(dict.fromkeys(cell.group for cell in proof.cells)) == ["Digital", "Paper", "Print film"]


def test_skip_goes_on_a_round_and_does_nothing_in_the_other_proofs(ctl):
    proof = _open(ctl, ProofKind.PICK)
    exposure, title = ctl.state.config.exposure, proof.title
    ctl.skip_proof_round()
    assert ctl.state.config.exposure == exposure and proof.title != title and len(proof.picks) == 1
    proof = _open(ctl, ProofKind.TONE)
    ctl.skip_proof_round()
    assert proof.picks == []
    ctl.cancel_proof()
    ctl.skip_proof_round()


def test_ring_opens_on_the_filtration_cards_range(ctl):
    ctl.state.filtration_region = 1
    proof = _open(ctl, ProofKind.COLOR)
    before = ctl.state.config.exposure
    ctl.pick_proof_cell(next(i for i, cell in enumerate(proof.cells) if cell.hue == "R"))
    after = ctl.state.config.exposure
    assert proof.region == 1 and after == replace(before, shadow_magenta=0.1, shadow_yellow=0.1)


def test_pick_better_goes_on_a_round_on_a_pick_and_on_a_skip(ctl):
    proof = _open(ctl, ProofKind.PICK)
    grade, title = ctl.state.config.exposure.grade, proof.title
    ctl.pick_proof_cell(1)
    assert ctl.state.config.exposure.grade == grade + 20 and proof.title != title
    _print(ctl)
    config = ctl.state.config
    ctl.pick_proof_cell(0)
    assert ctl.state.config == config and proof.progress.round_number == 3
    ctl.undo_proof_pick()
    ctl.undo_proof_pick()
    assert (proof.title, ctl.state.config.exposure.grade) == (title, grade)


def test_step_is_remembered_per_proof(ctl):
    _open(ctl)
    ctl.set_proof_step(2)
    ctl.keep_proof()
    assert _open(ctl, ProofKind.COLOR).step == 1
    ctl.keep_proof()
    assert _open(ctl).step == 2


def test_another_kind_keeps_the_picks_and_takes_the_view(ctl):
    proof = _open(ctl)
    ctl.pick_proof_cell(_index(proof, LIGHTER))
    picked = ctl.state.config
    assert _open(ctl, ProofKind.COLOR).kind is ProofKind.COLOR
    ctl.cancel_proof()
    assert ctl.state.config == picked


def test_the_same_button_again_closes_and_keeps(ctl):
    proof = _open(ctl)
    ctl.pick_proof_cell(_index(proof, LIGHTER))
    picked = ctl.state.config
    ctl.toggle_test_strip()
    assert ctl.state.proof is None and ctl.state.config == picked


def test_a_proof_puts_the_tool_down_and_a_tool_closes_the_proof(ctl):
    ctl.state.active_tool = ToolMode.WB_PICK
    _open(ctl)
    assert ctl.state.active_tool is ToolMode.NONE
    ctl.set_active_tool(ToolMode.WB_PICK)
    assert ctl.state.proof is None


@pytest.mark.parametrize("setup", ["flat scan", "no photo", "slide"])
def test_refused_where_it_has_nothing_to_show(ctl, setup):
    if setup == "flat scan":
        ctl.state.flat_peek = True
    elif setup == "no photo":
        ctl.state.preview_raw = None
    else:
        ctl.state.config = replace(ctl.state.config, process=replace(ctl.state.config.process, process_mode=ProcessMode.E6))
    ctl.toggle_paper_strip()
    assert ctl.state.proof is None and not ctl.jobs


def test_the_auto_controls_stay_as_they_are(ctl):
    proof = _open(ctl)
    before = ctl.state.config.exposure
    ctl.pick_proof_cell(_index(proof, (1, -1)))
    after = ctl.state.config.exposure
    assert replace(after, density=before.density, grade=before.grade) == before


def test_custom_routing_applies_to_the_open_session(ctl):
    proof = _open(ctl, ProofKind.PICK)
    order = tuple(reversed(ctl.pick_better_route()[0]))
    ctl.pick_better_set_route(list(order), False)
    assert ctl.pick_better_route() == (order, False)
    assert proof.cells[1].exposure.toe != ctl.state.config.exposure.toe


def _saved(ctl, file_hash="ha"):
    return ctl.session.repo.load_file_settings(file_hash).exposure


def _picked(ctl):
    proof = _open(ctl)
    ctl.pick_proof_cell(_index(proof, LIGHTER))
    return ctl.state.config.exposure


def test_unload_all_keeps_the_picks(ctl):
    picked = _picked(ctl)
    ctl.session.clear_files()
    assert ctl.state.proof is None and _saved(ctl) == picked


def test_removing_the_last_photo_keeps_the_picks(ctl):
    picked = _picked(ctl)
    ctl.session.remove_files(list(range(len(ctl.state.uploaded_files))))
    assert ctl.state.proof is None and _saved(ctl) == picked


def test_quitting_keeps_the_picks(ctl):
    picked = _picked(ctl)
    # The GPU device is shared: a canvas of another test can still read from it.
    with patch("negpy.desktop.controller.GPUDevice.destroy_singleton"):
        ctl.cleanup()
    assert _saved(ctl) == picked


def test_a_batch_that_reads_the_open_photo_sees_the_picks(ctl):
    picked = _picked(ctl)
    ctl._save_active_edit()
    assert _saved(ctl) == picked


def test_a_file_switch_renders_nothing_for_the_photo_it_leaves(ctl):
    _picked(ctl)
    with patch.object(ctl, "request_render") as render:
        ctl.session.end_frame_previews()
    assert ctl.state.proof is None
    render.assert_not_called()


@pytest.mark.parametrize("other", ["redo", "metadata"])
def test_a_history_step_from_elsewhere_closes_the_view_and_keeps(ctl, other):
    """The step ends the preview that Esc would go back to."""
    picked = _picked(ctl)
    if other == "redo":
        ctl.session.redo()
    else:
        config = ctl.state.config
        ctl.session.update_config(replace(config, metadata=replace(config.metadata, film_stock_id="x")), persist=True, render=False)
    assert ctl.state.proof is None and ctl.state.config.exposure == picked == _saved(ctl)


def test_the_light_table_closes_the_view_and_keeps():
    """The grid hides the canvas, and the arrow keys would go on picking behind it."""
    from negpy.desktop.view.main_window import MainWindow

    window = MagicMock()
    window.light_table_active.return_value = False
    window.controller.session.asset_model.rowCount.return_value = 1
    window.controller.session.asset_model.actual_to_display.return_value = 0
    MainWindow.set_light_table(window, True)
    window.controller.keep_proof.assert_called_once_with()


def test_arming_a_zone_renders_the_edit_the_picks_made(ctl):
    _picked(ctl)
    ctl.state.last_metrics["norm_density_range"] = 1.0
    with patch.object(ctl, "zone_placement_available", return_value=True), patch.object(ctl, "request_render") as render:
        ctl.arm_zone_target(5.0)
    assert ctl.state.proof is None
    render.assert_called()


def test_a_half_frame_proof_takes_the_flat_field_of_its_half(ctl, monkeypatch):
    half = (2, 0.5, None, 0.0, "x")
    monkeypatch.setattr(ctl, "_active_half", lambda: half)
    ctl.toggle_test_strip()
    assert ctl.jobs[-1].gain_slices == (half,)


def test_only_a_photo_of_the_source_size_loses_its_grain_in_the_proof(ctl):
    h, w = ctl.state.preview_raw.shape[:2]
    for scale, full_size in ((1, True), (4, False)):
        ctl.state.original_res = (scale * h, scale * w)
        ctl.toggle_test_strip()
        assert ctl.jobs[-1].full_size is full_size
        ctl.toggle_test_strip()


def test_new_display_colors_print_the_round_again(ctl):
    proof = _open(ctl)
    assert ctl.jobs[-1].display == ctl.display_transform_params() == proof.display
    jobs = len(ctl.jobs)
    ctl.repaint_display()
    assert len(ctl.jobs) == jobs and proof.frames
    ctl.state.monitor_icc_bytes = b"another screen"
    ctl.repaint_display()
    assert ctl.state.proof is proof and not proof.frames
    assert ctl.jobs[-1].display[1] == b"another screen"
    assert ctl.jobs[-1].exposures == ctl.jobs[jobs - 1].exposures


def _render(ctl, *, on_canvas=True) -> None:
    """A sharp render on its way, of an edit that differs from the photo on the canvas in one filter."""
    config = ctl.state.config
    config = replace(config, process=replace(config.process, local_floors=(-1.4, -1.6, -1.9), local_ceils=(-0.4, -0.5, -0.8)))
    ctl.state.auto_meters[ctl.state.current_file_hash] = {"taken_under": ctl._readings_key(ctl.state.current_file_hash, config)}
    if on_canvas:
        ctl.state.last_metrics["render_identity"] = (ctl.state.current_file_hash, config)
    ctl.state.config = replace(config, exposure=replace(config.exposure, wb_magenta=0.2))
    ctl.request_render()


def _lands(ctl, task) -> None:
    pixels = np.zeros((8, 8, 3), np.float32)
    identity = (task.source_hash, task.config)
    ctl._on_render_finished(
        None, {"source_hash": task.source_hash, "memo_key": task.memo_key, "base_positive": pixels, "render_identity": identity}
    )


def test_a_proof_goes_ahead_of_the_photo_behind_it(ctl):
    _render(ctl)
    ctl.toggle_ring_around()
    assert ctl.render_worker.unwanted == ctl.renders[0].number and len(ctl.jobs) == 1

    ctl._on_render_stopped(ctl.renders[0])
    first, again = ctl.renders
    assert again.config == first.config and again.memo_key == first.memo_key, "the photo renders again behind the view"
    assert ctl.render_worker.unwanted != again.number and ctl.state.proof is not None

    ctl.set_proof_step(2)
    assert ctl.render_worker.unwanted == again.number, "a new round goes ahead of it too"


@pytest.mark.parametrize("canvas", ["another photo", "another crop", "the embedded picture", "the uncropped scan"])
def test_a_proof_waits_for_a_photo_that_it_takes_its_zoom_and_headings_from(ctl, canvas):
    _render(ctl, on_canvas=False)
    config, shown = ctl.state.config, ctl.state.last_metrics
    cropped = replace(config, geometry=replace(config.geometry, crop_rect=(0.3, 0.3, 0.7, 0.7)))
    shown["render_identity"] = {
        "another photo": ("hz", config),
        "another crop": (ctl.state.current_file_hash, cropped),
        "the embedded picture": (ctl.state.current_file_hash, config),
        "the uncropped scan": None,
    }[canvas]
    shown["splash"] = canvas == "the embedded picture"
    ctl.render_worker.unwanted = None
    ctl.toggle_ring_around()
    assert ctl.render_worker.unwanted is None and len(ctl.jobs) == 1


def test_an_edit_that_waits_goes_in_the_place_of_the_stopped_photo(ctl):
    _render(ctl)
    ctl.toggle_ring_around()
    ctl.cancel_proof()
    ctl._on_render_stopped(ctl.renders[0])
    assert len(ctl.renders) == 2 and ctl._pending_render_task is None


def test_the_baseline_of_a_split_that_the_proof_ended_does_not_take_its_place(ctl):
    _render(ctl)
    ctl.request_render(readback_metrics=False, config_override=ctl.state.config, compare_capture=True)
    ctl.toggle_ring_around()
    ctl._shown_pool_stamp = ctl._pool_overwrites
    ctl._on_render_stopped(ctl.renders[0])
    assert [task.compare for task in ctl.renders] == [False, False] and ctl.state.proof is not None


@pytest.mark.parametrize("stopped", [True, False], ids=["stopped", "too late to stop"])
def test_a_pick_drops_the_photo_and_its_undo_brings_it_back(ctl, stopped):
    _render(ctl)
    _open(ctl, ProofKind.COLOR)
    ctl.pick_proof_cell(1)
    (ctl._on_render_stopped if stopped else partial(_lands, ctl))(ctl.renders[0])
    assert len(ctl.renders) == 1 and "base_positive" not in ctl.state.last_metrics

    ctl.undo_proof_pick()
    first, again = ctl.renders
    assert again.config == first.config and ctl.state.proof is not None
    _lands(ctl, again)
    assert "base_positive" in ctl.state.last_metrics and len(ctl.renders) == 2


@pytest.mark.parametrize("readings", ["to come", "known from before"])
def test_a_pick_does_not_refuse_the_first_photo_of_a_crop(ctl, readings):
    """The canvas still shows the old crop, so the view waits for this photo, its zoom and its readings."""
    _render(ctl)
    config = ctl.state.config
    ctl.state.config = replace(config, geometry=replace(config.geometry, crop_rect=(0.2, 0.2, 0.8, 0.8)))
    ctl.request_render()
    _open(ctl, ProofKind.COLOR)
    _lands(ctl, ctl.renders[0])
    if readings == "known from before":
        photo = ctl.state.current_file_hash
        ctl.state.auto_meters[photo] = {"taken_under": ctl._readings_key(photo, ctl.state.config)}
    ctl.pick_proof_cell(1)
    _lands(ctl, ctl.renders[1])
    assert "base_positive" in ctl.state.last_metrics
    assert ctl.state.last_metrics["render_identity"][1].geometry == ctl.state.config.geometry


def test_a_pick_does_not_refuse_the_photo_that_brings_the_readings(ctl):
    """Auto Grade has just been turned on: the headings and the cards need what this photo measures."""
    _render(ctl)
    exposure = ctl.state.config.exposure
    ctl.state.config = replace(ctl.state.config, exposure=replace(exposure, auto_normalize_contrast=not exposure.auto_normalize_contrast))
    ctl.request_render()
    _lands(ctl, ctl.renders[0])
    _open(ctl, ProofKind.COLOR)
    assert ctl.render_worker.unwanted != ctl.renders[1].number
    ctl.pick_proof_cell(1)
    assert "base_positive" not in ctl.state.last_metrics
    _lands(ctl, ctl.renders[1])
    assert "base_positive" in ctl.state.last_metrics


def test_a_stopped_photo_does_not_come_back_on_another_one(ctl):
    _render(ctl)
    _open(ctl, ProofKind.COLOR)
    ctl.session.select_file(1)
    before = len(ctl.renders)
    ctl._on_render_stopped(ctl.renders[0])
    assert len(ctl.renders) == before
