"""The proof view on a real session: what a pick, Keep, Esc and an outside edit do to the photo's edit."""

import gc
from dataclasses import replace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager, ToolMode
from negpy.features.exposure.papers import profiles_for_mode
from negpy.features.process.models import ProcessMode
from negpy.features.proof.logic import ProofKind, paper_cells, paper_order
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


_C41 = str(ProcessMode.C41)


def _papers(proof):
    return paper_order(proof.cells)


def test_a_new_order_of_the_papers_is_kept_for_the_next_time(ctl):
    proof = _open(ctl, ProofKind.PAPER)
    first, jobs, frames = _papers(proof), len(ctl.jobs), dict(proof.frames)
    new = [first[-1], *first[:-1]]
    ctl.reorder_papers(new)
    assert _papers(proof) == new and not any(cell.group for cell in proof.cells)
    assert proof.cells[0].exposure == ctl.state.config.exposure, "the center stays the center"
    assert len(ctl.jobs) == jobs and proof.frames == frames, "nothing prints again"
    ctl.cancel_proof()
    proof = _open(ctl, ProofKind.PAPER)
    assert _papers(proof) == new and tuple(new) == proof.order


def test_each_film_type_has_its_own_order(ctl):
    proof = _open(ctl, ProofKind.PAPER)
    color = _papers(proof)[::-1]
    ctl.reorder_papers(color)
    ctl.keep_proof()
    process = ctl.state.config.process
    ctl.state.config = replace(ctl.state.config, process=replace(process, process_mode=ProcessMode.BW))
    proof = _open(ctl, ProofKind.PAPER)
    assert proof.order == () and any(cell.group for cell in proof.cells)
    gray = _papers(proof)[::-1]
    ctl.reorder_papers(gray)
    ctl.keep_proof()
    ctl.state.config = replace(ctl.state.config, process=process)
    assert _papers(_open(ctl, ProofKind.PAPER)) == color


def test_reset_and_undo_bring_an_order_back(ctl):
    proof = _open(ctl, ProofKind.PAPER)
    first = [(cell.slot, cell.group) for cell in proof.cells]
    new = _papers(proof)[::-1]
    ctl.reorder_papers(new)
    ctl.reorder_papers(new)
    assert len(proof.picks) == 1, "the same order again is no step"
    ctl.reorder_papers()
    assert [(cell.slot, cell.group) for cell in proof.cells] == first and proof.order == ()
    ctl.undo()
    assert _papers(proof) == new
    ctl.undo()
    assert [(cell.slot, cell.group) for cell in proof.cells] == first and proof.picks == []
    ctl.keep_proof()
    assert _open(ctl, ProofKind.PAPER).order == ()


def test_the_order_of_the_list_brings_its_groups_back(ctl):
    proof = _open(ctl, ProofKind.PAPER)
    first = _papers(proof)
    ctl.reorder_papers(first[::-1])
    ctl.reorder_papers(first)
    assert proof.order == () and any(cell.group for cell in proof.cells)


def test_undo_takes_picks_and_moves_back_in_turn(ctl):
    proof = _open(ctl, ProofKind.PAPER)
    first, start = _papers(proof), ctl.state.config.exposure
    ctl.pick_proof_cell(3)
    picked = ctl.state.config.exposure
    ctl.reorder_papers(first[::-1])
    ctl.pick_proof_cell(2)
    ctl.undo()
    assert ctl.state.config.exposure == picked and _papers(proof) == first[::-1]
    ctl.undo()
    assert ctl.state.config.exposure == picked and _papers(proof) == first
    ctl.undo()
    assert ctl.state.config.exposure == start and proof.picks == []


def test_an_order_that_is_undone_is_gone_the_next_time_too(ctl):
    proof = _open(ctl, ProofKind.PAPER)
    ctl.reorder_papers(_papers(proof)[::-1])
    ctl.undo()
    ctl.keep_proof()
    assert _open(ctl, ProofKind.PAPER).order == ()


@pytest.mark.parametrize("moves", [1, 2])
def test_an_order_alone_is_no_edit_of_the_photo(ctl, moves):
    config, steps = ctl.state.config, ctl.state.undo_index
    proof = _open(ctl, ProofKind.PAPER)
    for _ in range(moves):
        ctl.reorder_papers(_papers(proof)[::-1])
    ctl.undo()
    ctl.keep_proof()
    assert ctl.state.config == config and ctl.state.undo_index == steps


@pytest.mark.parametrize("saved", [None, [], "x", {_C41: "abc"}, {_C41: [1, None, ["neutral"], "gone"]}, {"B&W": ["neutral"]}])
def test_a_saved_order_it_cannot_read_leaves_every_paper_on_the_page(ctl, saved):
    ctl.session.repo.save_global_setting("paper_strip_order", saved)
    proof = _open(ctl, ProofKind.PAPER)
    assert sorted(_papers(proof)) == sorted(key for key, _ in profiles_for_mode(ProcessMode.C41))


def test_a_saved_order_that_changes_nothing_leaves_the_groups(ctl):
    first = [key for key, _ in profiles_for_mode(ProcessMode.C41)]
    page = _papers(_open(ctl, ProofKind.PAPER))
    ctl.cancel_proof()
    for saved in (page, [*page, "from a newer version"], ["gone"]):
        ctl.session.repo.save_global_setting("paper_strip_order", {str(ProcessMode.C41): saved})
        proof = _open(ctl, ProofKind.PAPER)
        assert proof.order == () and any(cell.group for cell in proof.cells) and len(proof.cells) == len(first)
        ctl.cancel_proof()


def test_a_move_lets_the_papers_that_still_print_come_in(ctl):
    ctl.toggle_proof(ProofKind.PAPER, True)
    proof, request = ctl.state.proof, ctl._proof_request
    ctl.reorder_papers(_papers(proof)[::-1])
    assert ctl._proof_request == request and len(ctl.jobs) == 1
    ctl.on_proof_frame(request, proof.cells[4].exposure, "print")
    assert proof.frame(4) == "print"


def test_the_other_proofs_take_no_order(ctl):
    ctl.reorder_papers(["neutral"])
    proof = _open(ctl, ProofKind.TONE)
    slots = [cell.slot for cell in proof.cells]
    ctl.reorder_papers(paper_order(paper_cells(ctl.state.config.exposure, ctl._paper_groups()))[::-1])
    assert [cell.slot for cell in proof.cells] == slots and proof.picks == []
    assert ctl.session.repo.get_global_setting("paper_strip_order") is None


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
