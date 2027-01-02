"""One Undo takes back a change to several frames, from any frame."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt

from negpy.desktop.session import DesktopSessionManager
from negpy.desktop.settings_catalog import rows_for_fields
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from negpy.services.assets.rolls import same_value


def _session(tmp_path):
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    session = DesktopSessionManager(repo)
    state = session.state
    state.uploaded_files = [{"name": f"{h}.tif", "path": f"/r/{h}.tif", "hash": h} for h in ("h1", "h2", "h3")]
    for h in ("h2", "h3"):
        repo.save_file_settings(h, DEFAULT_WORKSPACE_CONFIG, file_path=f"/r/{h}.tif")
    state.selected_file_idx = 0
    state.selected_indices = [0, 1, 2]
    state.current_file_hash = "h1"
    state.current_file_path = "/r/h1.tif"
    state.config = replace(DEFAULT_WORKSPACE_CONFIG, exposure=replace(DEFAULT_WORKSPACE_CONFIG.exposure, density=1.7))
    session.asset_model = MagicMock()
    session.asset_model.visible_actual_indices_ordered.return_value = [0, 1, 2]
    return session, repo


def test_an_apply_to_several_frames_is_undone_in_one_step(tmp_path):
    session, repo = _session(tmp_path)

    session.sync_selected_settings(rows_for_fields(("density",)), scope="selection")
    assert repo.load_file_settings("h2").exposure.density == 1.7
    assert session.last_batch is not None

    assert session.undo_last_batch() == (2, 0)
    assert repo.load_file_settings("h2").exposure.density == DEFAULT_WORKSPACE_CONFIG.exposure.density
    assert repo.load_file_settings("h3").exposure.density == DEFAULT_WORKSPACE_CONFIG.exposure.density
    assert session.last_batch is None


def test_an_edit_after_the_batch_withdraws_its_undo(tmp_path):
    """Undoing then would take the later edit with it."""
    session, _repo = _session(tmp_path)
    session.sync_selected_settings(rows_for_fields(("density",)), scope="selection")

    session.update_config(replace(session.state.config, exposure=replace(session.state.config.exposure, grade=90.0)), persist=True)

    assert session.last_batch is None


def test_a_batch_inside_a_batch_is_one_undo(tmp_path):
    session, repo = _session(tmp_path)
    with session.recording_batch("Outer"):
        session.sync_selected_settings(rows_for_fields(("density",)), scope="selection")

    assert session.last_batch.label == "Outer"
    session.undo_last_batch()
    assert repo.load_file_settings("h2").exposure.density == DEFAULT_WORKSPACE_CONFIG.exposure.density


def _locked_frame(tmp_path, card, field, roll_value, own_value):
    """h1 follows a roll that holds every field of *card*; h2 is locked on it with its own *field*."""
    from negpy.services.assets import rolls

    session, repo = _session(tmp_path)
    roll_id = rolls.create_virtual_roll(repo, "Roll", [f["path"] for f in session.state.uploaded_files])
    session.state.active_roll_id = roll_id
    section, names = rolls.ROLL_DEFAULT_FIELDS[card]

    def with_card(config, value):
        values = {n: getattr(getattr(DEFAULT_WORKSPACE_CONFIG, section), n) for n in names}
        values[field] = value
        return replace(config, **{section: replace(getattr(config, section), **values)}), values

    session.state.config, roll_values = with_card(session.state.config, roll_value)
    rolls.set_roll_defaults(repo, roll_id, **roll_values)
    own, _ = with_card(DEFAULT_WORKSPACE_CONFIG, own_value)
    repo.save_file_settings("h2", own, file_path="/r/h2.tif")
    rolls.set_frame_override(repo, roll_id, "h2", card, True)
    session.state.selected_indices = [0, 1]
    return session, repo, roll_id


_LOCK_CASES = [
    ("metadata_process", "developer", "HC-110", "Rodinal"),
    ("sensor", "crosstalk_strength", 0.5, 0.8),
    ("fade", "fade_neutrals_mix", 0.3, 0.6),
]


@pytest.mark.parametrize("card,field,roll_value,own_value", _LOCK_CASES)
def test_an_undone_apply_to_frames_gives_a_frame_its_card_lock_back(tmp_path, card, field, roll_value, own_value):
    from negpy.desktop.settings_catalog import roll_card_rows
    from negpy.services.assets import rolls

    session, repo, roll_id = _locked_frame(tmp_path, card, field, roll_value, own_value)
    section = rolls.ROLL_DEFAULT_FIELDS[card][0]
    session.sync_selected_settings(roll_card_rows(card), scope="selection")
    assert card not in rolls.frame_override_cards(repo, roll_id, "h2")

    session.undo_last_batch()

    assert card in rolls.frame_override_cards(repo, roll_id, "h2")
    h2 = session.config_for_asset(session.state.uploaded_files[1])
    assert getattr(getattr(h2, section), field) == own_value


@pytest.mark.parametrize("reset", ["selection", "assets"])
def test_an_undone_reset_frames_gives_a_frame_its_card_lock_back(tmp_path, reset):
    from negpy.services.assets import rolls

    session, repo, roll_id = _locked_frame(tmp_path, "metadata_process", "developer", "HC-110", "Rodinal")
    if reset == "selection":
        session.reset_roll_settings(scope="selection")
    else:
        session.reset_roll(session.state.uploaded_files[:2])
    assert not rolls.frame_override_cards(repo, roll_id, "h2")

    session.undo_last_batch()

    assert "metadata_process" in rolls.frame_override_cards(repo, roll_id, "h2")
    assert session.config_for_asset(session.state.uploaded_files[1]).metadata.developer == "Rodinal"


def _write_offscreen(session, repo, file_hash, change):
    """A write to a closed frame outside any batch, as a rotation, Measure Again or a roll average refresh makes."""
    saved = repo.load_file_settings(file_hash)
    updated = change(saved)
    session.push_external_history(file_hash, saved, updated)
    repo.save_file_settings(file_hash, updated, file_path=f"/r/{file_hash}.tif")


def test_undo_keeps_a_later_rotation_and_puts_back_the_applied_fields(tmp_path):
    session, repo = _session(tmp_path)
    session.sync_selected_settings(rows_for_fields(("density",)), scope="selection")
    session.state.selected_indices = [0, 1]
    session.rotate_selected_frames(1)
    rotation = repo.load_file_settings("h2").geometry.rotation
    assert rotation != DEFAULT_WORKSPACE_CONFIG.geometry.rotation

    assert session.undo_last_batch() == (2, 0)
    h2 = repo.load_file_settings("h2")
    assert h2.geometry.rotation == rotation
    assert h2.exposure.density == DEFAULT_WORKSPACE_CONFIG.exposure.density
    assert repo.load_file_settings("h3").exposure.density == DEFAULT_WORKSPACE_CONFIG.exposure.density


def test_a_roll_average_refresh_after_the_batch_keeps_the_undo_whole(tmp_path):
    session, repo = _session(tmp_path)
    session.sync_selected_settings(rows_for_fields(("density",)), scope="selection")
    floors = (0.1, 0.1, 0.1)
    _write_offscreen(session, repo, "h2", lambda c: replace(c, process=replace(c.process, locked_floors=floors)))

    assert session.last_batch is not None
    assert session.undo_last_batch() == (2, 0)
    h2 = repo.load_file_settings("h2")
    assert h2.exposure.density == DEFAULT_WORKSPACE_CONFIG.exposure.density
    assert h2.process.locked_floors == floors


def test_values_read_back_from_the_database_are_no_later_change(tmp_path):
    """The open frame's heal spots are tuples in memory and lists once read back from the database."""
    session, repo = _session(tmp_path)
    config = session.state.config
    session.update_config(
        replace(
            config,
            process=replace(config.process, fade_crossover_table=(0.1, 0.2, 0.3, 0.4)),
            geometry=replace(config.geometry, crop_rect=(0.1, 0.1, 0.9, 0.9)),
            retouch=replace(config.retouch, manual_dust_spots=[(0.5, 0.5, 0.01)]),
        ),
        persist=True,
    )
    preset = replace(DEFAULT_WORKSPACE_CONFIG, exposure=replace(DEFAULT_WORKSPACE_CONFIG.exposure, grade=90.0))
    session.apply_preset_fields(preset, rows_for_fields(("grade",)), scope="selection")
    session.state.config = repo.load_file_settings("h1")

    assert session.undo_last_batch() == (3, 0)
    h1 = session.state.config
    assert h1.exposure.grade == DEFAULT_WORKSPACE_CONFIG.exposure.grade
    assert h1.process.fade_crossover_table == (0.1, 0.2, 0.3, 0.4)
    assert h1.geometry.crop_rect == (0.1, 0.1, 0.9, 0.9)
    assert same_value(h1.retouch.manual_dust_spots, [(0.5, 0.5, 0.01)])


def test_a_later_change_to_an_applied_field_keeps_its_value(tmp_path):
    session, repo = _session(tmp_path)
    session.sync_selected_settings(rows_for_fields(("density",)), scope="selection")
    _write_offscreen(session, repo, "h2", lambda c: replace(c, exposure=replace(c.exposure, density=2.2)))

    assert session.undo_last_batch() == (1, 1)
    assert repo.load_file_settings("h2").exposure.density == 2.2
    assert repo.load_file_settings("h3").exposure.density == DEFAULT_WORKSPACE_CONFIG.exposure.density


def test_a_card_with_a_kept_later_change_settles_its_lock(tmp_path):
    from negpy.services.assets import rolls

    session, repo = _session(tmp_path)
    roll_id = rolls.create_virtual_roll(repo, "Roll", [f["path"] for f in session.state.uploaded_files])
    session.state.active_roll_id = roll_id
    rolls.set_roll_defaults(repo, roll_id, crosstalk_strength=0.5)
    process = session.state.config.process
    session.state.config = replace(session.state.config, process=replace(process, crosstalk_strength=0.8))
    session.state.selected_indices = [0, 1]
    session.sync_selected_settings(rows_for_fields(("crosstalk_strength",)), scope="selection")
    assert "sensor" in rolls.frame_override_cards(repo, roll_id, "h2")
    _write_offscreen(session, repo, "h2", lambda c: replace(c, process=replace(c.process, crosstalk_strength=0.9)))

    assert session.undo_last_batch() == (0, 1)

    assert "sensor" in rolls.frame_override_cards(repo, roll_id, "h2")
    assert session.config_for_asset(session.state.uploaded_files[1]).process.crosstalk_strength == 0.9


def test_undo_takes_back_a_roll_average_refresh_of_the_bounds_it_applied(tmp_path):
    from types import SimpleNamespace

    from negpy.desktop.controller import AppController
    from negpy.services.assets import rolls

    session, repo = _session(tmp_path)
    roll_id = rolls.create_virtual_roll(repo, "Roll", [f["path"] for f in session.state.uploaded_files])
    session.state.active_roll_id = roll_id
    riding = {"use_luma_average": True, "use_color_average": True}
    process = session.state.config.process
    session.state.config = replace(
        session.state.config,
        process=replace(process, **riding, locked_floors=(0.2,) * 3, locked_ceils=(0.8,) * 3, baseline_source=f"roll:{roll_id}"),
    )
    own = replace(
        DEFAULT_WORKSPACE_CONFIG.process, **riding, locked_floors=(0.1,) * 3, locked_ceils=(0.9,) * 3, baseline_source="frame:h9.tif"
    )
    repo.save_file_settings("h2", replace(DEFAULT_WORKSPACE_CONFIG, process=own), file_path="/r/h2.tif")
    session.state.selected_indices = [0, 1]
    session.sync_selected_settings([], bounds_flags=(True, True), scope="selection")
    session.select_file(2)
    controller = SimpleNamespace(session=session, state=session.state, _normalization_targets=lambda _s: [], request_render=lambda: None)
    assert AppController._refresh_riding_frames(controller, None, (0.3,) * 3, (0.7,) * 3, None) == 1

    assert session.undo_last_batch() == (1, 0)
    h2 = repo.load_file_settings("h2").process
    assert (h2.locked_floors, h2.locked_ceils, h2.baseline_source) == (own.locked_floors, own.locked_ceils, own.baseline_source)


def test_opening_a_frame_after_the_batch_is_no_later_change(tmp_path):
    from negpy.services.assets import rolls

    session, repo, roll_id = _locked_frame(tmp_path, "metadata_process", "developer", "HC-110", "Rodinal")
    session.reset_roll_settings(scope="selection")
    session.select_file(1)

    assert session.undo_last_batch() == (2, 0)
    assert "metadata_process" in rolls.frame_override_cards(repo, roll_id, "h2")
    assert session.state.config.metadata.developer == "Rodinal"


def test_a_frame_the_batch_did_not_write_keeps_a_later_change(tmp_path):
    session, repo = _session(tmp_path)
    repo.save_file_settings("h1", session.state.config, file_path="/r/h1.tif")
    session.sync_selected_settings(rows_for_fields(("density",)), scope="selection")
    session.select_file(1, selection_override=[1, 0])
    session.rotate_selected_frames(1)
    rotation = repo.load_file_settings("h1").geometry.rotation

    assert session.undo_last_batch() == (2, 0)
    assert repo.load_file_settings("h1").geometry.rotation == rotation
    assert repo.load_file_settings("h2").exposure.density == DEFAULT_WORKSPACE_CONFIG.exposure.density


def test_written_frame_fields_leave_the_rest_and_undo_in_one_step(tmp_path):
    session, repo = _session(tmp_path)
    own = replace(DEFAULT_WORKSPACE_CONFIG.process, fade_crossover=0.4, fade_crossover_table=(0.1,) * 24)
    repo.save_file_settings("h2", replace(DEFAULT_WORKSPACE_CONFIG, process=own), file_path="/r/h2.tif")
    with session.recording_batch("Estimate Roll"):
        written = session.write_frame_fields(session.state.uploaded_files[1:], "process", {"fade_ratio_g": 0.8})

    assert written == ["h2", "h3"]
    h2 = repo.load_file_settings("h2").process
    assert h2.fade_ratio_g == 0.8 and h2.fade_crossover == 0.4 and h2.fade_crossover_table == (0.1,) * 24
    session.undo_last_batch()
    assert repo.load_file_settings("h2").process.fade_ratio_g == DEFAULT_WORKSPACE_CONFIG.process.fade_ratio_g


def _fade_roll(tmp_path, locked: str):
    """A controller over a real session: a roll that holds every Fade field at Green 0.9, slides h1
    (open), h2 and h3, a negative, and *locked* with its own Green 0.7."""
    from unittest.mock import patch

    from negpy.desktop.controller import AppController
    from negpy.features.process.models import ProcessMode
    from negpy.services.assets import rolls

    session, repo = _session(tmp_path)
    state = session.state
    state.uploaded_files.append({"name": "neg.tif", "path": "/r/neg.tif", "hash": "neg"})
    slide = replace(DEFAULT_WORKSPACE_CONFIG, process=replace(DEFAULT_WORKSPACE_CONFIG.process, process_mode=ProcessMode.E6))
    roll_id = rolls.create_virtual_roll(repo, "Slides", [f["path"] for f in state.uploaded_files])
    state.active_roll_id = roll_id
    rolls.set_roll_defaults(repo, roll_id, **{n: getattr(replace(slide.process, fade_ratio_g=0.9), n) for n in rolls.card_fields("fade")})
    own = replace(slide, process=replace(slide.process, fade_ratio_g=0.7))
    for f in state.uploaded_files:
        config = DEFAULT_WORKSPACE_CONFIG if f["hash"] == "neg" else own if f["hash"] == locked else slide
        repo.save_file_settings(f["hash"], config, file_path=f["path"])
    rolls.set_frame_override(repo, roll_id, locked, "fade", True)
    state.selected_indices = [0]
    state.config = session.config_for_asset(state.uploaded_files[0])
    with patch("negpy.desktop.controller.RenderWorker"), patch("negpy.desktop.controller.PreviewManager"):
        controller = AppController(session)
    return controller, session, repo, roll_id


def _stop(controller) -> None:
    import gc

    for name in ("render", "export", "thumb", "norm", "discovery", "preview_load", "prefetch_load", "scan"):
        thread = getattr(controller, f"{name}_thread")
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()
    del controller
    gc.collect()


_ROLL_ESTIMATE = dict(
    fade_ratio_r=1.0, fade_ratio_g=0.8, fade_ratio_b=1.0, fade_density_shift=0.0, fade_auto_red=False, fade_white_anchor=False
)


def test_undoing_estimate_roll_gives_a_frame_its_own_fade_and_lock_back(tmp_path):
    from negpy.services.assets import rolls

    controller, session, repo, roll_id = _fade_roll(tmp_path, locked="h2")
    try:
        h2, h3 = session.state.uploaded_files[1:3]
        hints = []
        controller.fade_roll_hint.connect(lambda *args: hints.append(args[0]))

        controller._apply_fade_roll(dict(_ROLL_ESTIMATE), "Estimated from 3 of 3 slides.")
        assert session.config_for_asset(h2).process.fade_ratio_g == 0.8
        assert session.config_for_asset(h3).process.fade_ratio_g == 0.8
        assert repo.load_file_settings("neg") == DEFAULT_WORKSPACE_CONFIG

        controller.undo_last_batch()

        assert rolls.frame_override_cards(repo, roll_id, "h2") == {"fade"}
        assert session.config_for_asset(h2).process.fade_ratio_g == 0.7
        assert session.config_for_asset(h3).process.fade_ratio_g == 0.9
        assert session.state.config.process.fade_ratio_g == 0.9
        assert hints == ["Estimated from 3 of 3 slides.", ""]
    finally:
        _stop(controller)


def test_undoing_estimate_roll_gives_the_open_frame_its_own_fade_and_lock_back(tmp_path):
    from negpy.services.assets import rolls

    controller, session, repo, roll_id = _fade_roll(tmp_path, locked="h1")
    try:
        controller._apply_fade_roll(dict(_ROLL_ESTIMATE), "")
        assert session.state.config.process.fade_ratio_g == 0.8

        controller.undo_last_batch()

        assert rolls.frame_override_cards(repo, roll_id, "h1") == {"fade"}
        assert session.state.config.process.fade_ratio_g == 0.7
        assert session.config_for_asset(session.state.uploaded_files[0]).process.fade_ratio_g == 0.7
    finally:
        _stop(controller)


def test_undoing_share_crossover_gives_the_open_frame_its_lock_back(tmp_path):
    from negpy.services.assets import rolls

    controller, session, repo, roll_id = _fade_roll(tmp_path, locked="h1")
    try:
        rolls.set_roll_defaults(repo, roll_id, fade_ratio_g=0.7)
        table = tuple(0.01 * i for i in range(16))
        controller.share_crossover(table, "space")
        assert tuple(rolls.roll_defaults(repo, roll_id)["fade_crossover_table"]) == table
        assert rolls.frame_override_cards(repo, roll_id, "h1") == set()

        controller.undo_last_batch()

        assert rolls.roll_defaults(repo, roll_id).get("fade_crossover_table") is None
        assert rolls.frame_override_cards(repo, roll_id, "h1") == {"fade"}
    finally:
        _stop(controller)


def test_reset_roll_drops_the_rolls_values_and_frame_edits_and_undo_puts_them_back(tmp_path):
    from negpy.services.assets import rolls

    controller, session, repo, roll_id = _fade_roll(tmp_path, locked="h2")
    try:
        rolls.set_roll_normalization(repo, roll_id, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))
        rolls.create_scene(repo, roll_id, "Beach", ["h1", "h3"])
        before = dict(rolls.roll_for_id(repo, roll_id))

        controller.reset_open_roll()

        entry = rolls.roll_for_id(repo, roll_id)
        assert not any(key in entry for key in rolls._ROLL_SETTINGS_KEYS)
        assert entry["member_paths"] == before["member_paths"] and entry["name"] == "Slides"
        for f in session.state.uploaded_files:
            process = session.config_for_asset(f).process
            assert process.fade_ratio_g == DEFAULT_WORKSPACE_CONFIG.process.fade_ratio_g, f["hash"]
            assert process.process_mode == DEFAULT_WORKSPACE_CONFIG.process.process_mode, f["hash"]

        controller.undo_last_batch()

        assert rolls.roll_for_id(repo, roll_id) == before
        assert "fade" in rolls.frame_override_cards(repo, roll_id, "h2")
        assert session.config_for_asset(session.state.uploaded_files[1]).process.fade_ratio_g == 0.7
        assert session.config_for_asset(session.state.uploaded_files[2]).process.fade_ratio_g == 0.9
    finally:
        _stop(controller)


def _negative_roll(tmp_path, monkeypatch, count: int = 7, locked: str = ""):
    """A controller over a real session: a roll with the Flat Field profile "old", camera negatives h1 (open)
    to h<count>, a second half frame of h2's file, a slide and a film scanner file. *locked* has its own "mine"."""
    from unittest.mock import patch

    from negpy.desktop.controller import AppController
    from negpy.features.process.models import ProcessMode
    from negpy.services.assets import flatfield, rolls

    monkeypatch.setattr(flatfield.APP_CONFIG, "flatfield_dir", str(tmp_path / "flatfield"), raising=False)
    for name in ("old", "mine"):
        flatfield.FlatFieldProfiles._write(name, _roll_flat().gain, name=name, k1=0.0, source="")
    session, repo = _session(tmp_path)
    state = session.state
    state.uploaded_files = [{"name": f"{i}.arw", "path": f"/r/{i}.arw", "hash": f"h{i}"} for i in range(1, count + 1)]
    state.uploaded_files += [
        {"name": "2.arw", "path": "/r/2.arw", "hash": "h2b"},
        {"name": "slide.arw", "path": "/r/slide.arw", "hash": "slide"},
        {"name": "lab.tif", "path": "/r/lab.tif", "hash": "lab"},
    ]
    base = DEFAULT_WORKSPACE_CONFIG
    slide = replace(base, process=replace(base.process, process_mode=ProcessMode.E6))
    mine = replace(base, flatfield=replace(base.flatfield, profile_id="mine", apply=True))
    roll_id = rolls.create_virtual_roll(repo, "Harbor", [f["path"] for f in state.uploaded_files])
    state.active_roll_id = roll_id
    rolls.set_roll_defaults(repo, roll_id, profile_id="old", apply=False)
    for f in state.uploaded_files:
        config = slide if f["hash"] == "slide" else mine if f["hash"] == locked else base
        repo.save_file_settings(f["hash"], config, file_path=f["path"])
    rolls.set_frame_override(repo, roll_id, "slide", "process", True)
    if locked:
        rolls.set_frame_override(repo, roll_id, locked, "flatfield", True)
    state.current_file_path = "/r/1.arw"
    state.selected_indices = [0]
    session.asset_model.visible_actual_indices_ordered.return_value = list(range(len(state.uploaded_files)))
    state.config = session.config_for_asset(state.uploaded_files[0])
    with patch("negpy.desktop.controller.RenderWorker"), patch("negpy.desktop.controller.PreviewManager"):
        controller = AppController(session)
    controller.flatfield_roll_requested.disconnect(controller.flatfield_roll_worker.process)
    return controller, session, repo, roll_id


def _roll_flat(**changes):
    import numpy as np

    from negpy.features.flatfield.from_roll import RollFlatField

    return RollFlatField(np.full((16, 24, 3), 1.1, np.float32), 6, 0.123)._replace(**changes)


def test_estimate_from_roll_reads_each_negative_of_a_camera_once(tmp_path, monkeypatch):
    controller, _session_, _repo, _roll = _negative_roll(tmp_path, monkeypatch, count=11)
    try:
        tasks = []
        controller.flatfield_roll_requested.connect(tasks.append)
        _session_.state.uploaded_files.reverse()  # a folder can list its files in any order; 2 comes before 10
        controller.estimate_flatfield_from_roll()
        assert list(tasks[0].files) == [f"/r/{i}.arw" for i in range(1, 12)]
        assert controller._active_batch == "flatfield_roll"
        controller.abort_active_batch()
        assert controller.flatfield_roll_worker._cancel.is_set()
        controller._on_batch_cancelled("flatfield_roll")
        assert controller._active_batch is None
    finally:
        _stop(controller)


def test_estimate_from_roll_starts_nothing_without_a_roll_or_with_too_few_negatives(tmp_path, monkeypatch):
    controller, session, _repo, _roll = _negative_roll(tmp_path, monkeypatch, count=5)
    try:
        tasks, hints = [], []
        controller.flatfield_roll_requested.connect(tasks.append)
        controller.flatfield_roll_hint.connect(lambda *args: hints.append(args))
        controller.estimate_flatfield_from_roll()
        assert "at least six" in hints[-1][0] and hints[-1][1] == "warning"
        session.state.active_roll_id = None
        controller.estimate_flatfield_from_roll()
        assert len(hints) == 1 and not tasks and controller._active_batch is None
    finally:
        _stop(controller)


def test_a_roll_estimate_becomes_the_rolls_flat_field_and_one_undo_takes_it_back(tmp_path, monkeypatch):
    from negpy.services.assets import rolls
    from negpy.services.assets.flatfield import FlatFieldProfiles

    controller, session, repo, roll_id = _negative_roll(tmp_path, monkeypatch, locked="h3")
    try:
        FlatFieldProfiles.import_gain(_roll_flat().gain, name="Harbor (estimated)")
        hints = []
        controller.flatfield_roll_hint.connect(lambda *args: hints.append(args))
        controller._active_batch = "flatfield_roll"
        controller._flatfield_roll_target = roll_id

        controller._on_flatfield_roll_finished(_roll_flat(), 7, 0)

        pid = session.state.config.flatfield.profile_id
        assert FlatFieldProfiles.get(pid).name == "Harbor (estimated) 2" and FlatFieldProfiles.load_check(pid).from_roll
        of = {f["hash"]: session.config_for_asset(f).flatfield for f in session.state.uploaded_files}
        assert (of["h1"].profile_id, of["h1"].apply) == (of["h2"].profile_id, of["h2"].apply) == (pid, True)
        assert of["h3"].profile_id == "mine"
        assert "6 of 7" in hints[-1][0] and "12%" in hints[-1][0] and hints[-1][1] == "muted"

        controller.undo_last_batch()

        assert (rolls.roll_defaults(repo, roll_id)["profile_id"], rolls.roll_defaults(repo, roll_id)["apply"]) == ("old", False)
        assert (session.state.config.flatfield.profile_id, session.state.config.flatfield.apply) == ("old", False)
        assert session.config_for_asset(session.state.uploaded_files[2]).flatfield.profile_id == "mine"
    finally:
        _stop(controller)


@pytest.mark.parametrize("reason", ["moved", "too_few"])
def test_a_refused_roll_estimate_saves_nothing_and_says_why(tmp_path, monkeypatch, reason):
    from negpy.features.flatfield.from_roll import RollFlatReason
    from negpy.services.assets.flatfield import FlatFieldProfiles

    controller, session, _repo, roll_id = _negative_roll(tmp_path, monkeypatch)
    try:
        hints = []
        controller.flatfield_roll_hint.connect(lambda *args: hints.append(args))
        controller._active_batch = "flatfield_roll"
        controller._flatfield_roll_target = roll_id
        controller._on_flatfield_roll_finished(_roll_flat(gain=None, reason=RollFlatReason(reason)), 7, 2)
        assert hints[-1][1] == "warning" and ("halves" in hints[-1][0]) == (reason == "moved")
        assert hints[-1][0].endswith("Not read: 2.")
        assert {pid for pid, _ in FlatFieldProfiles.list_profiles()} == {
            "old",
            "mine",
        } and session.state.config.flatfield.profile_id == "old"
        assert session.last_batch is None and controller._active_batch is None
    finally:
        _stop(controller)


def test_a_roll_estimate_that_ends_on_another_roll_writes_nothing(tmp_path, monkeypatch):
    from negpy.services.assets import rolls
    from negpy.services.assets.flatfield import FlatFieldProfiles

    controller, session, repo, roll_id = _negative_roll(tmp_path, monkeypatch)
    try:
        controller._active_batch = "flatfield_roll"
        controller._flatfield_roll_target = roll_id
        session.state.active_roll_id = rolls.create_virtual_roll(repo, "Other", [])
        controller._on_flatfield_roll_finished(_roll_flat(), 7, 0)
        assert {pid for pid, _ in FlatFieldProfiles.list_profiles()} == {"old", "mine"} and controller._active_batch is None
        assert rolls.roll_defaults(repo, roll_id)["profile_id"] == "old"
    finally:
        _stop(controller)


def test_undoing_a_roll_estimate_gives_the_open_frame_the_levels_it_measured_before(tmp_path, monkeypatch):
    """The print after the estimate measures the frame again and saves the reading. It is no later change."""
    from negpy.features.exposure.normalization import LogNegativeBounds

    controller, session, _repo, roll_id = _negative_roll(tmp_path, monkeypatch)
    try:
        process = replace(session.state.config.process, local_floors=(-1.3, -1.8, -2.2), local_ceils=(-0.4, -0.7, -0.9))
        session.update_config(replace(session.state.config, process=process), persist=True, render=False, record_history=False)
        controller._give_roll_flatfield(roll_id, "mine")
        assert session.state.config.process.local_floors == (0.0, 0.0, 0.0)
        controller._on_metrics_updated({"log_bounds_base": LogNegativeBounds((-1.4, -1.9, -2.3), (-0.5, -0.8, -1.0)), "source_hash": "h1"})
        assert session.state.config.process.local_floors == (-1.4, -1.9, -2.3)

        said = []
        controller.status_message_requested.connect(lambda message, *_: said.append(message))
        controller.undo_last_batch()

        assert session.state.config.process.local_floors == (-1.3, -1.8, -2.2)
        assert session.state.config.process.local_ceils == (-0.4, -0.7, -0.9)
        assert session.state.config.flatfield.profile_id == "old" and "later change" not in said[-1]
        session.undo()  # its history belongs to the batch, so the estimate is one step back as after any other batch
        assert session.state.config.flatfield.profile_id == "mine"
    finally:
        _stop(controller)


def test_undoing_a_roll_estimate_from_another_frame_updates_that_frame(tmp_path, monkeypatch):
    controller, session, _repo, roll_id = _negative_roll(tmp_path, monkeypatch)
    try:
        controller._give_roll_flatfield(roll_id, "mine")
        session.select_file(1)
        assert (session.state.current_file_hash, session.state.config.flatfield.profile_id) == ("h2", "mine")
        controller.undo_last_batch()
        assert session.state.config.flatfield.profile_id == "old"
        assert session.config_for_asset(session.state.uploaded_files[0]).flatfield.profile_id == "old"
    finally:
        _stop(controller)


def test_a_roll_estimate_counts_the_files_it_could_not_read(tmp_path, monkeypatch):
    controller, _session_, _repo, roll_id = _negative_roll(tmp_path, monkeypatch)
    try:
        hints = []
        controller.flatfield_roll_hint.connect(lambda *args: hints.append(args))
        controller._active_batch = "flatfield_roll"
        controller._flatfield_roll_target = roll_id
        controller._on_flatfield_roll_finished(_roll_flat(), 7, 2)
        assert "6 of 9" in hints[-1][0] and hints[-1][0].endswith("Not read: 2.")
    finally:
        _stop(controller)


def test_undoing_a_roll_estimate_leaves_it_on_no_frame_opened_since(tmp_path, monkeypatch):
    """Opening a frame saves the roll's profile with its measured levels, and nothing on the roll covers that edit once
    the roll has no profile again."""
    from negpy.features.exposure.normalization import LogNegativeBounds
    from negpy.services.assets import rolls

    controller, session, repo, roll_id = _negative_roll(tmp_path, monkeypatch)
    try:
        rolls.restore_roll_fields(repo, roll_id, dict.fromkeys(("profile_id", "apply"), rolls._ABSENT))
        own = replace(DEFAULT_WORKSPACE_CONFIG, flatfield=replace(DEFAULT_WORKSPACE_CONFIG.flatfield, profile_id="old", apply=True))
        repo.save_file_settings("h3", own, file_path="/r/3.arw")
        controller._give_roll_flatfield(roll_id, "mine")
        for index in (1, 2, 3):
            session.select_file(index)
            levels = LogNegativeBounds((-1.4, -1.9, -2.3), (-0.5, -0.8, -1.0))
            controller._on_metrics_updated({"log_bounds_base": levels, "source_hash": session.state.current_file_hash})
        session.select_file(4)
        assert [repo.load_file_settings(h).flatfield.profile_id for h in ("h2", "h3", "h4")] == ["mine"] * 3
        rolls.set_frame_override(repo, roll_id, "h4", "flatfield", True)  # chosen for this frame by hand

        controller.undo_last_batch()

        assert [repo.load_file_settings(h).flatfield.profile_id for h in ("h2", "h3", "h4")] == ["", "old", "mine"]
        assert repo.load_file_settings("h2").process.local_floors == (0.0, 0.0, 0.0)
    finally:
        _stop(controller)


def _open_and_measure(controller, session, index: int, floors=(-1.4, -1.9, -2.3)) -> str:
    """Opens a frame and gives it a reading, as its first print does. Returns its hash."""
    from negpy.features.exposure.normalization import LogNegativeBounds

    session.select_file(index)
    file_hash = session.state.current_file_hash
    controller._on_metrics_updated({"log_bounds_base": LogNegativeBounds(floors, (-0.5, -0.8, -1.0)), "source_hash": file_hash})
    return file_hash


@pytest.mark.parametrize("since", ["never edited", "from a sidecar", "arrived", "split", "forked", "forked and locked"])
def test_undoing_a_roll_estimate_reaches_frames_it_had_no_saved_edit_of(tmp_path, monkeypatch, since):
    from negpy.services.assets import rolls

    controller, session, repo, roll_id = _negative_roll(tmp_path, monkeypatch)
    try:
        if since == "arrived":
            rolls.set_roll_defaults(repo, roll_id, analysis_buffer=0.05)  # a roll holds more than its Flat Field
        else:
            rolls.restore_roll_fields(repo, roll_id, dict.fromkeys(("profile_id", "apply"), rolls._ABSENT))
        files, expected = session.state.uploaded_files, ("", False)
        if since in ("never edited", "from a sidecar"):
            repo.delete_file_settings("h2")
        if since == "from a sidecar":
            expected = ("old", True)
            flat = replace(DEFAULT_WORKSPACE_CONFIG.flatfield, profile_id="old", apply=True)
            beside, plain = replace(DEFAULT_WORKSPACE_CONFIG, flatfield=flat), session.config_for_asset
            unsaved = lambda f: f["hash"] == "h2" and not repo.load_file_settings("h2") and not rolls.roll_defaults(repo, roll_id)  # noqa: E731
            monkeypatch.setattr(session, "config_for_asset", lambda f: beside if unsaved(f) else plain(f))
        controller._give_roll_flatfield(roll_id, "mine")
        forked = rolls.roll_edit_hash("h2", roll_id)
        file_hash = {"arrived": "h9", "split": "h2#2", "forked": forked, "forked and locked": forked}.get(since, "h2")
        if since == "arrived":
            expected = ("old", False)  # the roll's own value from before
            files.append({"name": "9.arw", "path": "/r/9.arw", "hash": file_hash})
        else:
            files[1] = {**files[1], "hash": file_hash}
        assert _open_and_measure(controller, session, next(i for i, f in enumerate(files) if f["hash"] == file_hash)) == file_hash
        session.select_file(3)
        assert repo.load_file_settings(file_hash).flatfield.profile_id == "mine"
        if since == "forked":
            session.state.active_roll_id = "another roll"  # whose files say nothing about this one's own edits
        if since == "forked and locked":
            rolls.set_frame_override(repo, roll_id, "h2", "flatfield", True)
            expected = ("mine", True)

        controller.undo_last_batch()

        flat = repo.load_file_settings(file_hash).flatfield
        assert (flat.profile_id, flat.apply) == expected
    finally:
        _stop(controller)


@pytest.mark.parametrize("since", [{}, {"analysis_buffer": 0.2}, {"lock_bounds": True}])
def test_undoing_a_roll_estimate_gives_a_frame_opened_since_its_levels_back(tmp_path, monkeypatch, since):
    """They may have been pasted from another frame, so measuring again would not bring them back. They are wrong
    for a frame that measures another area since, and levels locked since stay."""
    controller, session, repo, roll_id = _negative_roll(tmp_path, monkeypatch)
    try:
        own = session.config_for_asset(session.state.uploaded_files[1])
        pasted = replace(own.process, local_floors=(-1.3, -1.8, -2.2), local_ceils=(-0.4, -0.7, -0.9))
        repo.save_file_settings("h2", replace(own, process=pasted), file_path="/r/2.arw")
        controller._give_roll_flatfield(roll_id, "mine")
        _open_and_measure(controller, session, 1)
        session.select_file(3)
        now = repo.load_file_settings("h2")
        assert now.process.local_floors == (-1.4, -1.9, -2.3)
        repo.save_file_settings("h2", replace(now, process=replace(now.process, **since)), file_path="/r/2.arw")

        controller.undo_last_batch()

        back = repo.load_file_settings("h2").process
        expected = (pasted.local_floors, pasted.local_ceils)
        if since:
            expected = (now.process.local_floors, now.process.local_ceils) if "lock_bounds" in since else ((0.0,) * 3, (0.0,) * 3)
        assert (back.local_floors, back.local_ceils) == expected
    finally:
        _stop(controller)


def test_undoing_a_roll_estimate_changes_history_but_no_work_print_and_no_other_profile(tmp_path, monkeypatch):
    controller, session, repo, roll_id = _negative_roll(tmp_path, monkeypatch)

    def profiles(file_hash: str) -> list:
        steps = [repo.load_history_step(file_hash, i) for i in range(10)]
        return [s.flatfield.profile_id for s in steps if s is not None]

    try:
        controller._give_roll_flatfield(roll_id, "mine")
        _open_and_measure(controller, session, 1)
        repo.save_work_print("h2", "with the estimate", session.state.config)
        session.select_file(3)
        chosen = repo.load_file_settings("h2")
        later = replace(chosen, flatfield=replace(chosen.flatfield, profile_id="later"))
        repo.save_file_settings("h3", later, file_path="/r/3.arw")  # another profile since, with no lock
        session.push_external_history("h2", later, chosen)
        assert profiles("h2") == ["later", "mine"]

        controller.undo_last_batch()

        assert profiles("h2")[0] == "later" and "mine" not in profiles("h2")
        assert repo.load_file_settings("h3").flatfield.profile_id == "later"
        assert repo.load_work_print("h2", "with the estimate").flatfield.profile_id == "mine"
        assert "mine" in profiles("h1")  # the batch's own frame: one more undo there shows the estimate again
    finally:
        _stop(controller)


def test_undoing_a_roll_estimate_updates_the_open_frame_in_another_roll_too(tmp_path, monkeypatch):
    """Rolls share the edit of a scan that is in both, so the next change would save the profile again."""
    controller, session, repo, roll_id = _negative_roll(tmp_path, monkeypatch)
    try:
        controller._give_roll_flatfield(roll_id, "mine")
        _open_and_measure(controller, session, 1)
        assert session.state.config.flatfield.profile_id == "mine"
        session.state.active_roll_id = "another roll"
        controller.undo_last_batch()
        assert session.state.config.flatfield.profile_id != "mine"
        session.update_config(replace(session.state.config, exposure=replace(session.state.config.exposure, density=1.4)), persist=True)
        assert repo.load_file_settings("h2").flatfield.profile_id != "mine"
    finally:
        _stop(controller)


@pytest.mark.parametrize("case", ["measured since", "locked", "same as before", "pasted while off", "other setting, turned since"])
def test_undo_keeps_levels_unless_they_were_read_off_another_picture(tmp_path, case):
    session, repo = _session(tmp_path)
    levels = dict(local_floors=(-1.3, -1.8, -2.2), local_ceils=(-0.4, -0.7, -0.9))
    base, source, other = DEFAULT_WORKSPACE_CONFIG, session.state.config, case == "other setting, turned since"
    if other:
        session.state.config = replace(source, process=replace(source.process, analysis_buffer=0.12))
    else:
        flat = replace(base.flatfield, profile_id="mine", apply=case != "pasted while off")
        session.state.config = replace(source, flatfield=flat)
    before = {} if case in ("measured since", "pasted while off") else levels
    own = replace(base, process=replace(base.process, lock_bounds=case == "locked", **before))
    if other:
        own = replace(own, geometry=replace(own.geometry, crop_rect=(0.1, 0.2, 0.8, 0.9), crop_from_auto=False))
    repo.save_file_settings("h2", own, file_path="/r/h2.tif")
    session.state.selected_indices = [0, 1]
    session.sync_selected_settings(rows_for_fields(["analysis_buffer" if other else "profile_id"]))
    if other:
        session.state.selected_indices = [1]
        session.rotate_selected_frames(1)
    else:
        now = repo.load_file_settings("h2")
        assert now.flatfield != own.flatfield
        repo.save_file_settings("h2", replace(now, process=replace(now.process, **levels)), file_path="/r/h2.tif")

    assert session.undo_last_batch()[0] == 1

    kept = repo.load_file_settings("h2").process.local_floors == levels["local_floors"]
    assert kept is (case not in ("measured since", "other setting, turned since"))


@pytest.mark.parametrize("since", ["white balance", "crop turned"])
def test_undoing_another_batch_puts_no_levels_of_another_picture_back(tmp_path, monkeypatch, since):
    """Levels from before that batch were read off another picture, so a print with them has a color cast."""
    controller, session, repo, _roll = _negative_roll(tmp_path, monkeypatch)
    try:
        own = replace(DEFAULT_WORKSPACE_CONFIG.process, local_floors=(-1.3, -1.8, -2.2), local_ceils=(-0.4, -0.7, -0.9))
        repo.save_file_settings("h2", replace(DEFAULT_WORKSPACE_CONFIG, process=own), file_path="/r/2.arw")
        geometry = replace(session.state.config.geometry, crop_rect=(0.1, 0.2, 0.8, 0.9), crop_from_auto=False)
        session.update_config(replace(session.state.config, geometry=geometry), persist=True, render=False)
        session.state.selected_indices = [0, 1]
        session.sync_selected_settings(rows_for_fields(["crop_rect"]))
        assert repo.load_file_settings("h2").process.local_floors == (0.0, 0.0, 0.0)
        if since == "white balance":
            _write_offscreen(session, repo, "h2", lambda c: replace(c, process=replace(c.process, linear_raw=not c.process.linear_raw)))
        else:
            session.state.selected_indices = [1]
            session.rotate_selected_frames(1)
        _open_and_measure(controller, session, 1)
        session.select_file(3)
        controller.undo_last_batch()
        # The new reading stays, or the frame measures again.
        assert repo.load_file_settings("h2").process.local_floors in ((-1.4, -1.9, -2.3), (0.0, 0.0, 0.0))
    finally:
        _stop(controller)


@pytest.mark.parametrize("since", ["split", "forked"])
def test_undoing_a_roll_estimate_gives_old_levels_to_the_same_picture_only(tmp_path, monkeypatch, since):
    """Half of a frame split since has the frame's old profile, but its levels are of another picture."""
    from negpy.services.assets import rolls

    controller, session, repo, roll_id = _negative_roll(tmp_path, monkeypatch)
    try:
        rolls.restore_roll_fields(repo, roll_id, dict.fromkeys(("profile_id", "apply"), rolls._ABSENT))
        rolls.set_roll_defaults(repo, roll_id, analysis_buffer=0.05)  # a roll holds more than its Flat Field
        base = DEFAULT_WORKSPACE_CONFIG
        process = replace(base.process, local_floors=(-1.3, -1.8, -2.2), local_ceils=(-0.4, -0.7, -0.9))
        own = replace(base, process=process, flatfield=replace(base.flatfield, profile_id="old", apply=True))
        repo.save_file_settings("h2", own, file_path="/r/2.arw")
        controller._give_roll_flatfield(roll_id, "mine")
        file_hash = {"split": "h2#2", "forked": rolls.roll_edit_hash("h2", roll_id)}[since]
        session.state.uploaded_files[1] = {**session.state.uploaded_files[1], "hash": file_hash}
        measured = replace(process, local_floors=(-3.2, -3.7, -3.8))
        repo.save_file_settings(
            file_hash, replace(own, flatfield=replace(own.flatfield, profile_id="mine"), process=measured), file_path="/r/2.arw"
        )

        controller.undo_last_batch()

        back = repo.load_file_settings(file_hash)
        assert (back.flatfield.profile_id, back.flatfield.apply) == ("old", True)
        assert back.process.local_floors == (process.local_floors if since == "forked" else (0.0, 0.0, 0.0))
    finally:
        _stop(controller)


def test_undo_leaves_levels_of_the_step_a_frame_was_taken_back_to(tmp_path, monkeypatch):
    """Ctrl+Z past a Flat Field batch, to a step with another crop: the reading that follows is of that crop."""
    from negpy.features.exposure.normalization import LogNegativeBounds

    controller, session, repo, _roll = _negative_roll(tmp_path, monkeypatch)
    try:
        base = DEFAULT_WORKSPACE_CONFIG
        step = replace(base, geometry=replace(base.geometry, crop_rect=(0.3, 0.3, 0.6, 0.7), crop_from_auto=False))
        own = replace(base, process=replace(base.process, local_floors=(-1.3, -1.8, -2.2), local_ceils=(-0.4, -0.7, -0.9)))
        repo.save_file_settings("h2", own, file_path="/r/2.arw")
        session.push_external_history("h2", step, own)
        session.state.config = replace(session.state.config, flatfield=replace(base.flatfield, profile_id="mine", apply=True))
        session.state.selected_indices = [0, 1]
        session.sync_selected_settings(rows_for_fields(["profile_id"]))
        _open_and_measure(controller, session, 1, (-1.35, -1.85, -2.25))
        for _ in range(5):
            if session.state.config.geometry.crop_rect != step.geometry.crop_rect:
                session.undo()
        assert session.state.config.geometry.crop_rect == step.geometry.crop_rect and controller.can_undo_batch()
        reading = LogNegativeBounds((-1.0, -1.5, -1.9), (-0.5, -0.8, -1.0))
        controller._on_metrics_updated({"log_bounds_base": reading, "source_hash": "h2"})

        controller.undo_last_batch()

        assert session.state.config.process.local_floors in ((-1.0, -1.5, -1.9), (0.0, 0.0, 0.0))
    finally:
        _stop(controller)


def test_a_frame_that_arrived_after_a_roll_estimate_ends_as_a_new_frame_starts(tmp_path, monkeypatch):
    from negpy.services.assets import rolls

    controller, session, repo, roll_id = _negative_roll(tmp_path, monkeypatch)
    try:
        rolls.restore_roll_fields(repo, roll_id, dict.fromkeys(("profile_id", "apply"), rolls._ABSENT))
        repo.save_global_setting("flatfield_active_profile", "old")  # the user's own shot of the light
        controller._give_roll_flatfield(roll_id, "mine")
        session.state.uploaded_files.append({"name": "9.arw", "path": "/r/9.arw", "hash": "h9"})
        _open_and_measure(controller, session, len(session.state.uploaded_files) - 1)
        session.select_file(3)
        controller.undo_last_batch()
        flat = session.config_for_asset(session.state.uploaded_files[-1]).flatfield
        assert (flat.profile_id, flat.apply) == ("old", True)
    finally:
        _stop(controller)


@pytest.mark.parametrize("batch", ["estimate", "estimate, next frame opened", "other"])
def test_a_new_roll_average_keeps_the_undo_of_an_estimate_only(tmp_path, monkeypatch, batch):
    """A roll's Flat Field changes what its frames measure, so the average runs again by itself, while the user may
    step on to the next frame. After any other batch a new average is a later edit of the open frame."""
    controller, session, repo, roll_id = _negative_roll(tmp_path, monkeypatch)
    try:
        average = dict(use_luma_average=True, use_color_average=True, use_cast_average=True, baseline_source=f"roll:{roll_id}")
        process = replace(session.state.config.process, locked_floors=(-1.1, -1.7, -2.0), locked_ceils=(-0.3, -0.7, -0.6), **average)
        session.update_config(replace(session.state.config, process=process), persist=True, render=False, record_history=False)
        next_frame = repo.load_file_settings("h2")
        repo.save_file_settings("h2", replace(next_frame, process=process), file_path="/r/2.arw")
        if batch != "other":
            controller._give_roll_flatfield(roll_id, "mine")
        else:
            session.state.selected_indices = [0, 1]
            session.sync_selected_settings(rows_for_fields(["density"]))
            assert controller.can_undo_batch()

        if "next" in batch:
            session.select_file(1)
        assert controller._refresh_riding_frames(None, (-1.2, -1.8, -2.1), (-0.4, -0.8, -0.7), None) == 2

        assert session.state.config.process.locked_floors == (-1.2, -1.8, -2.1)
        assert controller.can_undo_batch() is (batch != "other")
        controller.undo_last_batch()
        assert session.state.config.flatfield.profile_id == "old"
    finally:
        _stop(controller)


def test_undo_clears_levels_that_belong_to_another_picture(tmp_path, monkeypatch):
    """The levels from before the batch were read off the picture as it was decoded then."""
    from negpy.features.exposure.normalization import LogNegativeBounds

    controller, session, _repo, roll_id = _negative_roll(tmp_path, monkeypatch)
    try:
        process = replace(session.state.config.process, local_floors=(-1.3, -1.8, -2.2), local_ceils=(-0.4, -0.7, -0.9))
        session.update_config(replace(session.state.config, process=process), persist=True, render=False, record_history=False)
        controller._give_roll_flatfield(roll_id, "mine")
        batch, config = session.last_batch, session.state.config
        session.update_config(
            replace(config, process=replace(config.process, linear_raw=not config.process.linear_raw)), persist=True, render=False
        )
        session.last_batch = batch  # a change no batch records, such as Setup for the whole roll
        levels = LogNegativeBounds((-1.4, -1.9, -2.3), (-0.5, -0.8, -1.0))
        controller._on_metrics_updated({"log_bounds_base": levels, "source_hash": "h1"})

        controller.undo_last_batch()

        assert session.state.config.flatfield.profile_id == "old"
        assert session.state.config.process.linear_raw is not config.process.linear_raw
        assert session.state.config.process.local_floors == (0.0, 0.0, 0.0)
    finally:
        _stop(controller)


@pytest.mark.parametrize("outcome", ["done", "abort", "error"])
def test_a_roll_estimate_runs_to_its_end_and_the_next_one_can_start(tmp_path, monkeypatch, outcome):
    import numpy as np

    from negpy.desktop.workers import flatfield_roll

    controller, session, _repo, _roll = _negative_roll(tmp_path, monkeypatch)
    try:
        worker, progress, said, hints = controller.flatfield_roll_worker, [], [], []
        frame = np.full((60, 90, 3), 0.2, np.float32)
        worker._preview_service = SimpleNamespace(load_linear_preview=lambda *_args, **_kwargs: (frame, None, {}))
        controller.flatfield_roll_requested.connect(worker.process, Qt.ConnectionType.DirectConnection)
        controller.batch_progress.connect(lambda done, total, _name: progress.append((done, total)))
        controller.status_message_requested.connect(lambda text, _ms, kind: said.append((kind, text)))
        controller.flatfield_roll_hint.connect(lambda *args: hints.append(args))
        ends = [outcome, "done"]

        def estimate(_frames):
            end = ends.pop(0)
            if end == "abort":
                controller.abort_active_batch()
            if end == "error":
                raise ValueError("broken")
            return _roll_flat()

        monkeypatch.setattr(flatfield_roll, "estimate_roll_flat", estimate)
        controller.estimate_flatfield_from_roll()
        assert controller._active_batch is None and (progress[0], progress[-1]) == ((1, 7), (7, 7)) and hints[0] == ("", "muted")
        assert (session.state.config.flatfield.profile_id == "old") == (outcome != "done")
        assert any(kind == "error" and "broken" in text for kind, text in said) == (outcome == "error")

        controller.estimate_flatfield_from_roll()
        assert session.state.config.flatfield.profile_id != "old" and not ends
    finally:
        _stop(controller)


def test_a_refused_roll_estimate_is_said_outside_the_card_too_and_blames_the_right_thing(tmp_path, monkeypatch):
    from negpy.features.flatfield.from_roll import RollFlatReason

    controller, _session_, _repo, roll_id = _negative_roll(tmp_path, monkeypatch)
    try:
        said = []
        controller.status_message_requested.connect(lambda text, _ms, kind: said.append((kind, text)))
        controller._flatfield_roll_target = roll_id
        controller._active_batch = "flatfield_roll"
        controller._on_flatfield_roll_finished(_roll_flat(gain=None, reason=RollFlatReason.TOO_FEW), 1, 6)
        assert said[-1][0] == "warning" and "could be read" in said[-1][1] and "clear film" not in said[-1][1]
    finally:
        _stop(controller)


def test_estimate_from_roll_leaves_composites_out(tmp_path, monkeypatch):
    controller, session, _repo, _roll = _negative_roll(tmp_path, monkeypatch, count=8)
    try:
        session.state.uploaded_files[2].update(green_path="/r/g.arw", blue_path="/r/b.arw")
        session.state.uploaded_files[3].update(stitch_paths=["/r/part.arw"])
        session.state.uploaded_files[4].update(hdr_paths=["/r/dark.arw"])
        assert controller._flatfield_roll_files() == [f"/r/{i}.arw" for i in (1, 2, 6, 7, 8)]
    finally:
        _stop(controller)


def test_the_other_frames_thumbnails_follow_a_roll_estimate_and_its_undo(tmp_path, monkeypatch):
    controller, session, _repo, roll_id = _negative_roll(tmp_path, monkeypatch, locked="h3")
    try:
        changed = []
        session.frames_edited_offscreen.connect(changed.append)
        controller._give_roll_flatfield(roll_id, "mine")
        controller.undo_last_batch()
        assert [("h2" in c, "h3" in c) for c in changed if "h2" in c] == [(True, False)] * 2
    finally:
        _stop(controller)
