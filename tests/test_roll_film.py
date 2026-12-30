"""The first sure film reading of a new roll sets its Film Mode, says so, and one Undo takes it back."""

from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest

from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager
from negpy.features.exposure.normalization import LogNegativeBounds
from negpy.features.geometry.logic import autocrop_detection_key
from negpy.features.process.logic import FilmReading
from negpy.features.lab.models import LabConfig
from negpy.features.process.models import (
    ProcessMode,
    SourceEncoding,
    with_process_mode,
)
from negpy.infrastructure.loaders.source_kind import with_scanner_positive_default
from negpy.infrastructure.scanners.params import FilmType
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.assets import rolls
from negpy.services.assets.capture_facts import record_capture_facts
from negpy.services.assets.sidecar import write_sidecar
from negpy.services.assets.thumbnails import asset_thumbnail_key
from negpy.services.rendering.image_processor import ArmedCrop, MeterBox
from negpy.services.rendering.source_identity import source_token


@pytest.fixture
def desk(tmp_path, qapp):
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    session = DesktopSessionManager(repo)
    with patch("negpy.desktop.controller.RenderWorker"), patch("negpy.desktop.controller.PreviewManager"):
        controller = AppController(session)
    controller.request_render = MagicMock()
    controller.redrawn = []
    controller.refresh_thumbnails_for = lambda hashes, announce=True: hashes and controller.redrawn.append((sorted(hashes), announce))
    controller.load_file = lambda path, **_: None
    controller.said = []
    controller.status_message_requested.connect(lambda text, *_: controller.said.append(text))
    state = session.state
    state.uploaded_files = [{"name": f"{h}.tif", "path": f"/r/{h}.tif", "hash": h} for h in ("h1", "h2", "h3")]
    session.asset_model.refresh()
    state.selected_file_idx, state.selected_indices = 1, [1]
    state.current_file_hash, state.current_file_path = "h2", "/r/h2.tif"
    state.config = session.config_for_asset(state.uploaded_files[1])
    # h3 was opened before and could not tell its film, h1 never.
    opened = replace(state.config, process=replace(state.config.process, source_color=True))
    repo.save_file_settings("h3", opened, file_path="/r/h3.tif")
    yield controller
    controller.cleanup()


@pytest.fixture
def negatives(desk):
    """The same desk with color negatives, which open as slides because the last roll was slides."""
    session, state = desk.session, desk.state
    session.repo.save_global_setting("sticky_config", {"process_mode": ProcessMode.E6, "positive_source": True})
    state.config = session.config_for_asset(state.uploaded_files[1])
    session.repo.save_file_settings("h3", state.config, file_path="/r/h3.tif")
    return desk


def _open_roll(controller):
    repo, state = controller.session.repo, controller.state
    state.active_roll_id = rolls.create_virtual_roll(repo, "Roll", [f["path"] for f in state.uploaded_files])
    return state.active_roll_id


def _read(controller, film=ProcessMode.E6, sure=True):
    """The open photo has loaded and its film was read."""
    controller._store_film(FilmReading(film, film == ProcessMode.C41, sure))


def _look_at(controller, index, film=ProcessMode.E6, sure=True):
    """Opens another photo; its load saves what the roll gives it into its own edit."""
    controller.session.select_file(index)
    _read(controller, film, sure)


def _edit(controller, file_hash, **exposure):
    """A photo that is not open got an edit by hand."""
    asset = next(f for f in controller.state.uploaded_files if f["hash"] == file_hash)
    config = controller.session.config_for_asset(asset)
    edited = replace(config, exposure=replace(config.exposure, **exposure))
    controller.session.push_external_history(file_hash, config, edited)
    controller.session.repo.save_file_settings(file_hash, edited, file_path=asset["path"])


def _measure(controller, floor):
    """A render of the open photo has measured its bounds."""
    bounds = LogNegativeBounds(floors=(floor,) * 3, ceils=(-0.1,) * 3)
    controller._on_metrics_updated({"source_hash": controller.state.current_file_hash, "log_bounds_base": bounds})


def _find_the_crop(controller):
    """A render of the open photo has found where to measure."""
    box = MeterBox((0.1, 0.1, 0.9, 0.9), "key", autocrop_detection_key(controller.state.config.geometry))
    controller._freeze_resolved_meter({"meter_resolved": box})


def _modes(controller):
    """The Film Mode each photo shows, or would open with."""
    state, opens = controller.state, controller.session.config_for_asset
    configs = [state.config if f["hash"] == state.current_file_hash else opens(f) for f in state.uploaded_files]
    return [c.process.process_mode for c in configs]


def _stored(controller):
    """Every saved edit, and what a new photo starts from."""
    repo = controller.session.repo
    return {h: repo.load_file_settings(h) for h in ("h1", "h2", "h3")}, repo.get_global_setting("sticky_config")


@pytest.mark.parametrize("film", [ProcessMode.E6, ProcessMode.C41])
def test_the_first_sure_reading_sets_the_roll_and_one_undo_takes_it_back(desk, request, film):
    if film == ProcessMode.C41:
        request.getfixturevalue("negatives")
    _open_roll(desk)
    fresh = {"name": "new.tif", "path": "/r/new.tif", "hash": "new"}
    opened_as = desk.state.config.process.process_mode
    assert _modes(desk) == [opened_as] * 3 and opened_as != film

    def processes():
        # Opening a photo stores what its scan measures; that is no setting.
        configs = [desk.session.config_for_asset(f) for f in (*desk.state.uploaded_files, fresh)]
        return [replace(c.process, source_color=None) for c in configs]

    before = processes()
    _read(desk, film)
    assert _modes(desk) == [film] * 3 and desk.state.config.process.process_mode == film
    positive = [desk.session.config_for_asset(f).process.positive_source for f in desk.state.uploaded_files]
    assert positive == [film == ProcessMode.E6] * 3, "a slide TIFF starts as a positive"
    said = {ProcessMode.E6: "slide film. The roll was set to Slide.", ProcessMode.C41: "a color negative. The roll was set to Color."}
    assert desk.said[-1] == f"This looks like {said[film]}"
    assert desk.session.last_batch is not None and desk.state.max_history_index == 0, "Undo is on offer, and it is no edit"

    desk.undo_last_batch()
    assert processes() == before
    for i in (0, 1, 2):
        _look_at(desk, i, film)
    assert _modes(desk) == [opened_as] * 3, "an Undo sticks"


def test_a_reading_that_is_not_sure_leaves_it_to_the_next_frame(desk):
    _open_roll(desk)
    _read(desk, sure=False)
    _look_at(desk, 0, sure=False)
    assert _modes(desk) == [ProcessMode.C41] * 3 and desk.said == []
    _look_at(desk, 2)
    assert _modes(desk) == [ProcessMode.E6] * 3


def test_the_first_sure_reading_counts_when_it_agrees_too(desk):
    """Otherwise the one slide in a roll of negatives would turn all of them."""
    _open_roll(desk)
    _read(desk, ProcessMode.C41)
    for i in (0, 2):
        _look_at(desk, i)
    assert _modes(desk) == [ProcessMode.C41] * 3 and desk.said == []


def _edit_the_open_one(desk, roll_id):
    config = desk.state.config
    desk.apply_config(replace(config, exposure=replace(config.exposure, density=0.4)), persist=True)


def _pick_a_mode_by_hand(desk, roll_id):
    desk.set_process_mode(ProcessMode.BW)
    desk.set_process_mode(ProcessMode.C41)


@pytest.mark.parametrize(
    "touch",
    [
        _edit_the_open_one,
        _pick_a_mode_by_hand,
        lambda desk, roll_id: _edit(desk, "h3", density=0.4),
        lambda desk, roll_id: rolls.set_roll_defaults(desk.session.repo, roll_id, process_mode=ProcessMode.C41),
        lambda desk, roll_id: rolls.set_frame_override(desk.session.repo, roll_id, "h2", "film", True),
        lambda desk, roll_id: record_capture_facts(desk.session.repo, "/r/h2.tif", "", None, FilmType.NEGATIVE.value),
    ],
    ids=["the open one edited", "a mode picked", "another one edited", "the roll has a mode", "the frame has its own", "the scan was told"],
)
def test_a_roll_somebody_has_worked_on_stays_as_it_is(desk, touch):
    touch(desk, _open_roll(desk))
    before = _modes(desk)
    for i in (1, 0, 2):
        _look_at(desk, i)
    assert _modes(desk) == before and not any(text.startswith("This looks like") for text in desk.said)


@pytest.mark.parametrize("in_roll", [True, False])
def test_the_reading_changes_no_saved_edit_and_nothing_carried(desk, in_roll):
    if in_roll:
        _open_roll(desk)
    desk.state.config = replace(desk.state.config, process=replace(desk.state.config.process, source_color=True))
    stored = _stored(desk)
    _read(desk)
    assert _stored(desk) == stored and not desk.state.is_dirty
    desk.session.set_sticky_settings_enabled(False)
    assert _modes(desk)[:2] == [ProcessMode.E6] * 2, "it does not need them"


def test_photos_in_no_roll_follow_until_they_have_an_edit(desk):
    """One opened before keeps its own until it is read itself."""
    _read(desk)
    assert _modes(desk) == [ProcessMode.E6, ProcessMode.E6, ProcessMode.C41]
    assert desk.said == ["This looks like slide film. Film Mode was set to Slide."]
    assert desk.redrawn == [(["h1"], False)]
    _look_at(desk, 0)
    assert len(desk.said) == 1, "it opened right"
    _look_at(desk, 2)
    assert _modes(desk) == [ProcessMode.E6] * 3 and len(desk.said) == 2
    _look_at(desk, 1)
    assert _modes(desk) == [ProcessMode.E6] * 3 and len(desk.said) == 2, "its edit was saved"


def test_a_photo_of_another_film_in_no_roll_leaves_the_others(desk):
    desk.state.uploaded_files += [{"name": f"{h}.tif", "path": f"/r/{h}.tif", "hash": h} for h in ("h4", "h5")]
    desk.session.asset_model.refresh()
    _read(desk)
    _look_at(desk, 3, ProcessMode.C41)
    assert _modes(desk) == [ProcessMode.E6, ProcessMode.E6, ProcessMode.C41, ProcessMode.C41, ProcessMode.E6]
    desk.state.active_roll_id = rolls.create_virtual_roll(desk.session.repo, "Roll", ["/r/h5.tif"])
    rolls.set_roll_defaults(desk.session.repo, desk.state.active_roll_id, process_mode=ProcessMode.C41)
    assert _modes(desk)[4] == ProcessMode.C41, "and in a roll it follows the roll"


def test_photos_of_two_films_in_no_roll_each_get_their_own(desk):
    films = (ProcessMode.E6, ProcessMode.C41, ProcessMode.E6)
    desk.session.repo.save_file_settings("h3", with_process_mode(desk.state.config, ProcessMode.C41), file_path="/r/h3.tif")
    for i in (1, 0, 2, 0, 1):
        _look_at(desk, i, films[i])
    assert _modes(desk) == list(films)


def test_an_undo_covers_every_photo_in_no_roll(desk):
    _read(desk)
    desk.undo_last_batch()
    for i in (0, 1, 2):
        _look_at(desk, i)
    assert _modes(desk) == [ProcessMode.C41] * 3
    desk.state.uploaded_files.append({"name": "new.tif", "path": "/new/new.tif", "hash": "new"})
    desk.session.asset_model.refresh()
    _look_at(desk, 3)
    assert _modes(desk)[3] == ProcessMode.E6, "one loaded later is read"


def test_a_mode_picked_by_hand_covers_every_photo_in_no_roll(desk):
    desk.set_process_mode(ProcessMode.BW)
    desk.set_process_mode(ProcessMode.C41)
    for i in (0, 1, 2):
        _look_at(desk, i)
    assert _modes(desk) == [ProcessMode.C41] * 3 and desk.said == []


def _open_another_roll(desk, *hashes):
    desk.state.uploaded_files = [{"name": f"{h}.tif", "path": f"/n/{h}.tif", "hash": h} for h in hashes]
    desk.session.asset_model.refresh()
    paths = [f["path"] for f in desk.state.uploaded_files]
    desk.state.active_roll_id = rolls.create_virtual_roll(desk.session.repo, "Other", paths)


@pytest.mark.parametrize("sure", [True, False])
@pytest.mark.parametrize("edited", [True, False])
def test_a_roll_of_slides_seen_in_between_does_not_reach_the_roll_before(desk, sure, edited):
    """Looking at slides carries nothing. An edit of one carries Slide, but not to a roll whose film was read."""
    state = desk.state
    first, files = _open_roll(desk), state.uploaded_files
    _read(desk, ProcessMode.C41, sure)
    desk.session.repo.save_file_settings("h2", state.config, file_path="/r/h2.tif")
    _open_another_roll(desk, "n1", "n2")
    _look_at(desk, 0)
    _measure(desk, -2.0)
    if edited:
        _edit_the_open_one(desk, None)
    assert _modes(desk) == [ProcessMode.E6] * 2

    state.uploaded_files, state.active_roll_id = files, first
    desk.session.asset_model.refresh()
    desk.session.select_file(0)
    assert state.config.process.process_mode == (ProcessMode.E6 if edited and not sure else ProcessMode.C41)
    assert not state.config.process.positive_source or edited and not sure

    desk.set_process_mode(ProcessMode.BW)
    fresh = {"name": "new.tif", "path": "/r/new.tif", "hash": "new"}
    assert desk.session.config_for_asset(fresh).process.process_mode == ProcessMode.BW, "a pick by hand carries as before"


@pytest.mark.parametrize("in_roll", [True, False])
@pytest.mark.parametrize("half", [0, 2])
def test_an_edit_kept_beside_the_file_counts_as_one(desk, tmp_path, in_roll, half):
    """It has no history here: the photos were edited on another computer."""
    config = with_process_mode(desk.state.config, ProcessMode.BW)
    for f in desk.state.uploaded_files:
        f["path"] = str(tmp_path / f["name"])
    index = 2 if in_roll else 1
    kept = desk.state.uploaded_files[index]
    kept["half"] = half
    write_sidecar(kept["path"], config, half=half)
    desk.session.repo.save_file_settings(kept["hash"], config, file_path=kept["path"])
    if in_roll:
        _open_roll(desk)
    desk.session.select_file(1)
    before = _modes(desk)
    assert before[index] == ProcessMode.BW
    _read(desk)
    assert _modes(desk) == before and desk.said == []


@pytest.mark.parametrize("in_roll", [True, False])
def test_an_edit_during_the_first_load_counts_as_one(desk, in_roll):
    if in_roll:
        _open_roll(desk)
    _edit_the_open_one(desk, None)
    _read(desk)
    assert _modes(desk) == [ProcessMode.C41] * 3 and desk.said == []


@pytest.mark.parametrize("in_roll", [True, False])
def test_a_reset_keeps_the_film_read(desk, in_roll):
    """In a roll that opened right it is not the roll's own setting, but a new frame gets it too."""
    if in_roll:
        _open_roll(desk)
        desk.state.config = with_scanner_positive_default(with_process_mode(desk.state.config, ProcessMode.E6), "/r/h2.tif")
    _read(desk)
    _edit_the_open_one(desk, None)
    desk.session.reset_settings()
    process = desk.state.config.process
    assert (process.process_mode, process.positive_source) == (ProcessMode.E6, True)
    assert desk.state.config.exposure.cast_removal_strength == 0.0, "as a slide starts"
    if in_roll:
        assert "process_mode" not in rolls.roll_defaults(desk.session.repo, desk.state.active_roll_id)


@pytest.mark.parametrize("undone", [True, False])
def test_reset_roll_keeps_the_film_read_unless_it_was_undone(desk, undone):
    """It drops the roll's own Film Mode, and no later reading sets it: every frame has an edit then."""
    roll_id = _open_roll(desk)
    _read(desk)
    if undone:
        desk.undo_last_batch()
    expected = _modes(desk)
    assert expected == [ProcessMode.C41 if undone else ProcessMode.E6] * 3
    desk.reset_open_roll()
    assert "process_mode" not in rolls.roll_defaults(desk.session.repo, roll_id) and _modes(desk) == expected
    desk.undo_last_batch()
    assert _modes(desk) == expected


def test_undo_before_the_first_render_is_measured(desk):
    """The open photo has an edit, and the new Film Mode is not in it yet."""
    _open_roll(desk)
    _look_at(desk, 2)
    desk.undo_last_batch()
    assert _modes(desk) == [ProcessMode.C41] * 3
    assert desk.said[-1] == "Undid Film Mode: 3 frames"


def test_undo_counts_the_photos_that_keep_a_later_change(desk):
    _open_roll(desk)
    _read(desk)
    _look_at(desk, 0)
    config = desk.state.config
    desk.session.repo.save_file_settings("h2", with_process_mode(config, ProcessMode.BW), file_path="/r/h2.tif")
    desk.undo_last_batch()
    assert desk.said[-1] == "Undid Film Mode: 2 frames. Frames that keep a later change: 1"


def test_a_photo_turned_upright_later_stays_so_after_both_undos(desk):
    """The user's own change comes first, then the reading of another roll. Auto Orient answers after both."""
    _open_roll(desk)
    desk.state.selected_indices = [1, 2]
    config = desk.session.config_for_asset(desk.state.uploaded_files[2])
    desk.session.repo.save_file_settings("h3", replace(config, process=replace(config.process, luma_range_clip=0.7)), file_path="/r/h3.tif")
    desk.session.reset_roll_settings(scope="selection")
    own = desk.session.last_batch
    _open_another_roll(desk, "n1")
    _look_at(desk, 0)
    assert desk.session.last_batch.earlier is own and "h3" in own.frames
    desk.session.stand_upright("h3", 1)
    turned = desk.session.repo.load_file_settings("h3").geometry.rotation
    assert turned and own.frames["h3"].geometry.rotation == own.after["h3"].geometry.rotation == turned


def test_undo_takes_back_the_color_a_push_gave_a_photo_as_well(desk):
    """Leaving black and white writes Chroma to its edit, and the Film Mode reaches it through the roll."""
    repo, roll_id = desk.session.repo, _open_roll(desk)
    mono = with_process_mode(desk.state.config, ProcessMode.BW)
    mono = replace(mono, lab=replace(mono.lab, saturation=0.0))
    rolls.set_roll_defaults(repo, roll_id, process_mode=ProcessMode.BW)
    repo.save_file_settings("h3", mono, file_path="/r/h3.tif")
    desk.session.select_file(0)
    assert desk.state.config.process.process_mode == ProcessMode.BW
    desk.set_process_mode(ProcessMode.C41)
    desk.apply_roll_card("film")
    _look_at(desk, 2, sure=False)
    desk.session.select_file(0)
    pushed = repo.load_file_settings("h3")
    assert (pushed.process.process_mode, pushed.lab.saturation) == (ProcessMode.C41, LabConfig.saturation)
    desk.undo_last_batch()
    h3 = repo.load_file_settings("h3")
    assert (h3.process.process_mode, h3.lab.saturation) == (ProcessMode.BW, 0.0)


def test_a_photo_with_its_own_film_does_not_speak_for_its_roll(desk):
    repo, roll_id = desk.session.repo, _open_roll(desk)
    rolls.set_frame_override(repo, roll_id, "h2", "film", True)
    desk.state.config = with_process_mode(desk.state.config, ProcessMode.E6)
    _read(desk)
    assert _modes(desk) == [ProcessMode.C41, ProcessMode.E6, ProcessMode.C41]


@pytest.mark.parametrize("measure", [lambda desk: _measure(desk, -2.0), _find_the_crop])
def test_what_a_render_measured_carries_nothing(desk, measure):
    _look_at(desk, 2, sure=False)
    desk.state.config = with_process_mode(desk.state.config, ProcessMode.BW)
    stored = _stored(desk)
    measure(desk)
    now = _stored(desk)
    assert now[0]["h3"] != stored[0]["h3"] and now[1] == stored[1]


@pytest.mark.parametrize("pressed", [True, False])
def test_an_auto_crop_carries_when_pressed_and_not_when_looked_at(desk, pressed):
    """The press is an edit, and its render finds the crop. A photo that only opened with Auto Crop on has none."""
    session = desk.session
    slide = with_process_mode(desk.state.config, ProcessMode.E6)
    slide = replace(slide, geometry=replace(slide.geometry, crop_from_auto=True))
    if pressed:
        session.update_config(slide, persist=True)
    else:
        desk.state.config = slide
    before = session.repo.get_global_setting("sticky_config")
    rect, key = (0.1, 0.1, 0.9, 0.9), autocrop_detection_key(slide.geometry)
    desk._freeze_resolved_auto_crop({"autocrop_resolved": ArmedCrop(rect, key, None, False)})
    assert session.repo.load_file_settings("h2").geometry.crop_rect == rect
    after = session.repo.get_global_setting("sticky_config")
    assert after["crop_detect_key"] == key if pressed else after == before


@pytest.mark.parametrize("undone", ["before", "after", None])
@pytest.mark.parametrize("save", ["virtual", "folder"])
def test_photos_in_no_roll_keep_the_film_read_when_saved_as_a_roll(desk, tmp_path, save, undone):
    for f in desk.state.uploaded_files:
        f["path"] = str(tmp_path / f["name"])
        (tmp_path / f["name"]).touch()
    _read(desk)
    if undone == "before":
        desk.undo_last_batch()
    before = _modes(desk)
    roll_id = desk.create_roll_from_session("Mine") if save == "virtual" else desk.save_to_folder_roll()
    assert roll_id and desk.state.active_roll_id == roll_id and _modes(desk) == before
    if undone == "after":
        desk.undo_last_batch()
        before = _modes(desk)
    film = ProcessMode.C41 if undone else ProcessMode.E6
    assert before == [film, film, ProcessMode.C41], "the last one has its own saved settings"
    _look_at(desk, 0, ProcessMode.C41 if before[0] == ProcessMode.E6 else ProcessMode.E6)
    assert _modes(desk)[0] == before[0], "and it is not read again"


def test_photos_not_read_yet_are_read_after_they_are_saved_as_a_roll(desk):
    _read(desk, sure=False)
    desk.create_roll_from_session("Mine")
    _look_at(desk, 0)
    assert _modes(desk) == [ProcessMode.E6] * 3


def test_a_roll_saved_from_another_keeps_the_film_read(desk):
    repo = desk.session.repo
    _open_roll(desk)
    _read(desk, ProcessMode.C41)
    assert rolls.film_read(repo, desk.create_roll_from_session("Copy")) == ProcessMode.C41
    _pick_a_mode_by_hand(desk, None)
    assert rolls.film_read(repo, desk.create_roll_from_session("Copy 2")) == ""


def test_a_half_that_was_only_looked_at_is_not_noted_as_saved(desk):
    _open_roll(desk)
    _read(desk)
    with patch.object(desk, "_may_persist_measured_bounds", return_value=False), patch.object(desk.session, "follow_last_batch") as noted:
        _measure(desk, -2.0)
    assert not noted.called and desk.session.repo.load_file_settings("h2") is None


def test_a_reading_leaves_the_undo_of_the_change_before_it(desk):
    roll_id = _open_roll(desk)
    desk.set_roll_default("process", analysis_buffer=0.2)
    desk.apply_roll_card("process")
    assert rolls.roll_defaults(desk.session.repo, roll_id)["analysis_buffer"] == 0.2
    _open_another_roll(desk, "n1")
    _look_at(desk, 0)
    assert _modes(desk) == [ProcessMode.E6]

    desk.undo_last_batch()
    assert _modes(desk) == [ProcessMode.C41] and desk.can_undo_batch()
    desk.undo_last_batch()
    assert rolls.roll_defaults(desk.session.repo, roll_id).get("analysis_buffer") != 0.2 and not desk.can_undo_batch()


@pytest.mark.parametrize("in_roll", [True, False])
def test_a_merge_keeps_the_mode_of_its_photos(desk, in_roll):
    if in_roll:
        _open_roll(desk)
    desk.state.uploaded_files[0]["process_mode"] = ProcessMode.BW
    _read(desk)
    assert _modes(desk)[:2] == [ProcessMode.BW, ProcessMode.E6]
    assert desk.session.repo.load_file_settings("h1") is None


@pytest.mark.parametrize("in_roll", [True, False])
def test_a_merge_opened_first_sets_nothing(desk, in_roll):
    if in_roll:
        _open_roll(desk)
    desk.state.uploaded_files[1]["process_mode"] = ProcessMode.BW
    desk.session.select_file(1)
    _read(desk)
    assert _modes(desk) == [ProcessMode.C41, ProcessMode.BW, ProcessMode.C41] and desk.said == []
    _look_at(desk, 0)
    assert _modes(desk)[:2] == [ProcessMode.E6, ProcessMode.E6 if in_roll else ProcessMode.BW], "seen, it follows its roll"


def test_a_roll_photo_with_a_roll_edit_of_its_own_and_a_locked_film_keeps_it(desk):
    """Its hash carries the roll's id, and the lock is kept under the hash without it."""
    repo, roll_id = desk.session.repo, _open_roll(desk)
    rolls.set_frame_override(repo, roll_id, "h2", "film", True)
    own = rolls.roll_edit_hash("h2", roll_id)
    desk.state.uploaded_files[1]["hash"] = desk.state.current_file_hash = own
    _read(desk)
    assert _modes(desk) == [ProcessMode.C41] * 3
    assert rolls.frame_override_cards(repo, roll_id, "h2") == {"film"}


def test_undo_in_one_roll_leaves_a_photo_that_was_not_opened_in_it(desk):
    """h3 has an edit from another roll, which already holds what the push gives this one."""
    repo, roll_id = desk.session.repo, _open_roll(desk)
    rolls.set_roll_defaults(repo, roll_id, process_mode=ProcessMode.C41, positive_source=False)
    slide = with_scanner_positive_default(with_process_mode(desk.state.config, ProcessMode.E6), "/r/h3.tif")
    slide = replace(slide, process=replace(slide.process, local_floors=(-2.0,) * 3, local_ceils=(-0.1,) * 3))
    repo.save_file_settings("h3", slide, file_path="/r/h3.tif")
    desk.set_process_mode(ProcessMode.E6)
    desk.apply_roll_card("film")
    assert _modes(desk) == [ProcessMode.E6] * 3
    desk.undo_last_batch()
    assert repo.load_file_settings("h3") == slide and repo.get_max_history_index("h3") == 0
    assert _modes(desk)[2] == ProcessMode.C41


def test_undo_of_positive_drops_the_bounds_measured_without_it(desk):
    repo = desk.session.repo
    rolls.set_roll_defaults(repo, _open_roll(desk), process_mode=ProcessMode.E6, positive_source=True)
    _look_at(desk, 2, sure=False)
    _measure(desk, -1.2)
    _look_at(desk, 1, sure=False)
    desk.set_positive_source(False)
    desk.apply_roll_card("film")
    _look_at(desk, 2, sure=False)
    _measure(desk, -2.0)
    _look_at(desk, 1, sure=False)
    desk.undo_last_batch()
    process = repo.load_file_settings("h3").process
    assert process.positive_source and process.local_floors == (-1.2, -1.2, -1.2)


def test_other_settings_of_a_roll_do_not_stop_the_reading(desk):
    rolls.set_roll_defaults(desk.session.repo, _open_roll(desk), analysis_buffer=0.1)
    _read(desk)
    assert _modes(desk) == [ProcessMode.E6] * 3


def test_a_roll_remembers_that_its_film_was_read(desk):
    repo, roll_id = desk.session.repo, _open_roll(desk)
    other = rolls.create_virtual_roll(repo, "Other", ["/r/h1.tif"])
    _read(desk, ProcessMode.C41)
    assert rolls.film_read(repo, roll_id) == ProcessMode.C41 and rolls.film_read(repo, other) is None
    rolls.mark_film_read(repo, "gone")
    assert rolls.film_read(repo, "gone") is None and rolls.roll_for_id(repo, "gone") is None


def test_after_a_roll_of_slides_the_next_roll_of_negatives_is_set_too(desk):
    """An edit of a slide carries Slide to photos with no edit, which is how negatives come to open as slides."""
    _open_roll(desk)
    _read(desk)
    _edit_the_open_one(desk, None)
    _open_another_roll(desk, "n1", "n2")
    assert _modes(desk) == [ProcessMode.E6] * 2
    _look_at(desk, 0, ProcessMode.C41)
    assert _modes(desk) == [ProcessMode.C41] * 2


@pytest.mark.parametrize("in_roll", [True, False])
@pytest.mark.parametrize("carried", [ProcessMode.E6, ProcessMode.BW])
def test_color_brings_back_what_the_last_roll_turned_off(desk, in_roll, carried):
    session, state = desk.session, desk.state
    last = with_process_mode(state.config, carried)
    last = replace(last, lab=replace(last.lab, saturation=0.0)) if carried == ProcessMode.BW else last
    session.update_config(last, persist=True, record_history=False)
    if in_roll:
        session.repo.save_file_settings("h3", last, file_path="/r/h3.tif")
        _open_roll(desk)
    _read(desk, ProcessMode.C41)
    for f in state.uploaded_files if in_roll else state.uploaded_files[:2]:
        config = state.config if f["hash"] == "h2" else session.config_for_asset(f)
        color = config.exposure
        assert config.process.process_mode == ProcessMode.C41, f["name"]
        assert (color.auto_exposure, color.auto_normalize_contrast, color.cast_removal_strength) == (True, True, 0.5), f["name"]
        assert config.lab.saturation == LabConfig.saturation, f["name"]


@pytest.mark.parametrize("moved", [True, False])
def test_a_finished_picture_that_turns_positive_is_decoded_again(desk, moved):
    """It was decoded before its film was read, for the transfer."""
    loaded = []
    desk.load_file = lambda path, **_: loaded.append(path)
    desk._decoded_source_token = source_token(desk.state.config)
    desk.state.config = replace(desk.state.config, process=replace(desk.state.config.process, source_encoding=SourceEncoding.LINEAR))
    if not moved:
        desk._decoded_source_token = source_token(
            with_scanner_positive_default(with_process_mode(desk.state.config, ProcessMode.E6), "/r/h2.tif")
        )
    _read(desk)
    AppController.request_render(desk)
    assert loaded == (["/r/h2.tif"] if moved else [])


@pytest.mark.parametrize("in_roll", [True, False])
@pytest.mark.parametrize("undone_on", [0, 1])
def test_undo_reaches_the_photos_looked_at_since_the_change(desk, in_roll, undone_on):
    if in_roll:
        _open_roll(desk)
    else:
        desk.state.uploaded_files[2] = {"name": "h4.tif", "path": "/r/h4.tif", "hash": "h4"}  # h3 was opened before
    _read(desk)
    _look_at(desk, 2)
    _look_at(desk, 0)
    _look_at(desk, undone_on)
    assert _modes(desk) == [ProcessMode.E6] * 3

    said = []
    desk.status_message_requested.connect(lambda text, *_: said.append(text))
    desk.undo_last_batch()
    assert said and "later change" not in said[-1]
    for i in (0, 1, 2):
        _look_at(desk, i)
        assert desk.state.config.process.process_mode == ProcessMode.C41
    desk.state.uploaded_files.append({"name": "new.tif", "path": "/new/new.tif", "hash": "new"})
    assert _modes(desk)[3] == ProcessMode.C41, "the next new photo does not start as a slide"


@pytest.mark.parametrize("saved", [True, False], ids=["saved", "only shown, as for a half with no edit"])
def test_a_photo_measured_again_since_the_change_is_no_later_change(desk, saved):
    """The switch drops the measured bounds. The next render measures them again, and Undo brings the old ones back."""
    process = desk.state.config.process
    if saved:
        process = replace(process, local_floors=(-3.0, -3.0, -3.0), local_ceils=(-0.1, -0.1, -0.1))
        desk.session.update_config(replace(desk.state.config, process=process), persist=True, record_history=False)
    _read(desk)
    assert desk.state.config.process.local_floors == (0.0, 0.0, 0.0)
    desk._may_persist_measured_bounds = lambda: saved
    _measure(desk, -2.5)
    assert desk.state.config.process.local_floors == (-2.5, -2.5, -2.5)

    assert desk.session.undo_last_batch() == (1, 0)
    assert desk.state.config.process.local_floors == process.local_floors


@pytest.mark.parametrize("card", [False, True], ids=["the reading", "Apply to Roll"])
def test_a_photo_looked_at_as_a_slide_loses_the_slides_bounds_on_undo(desk, card):
    """A slide measures differently, and with its bounds the negative would print almost black."""
    _open_roll(desk)
    _look_at(desk, 2, sure=False)
    _measure(desk, -1.2)
    _look_at(desk, 1, sure=False)
    if card:
        desk.set_process_mode(ProcessMode.E6)
        desk.apply_roll_card("film")
    else:
        _read(desk)
    for i in (0, 2):
        _look_at(desk, i)
        _measure(desk, -2.0)
    _look_at(desk, 1)

    desk.undo_last_batch()
    seen, unseen = (desk.session.config_for_asset(desk.state.uploaded_files[i]).process for i in (2, 0))
    assert (seen.process_mode, seen.local_floors) == (ProcessMode.C41, (-1.2, -1.2, -1.2))
    if not card:  # there the photo before the push was a slide already, by hand
        assert (unseen.process_mode, unseen.local_floors) == (ProcessMode.C41, (0.0, 0.0, 0.0))


def test_undo_from_another_roll_takes_everything_back(desk):
    """The photos of the changed roll are not loaded then, and the open one is not part of the change."""
    repo, state = desk.session.repo, desk.state
    _open_roll(desk)
    start = state.config
    _read(desk)
    _look_at(desk, 0)
    _measure(desk, -2.0)

    state.uploaded_files = [{"name": "x.tif", "path": "/x/x.tif", "hash": "x"}]
    state.active_roll_id = rolls.create_virtual_roll(repo, "Other", ["/x/x.tif"])
    repo.save_file_settings("x", start, file_path="/x/x.tif")
    desk.session.asset_model.refresh()
    state.selected_file_idx, state.current_file_hash, state.current_file_path, state.config = 0, "x", "/x/x.tif", start

    desk.undo_last_batch()
    for file_hash in ("h1", "h2"):
        assert repo.load_file_settings(file_hash).process.process_mode == ProcessMode.C41
        assert repo.path_for_file_hash(file_hash) == f"/r/{file_hash}.tif"


@pytest.mark.parametrize("cropped_since", [False, True])
def test_undo_gives_a_lock_the_bounds_it_held(desk, cropped_since):
    """Use Own Measurement after the reset clears them, which is no later change to the lock."""
    repo, session = desk.session.repo, desk.session
    _open_roll(desk)
    locked = replace(desk.state.config.process, lock_bounds=True, local_floors=(-1.8, -1.8, -1.8), local_ceils=(-0.2, -0.2, -0.2))
    repo.save_file_settings("h3", replace(desk.state.config, process=locked), file_path="/r/h3.tif")
    _look_at(desk, 2)
    desk.state.selected_indices = [1, 2]
    session.reset_roll_settings(scope="selection")
    _measure(desk, -2.0)
    _look_at(desk, 1)
    desk.state.selected_indices = [0, 2]
    desk.set_selection_average(False)
    reset = repo.load_file_settings("h3")
    assert not reset.process.lock_bounds and reset.process.local_floors == (0.0, 0.0, 0.0)
    if cropped_since:
        cropped = replace(reset, geometry=replace(reset.geometry, crop_rect=(0.1, 0.1, 0.9, 0.9)))
        session.push_external_history("h3", reset, cropped)
        repo.save_file_settings("h3", cropped, file_path="/r/h3.tif")

    desk.undo_last_batch()
    process = repo.load_file_settings("h3").process
    assert (process.lock_bounds, process.local_floors, process.local_ceils) == (True, locked.local_floors, locked.local_ceils)


def test_undo_measures_a_photo_again_whose_metering_changed_since(desk):
    """Neither the slide's bounds nor those from before the change fit it any more."""
    repo = desk.session.repo
    _open_roll(desk)
    _look_at(desk, 2, sure=False)
    _measure(desk, -1.2)
    _look_at(desk, 1, sure=False)
    _read(desk)
    _look_at(desk, 2)
    _measure(desk, -2.0)
    _look_at(desk, 1)
    slide = repo.load_file_settings("h3")
    clipped = replace(slide, process=replace(slide.process, luma_range_clip=0.7))
    desk.session.push_external_history("h3", slide, clipped)
    repo.save_file_settings("h3", clipped, file_path="/r/h3.tif")

    desk.undo_last_batch()
    process = repo.load_file_settings("h3").process
    assert (process.process_mode, process.luma_range_clip, process.local_floors) == (ProcessMode.C41, 0.7, (0.0, 0.0, 0.0))


def test_a_search_result_or_a_single_file_waits_until_its_roll_is_open(desk):
    """The roll may have edited frames that are not loaded."""
    slides = rolls.create_virtual_roll(desk.session.repo, "Slides", ["/r/h1.tif", "/r/h2.tif"])
    _read(desk)
    assert _modes(desk) == [ProcessMode.C41] * 3 and desk.said == []
    desk.state.active_roll_id = slides
    _read(desk)
    assert _modes(desk) == [ProcessMode.E6] * 3


def test_a_loose_photo_leaves_the_photos_of_rolls_alone(desk):
    rolls.create_virtual_roll(desk.session.repo, "Negatives", ["/r/h3.tif"])
    _read(desk)
    assert _modes(desk) == [ProcessMode.E6, ProcessMode.E6, ProcessMode.C41]


@pytest.mark.parametrize("in_roll", [True, False])
@pytest.mark.parametrize("automatic", [True, False])
def test_the_other_thumbnails_are_drawn_again_whatever_the_preference_says(desk, in_roll, automatic):
    if in_roll:
        _open_roll(desk)
    desk.state.auto_thumbnail_refresh = automatic
    others = ["h1", "h3"] if in_roll else ["h1"]

    desk._thumbnail_render_announced = True
    _read(desk)
    assert desk.redrawn == [(others, automatic)]
    assert not desk._thumbnail_render_announced, "or it would take the place of what the line says, and of Undo"

    desk.redrawn.clear()
    desk.state.stale_thumbnails.clear()
    desk.undo_last_batch()
    assert desk.redrawn == [(others, automatic)]


def test_an_ordinary_apply_still_leaves_the_thumbnails_to_the_preference(desk):
    _open_roll(desk)
    desk.set_process_mode(ProcessMode.E6)
    desk.apply_roll_card("film")
    desk.undo_last_batch()
    assert desk.redrawn == []
    assert asset_thumbnail_key(desk.state.uploaded_files[0]) in desk.state.stale_thumbnails


def test_a_frame_with_its_own_film_mode_in_the_roll_keeps_it(desk):
    roll_id, repo = _open_roll(desk), desk.session.repo
    own = desk.state.config
    own = replace(own, process=replace(own.process, process_mode=ProcessMode.BW))
    repo.save_file_settings("h3", own, file_path="/r/h3.tif")
    rolls.set_frame_override(repo, roll_id, "h3", "film", True)

    _read(desk)
    assert _modes(desk) == [ProcessMode.E6, ProcessMode.E6, ProcessMode.BW]
