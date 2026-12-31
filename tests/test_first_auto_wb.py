"""ML AWB on photos: once on each new one, on a whole roll, on a selection and on the open frame."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PyQt6.QtWidgets import QDialog

from negpy.desktop import controller as controller_module
from negpy.desktop.controller import AppController
from negpy.desktop.headless import render_config
from negpy.desktop.launch import parse_launch_args
from negpy.desktop.session import DesktopSessionManager
from negpy.desktop.view import main_window
from negpy.desktop.view.main_window import MainWindow
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.assets import rolls, white_model
from negpy.services.rendering.preview_manager import PreviewManager

CONTRAST = (0.9, 1.1)
LIBRARY = [((-1.9, -2.0, -2.1), (-1.0, -1.0, -1.0))] * 20
BOUNDS = {"local_floors": (-2.0, -2.0, -2.0), "local_ceils": (-1.0, -1.0, -1.0)}


@pytest.fixture
def model(monkeypatch):
    """Whether the model is on disk; a test may set ``here`` to False."""
    state = SimpleNamespace(here=True)
    monkeypatch.setattr(controller_module, "white_model_ready", lambda: state.here)
    return state


@pytest.fixture
def app(qapp, tmp_path, model, monkeypatch):
    """A controller over a real session and database, whose library knows the film's contrast."""
    monkeypatch.setattr(controller_module.APP_CONFIG, "cache_dir", str(tmp_path / "cache"))
    monkeypatch.setattr(controller_module.APP_CONFIG, "user_icc_dir", str(tmp_path / "icc"))
    local_model = white_model.WhiteModel()
    monkeypatch.setattr(white_model, "_MODEL", local_model)
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    repo.measured_color_bounds = lambda: LIBRARY
    session = DesktopSessionManager(repo)
    with (
        patch("negpy.desktop.controller.RenderWorker", return_value=MagicMock()),
        patch("negpy.desktop.controller.PreviewManager", return_value=MagicMock(spec=PreviewManager)),
    ):
        controller = AppController(session)
    controller._background_baseline_timer.stop()
    controller.request_render = MagicMock()
    controller.first_orient_requested.disconnect()
    yield controller
    if local_model._idle is not None:
        local_model._idle.cancel()
    controller._background_baseline_timer.stop()
    for thread in {t for t in vars(controller).values() if hasattr(t, "quit") and hasattr(t, "isRunning")}:
        if thread.isRunning():
            thread.quit()
            thread.wait()


def _load(app, *names: str) -> list[dict]:
    """The photos arrive in the Film Strip, as after Add Files or opening a roll."""
    app.session.add_files([], validated_info=[{"name": f"{n}.tif", "path": f"/r/{n}.tif", "hash": f"h{n}"} for n in names])
    app.white_balance_new_frames()
    return app.session.state.uploaded_files


def _save(app, asset: dict, **process) -> None:
    config = app.session.config_for_asset(asset)
    app.session.repo.save_file_settings(asset["hash"], replace(config, process=replace(config.process, **process)), file_path=asset["path"])


def _process(app, asset: dict):
    return app._config_for_batch_asset(asset).process


def _tint(app, asset: dict) -> tuple:
    e = app._config_for_batch_asset(asset).exposure
    return e.wb_cyan, e.wb_magenta, e.wb_yellow


def _colored(config, **process):
    """*config* with Temperature and Density moved by hand."""
    exposure = replace(config.exposure, wb_cyan=0.1, wb_magenta=0.2, wb_yellow=-0.3, density=1.4)
    return replace(config, exposure=exposure, process=replace(config.process, **process))


def _on(app) -> list[str]:
    return [f["hash"] for f in app.state.uploaded_files if _process(app, f).auto_wb]


def test_the_preference_is_off_until_the_user_turns_it_on(app) -> None:
    _load(app, "a", "b")
    assert not app.state.auto_wb_new and _on(app) == []


def test_a_new_photo_gets_it_once_and_that_is_no_edit(app) -> None:
    app.session.set_auto_wb_new(True)
    files = _load(app, "a", "b")

    assert _on(app) == ["ha", "hb"]
    assert _process(app, files[0]).auto_wb_contrast == pytest.approx(CONTRAST)
    assert app.session.repo.saved_hashes(["ha", "hb"]) == set()
    assert app.session.last_batch is None and not app.state.is_dirty


def test_a_photo_the_user_turned_it_off_on_stays_off(app) -> None:
    app.session.set_auto_wb_new(True)
    files = _load(app, "a", "b")
    app.session.select_file(0)
    app.set_auto_wb(False)
    app.session.select_file(1)

    app.white_balance_new_frames()  # the roll loads again

    assert _on(app) == ["hb"]
    assert not _process(app, files[0]).auto_wb


def test_an_edited_photo_is_not_new(app) -> None:
    _load(app, "a", "b")
    _save(app, app.state.uploaded_files[0], analysis_buffer=0.2)

    app.session.set_auto_wb_new(True)

    assert _on(app) == ["hb"]


def test_it_stays_on_photos_that_had_it_after_the_preference_goes_off(app) -> None:
    app.session.set_auto_wb_new(True)
    _load(app, "a")
    app.session.set_auto_wb_new(False)
    _load(app, "b")

    assert _on(app) == ["ha"]
    assert DesktopSessionManager(app.session.repo).state.auto_wb_new is False


def test_a_photo_still_loading_is_measured_with_it(app) -> None:
    _load(app, "a")
    app.session.select_file(0)

    app.session.set_auto_wb_new(True)

    assert app.state.config.process.auto_wb and app.state.config.process.auto_wb_contrast == pytest.approx(CONTRAST)
    app.request_render.assert_called_once()


def test_the_film_check_can_still_change_a_new_photos_film_mode(app) -> None:
    """The first load finds out what film it is, so the mark waits under any Film Mode."""
    app.session.set_auto_wb_new(True)
    files = _load(app, "a")
    files[0]["process_mode"] = ProcessMode.BW
    assert _process(app, files[0]).auto_wb
    assert _process(app, files[0]).process_mode == ProcessMode.BW


def test_new_photos_wait_for_the_model(app, model) -> None:
    model.here = False
    asked = []
    app.white_model_needed.connect(asked.append)
    app.session.set_auto_wb_new(True)
    _load(app, "a")
    assert asked == [None] and _on(app) == []

    model.here = True
    app.white_balance_new_frames()
    assert _on(app) == ["ha"]


def test_the_roll_button_turns_it_on_for_every_color_negative_that_measures_its_own_white(app) -> None:
    files = _load(app, "new", "edited", "slide", "locked", "picked", "averaged")
    _save(app, files[1], **BOUNDS)
    _save(app, files[2], process_mode=ProcessMode.E6)
    _save(app, files[3], lock_bounds=True, **BOUNDS)
    _save(app, files[4], manual_dmax=(-2.0, -2.0, -2.0))
    _save(app, files[5], use_color_average=True, locked_floors=(-2.0,) * 3, locked_ceils=(-1.0,) * 3)
    edited_offscreen, texts = [], []
    app.session.frames_edited_offscreen.connect(edited_offscreen.append)
    app.set_status = lambda text, *_a, **_k: texts.append(text)

    assert app.request_batch_auto_wb()

    assert _on(app) == ["hnew", "hedited"]
    assert not _process(app, files[1]).is_local_initialized, "it measures again, with the model"
    assert _process(app, files[3]).is_local_initialized
    assert app.session.repo.saved_hashes(["hnew"]) == set(), "a photo nobody opened keeps following the defaults"
    assert edited_offscreen == [["hnew", "hedited"]]
    assert "2 frames" in texts[-1] and "4 stay" in texts[-1]


def test_the_roll_button_runs_again_on_photos_that_have_it_on(app) -> None:
    files = _load(app, "open", "warmed", "untouched", "new")
    app.session.select_file(0)
    app.state.config = _colored(app.state.config, auto_wb=True, auto_wb_contrast=CONTRAST, **BOUNDS)
    warmed = _colored(app.session.config_for_asset(files[1]), auto_wb=True, auto_wb_contrast=CONTRAST, **BOUNDS)
    app.session.repo.save_file_settings("hwarmed", warmed, file_path=files[1]["path"])
    _save(app, files[2], auto_wb=True, auto_wb_contrast=CONTRAST)
    app.session.store_auto_wb({"hnew": (True, CONTRAST)})
    redrawn, runs = [], white_model.white_model_runs()
    app.session.frames_edited_offscreen.connect(redrawn.append)
    app.request_render.reset_mock()

    assert app.request_batch_auto_wb()

    assert _on(app) == ["hopen", "hwarmed", "huntouched", "hnew"]
    assert [_tint(app, f) for f in files] == [(0.0, 0.0, 0.0)] * 4
    assert not any(_process(app, f).is_local_initialized for f in files), "every photo measures again"
    assert app._config_for_batch_asset(files[1]).exposure.density == 1.4, "only the color goes back"
    assert redrawn == [["hwarmed", "huntouched", "hnew"]] and app.request_render.called
    assert white_model.white_model_runs() > runs, "no earlier reading answers"
    assert app.session.repo.saved_hashes(["hnew"]) == set()

    app.session.undo_last_batch()
    assert [_tint(app, f) for f in files[:2]] == [(0.1, 0.2, -0.3)] * 2


def test_the_roll_button_takes_off_a_color_that_a_new_photo_was_given(app) -> None:
    """Carried settings can give a photo nobody opened a Temperature, and only an edit of its own changes that."""
    files = _load(app, "carried")
    plain = app.session.config_for_asset
    app.session.config_for_asset = lambda a: plain(a) if app.session.repo.saved_hashes([a["hash"]]) else _colored(plain(a))
    assert _tint(app, files[0]) != (0.0, 0.0, 0.0)

    app.request_batch_auto_wb()

    assert _on(app) == ["hcarried"] and _tint(app, files[0]) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("by", ["command", "menu", "switch"])
def test_the_frame_command_runs_every_time(app, on: bool, by: str) -> None:
    _load(app, "a", "b")
    app.session.select_file(0)
    app.state.config = _colored(app.state.config, auto_wb=on, **BOUNDS)
    run = {"command": app.run_auto_wb, "menu": lambda: app.set_selection_auto_wb(True), "switch": lambda: app.set_auto_wb(True)}[by]

    for _ in range(2):
        app.request_render.reset_mock()
        runs = white_model.white_model_runs()
        run()
        assert _on(app) == ["ha"] and _tint(app, app.state.uploaded_files[0]) == (0.0, 0.0, 0.0)
        assert not app.state.config.process.is_local_initialized and app.state.config.exposure.density == 1.4
        assert white_model.white_model_runs() > runs and app.request_render.called


def test_the_frame_command_leaves_other_film_alone(app) -> None:
    texts = []
    app.set_status = lambda text, *_a, **_k: texts.append(text)
    app.run_auto_wb()  # nothing is open
    _load(app, "a")
    app.session.select_file(0)
    app.state.config = replace(app.state.config, process=replace(app.state.config.process, process_mode=ProcessMode.BW))
    before = app.state.config

    app.run_auto_wb()

    assert app.state.config == before and texts == []


def test_turning_the_photo_switch_off_keeps_the_temperature(app) -> None:
    _load(app, "a")
    app.session.select_file(0)
    app.state.config = _colored(app.state.config, auto_wb=True, auto_wb_strength=0.6)

    app.set_auto_wb(False)
    assert _on(app) == [] and _tint(app, app.state.uploaded_files[0]) == (0.1, 0.2, -0.3)

    app.set_auto_wb(True)
    assert _on(app) == ["ha"] and _tint(app, app.state.uploaded_files[0]) == (0.0, 0.0, 0.0)
    assert app.state.config.process.auto_wb_strength == 0.6

    app.session.undo()
    assert _on(app) == [] and _tint(app, app.state.uploaded_files[0]) == (0.1, 0.2, -0.3), "one Undo for both"


def test_the_photo_switch_shows_off_again_when_nothing_ran(app, model) -> None:
    synced = []
    app.config_updated.connect(lambda: synced.append(app.state.config.process.auto_wb))
    app.set_auto_wb(True)  # nothing is open
    assert synced == [False]

    _load(app, "a")
    app.session.select_file(0)
    synced.clear()
    model.here = False
    app.set_auto_wb(True)
    assert synced == [False]


def test_undo_takes_the_roll_button_back(app) -> None:
    app.session.set_auto_wb_new(True)
    _load(app, "marked")
    app.session.set_auto_wb_new(False)
    files = _load(app, "new", "opened", "edited")
    _save(app, files[3], **BOUNDS)
    app.request_batch_auto_wb()
    assert _on(app) == ["hmarked", "hnew", "hopened", "hedited"]
    _save(app, files[2])  # its first render saves the photo
    _save(app, files[3], auto_wb=True, auto_wb_contrast=CONTRAST, local_floors=(0.2, 0.2, 0.2), local_ceils=(0.9, 0.9, 0.9))

    moved, kept = app.session.undo_last_batch()

    assert _on(app) == ["hmarked"] and (moved, kept) == (4, 0)
    assert _process(app, files[3]).local_floors == BOUNDS["local_floors"]
    assert app.session.last_batch is None
    assert app.session.repo.load_auto_wb_marks(["hnew", "hopened"]) == {}


def test_the_photo_switch_acts_on_the_open_frame_alone(app) -> None:
    files = _load(app, "a", "b")
    app.session.select_file(0)
    app.state.config = replace(app.state.config, process=replace(app.state.config.process, **BOUNDS))
    app.state.selected_indices = [0, 1]

    app.set_auto_wb(True)
    process = app.state.config.process
    assert process.auto_wb and process.auto_wb_contrast == pytest.approx(CONTRAST) and not process.is_local_initialized
    assert _on(app) == ["ha"]
    assert app.session.repo.load_file_settings("ha").process.auto_wb

    app.set_auto_wb(False)
    assert _on(app) == [] and files[1]["hash"] == "hb"


def test_it_does_not_reach_the_next_photo(app) -> None:
    """Neither as a setting a new photo inherits, nor as the open photo's settings in an export."""
    files = _load(app, "a", "b", "c")
    app.session.select_file(0)
    app.set_auto_wb(True)
    app.session.store_auto_wb({"hc": (True, CONTRAST)})

    assert _on(app) == ["ha", "hc"]
    assert [app._batch_params_for(f).process.auto_wb for f in files] == [True, False, True]


def test_an_export_of_unopened_photos_without_it_keeps_the_open_ones_bounds(app) -> None:
    files = _load(app, "a", "b")
    app.session.select_file(0)
    app.state.config = replace(app.state.config, process=replace(app.state.config.process, **BOUNDS))
    assert app._batch_params_for(files[1]).process.local_floors == BOUNDS["local_floors"]
    app.state.config = replace(app.state.config, process=replace(app.state.config.process, auto_wb=True))
    assert not app._batch_params_for(files[1]).process.is_local_initialized


def test_the_menu_item_shows_and_sets_the_selection(app) -> None:
    files = _load(app, "a", "b", "c")
    app.session.select_file(2)
    _save(app, files[0], auto_wb=True)
    app.state.selected_indices = [0, 1]
    assert not app.selection_auto_wb()

    app.set_selection_auto_wb(True)
    assert app.selection_auto_wb() and _on(app) == ["ha", "hb"]

    app.set_selection_auto_wb(False)
    assert not app.selection_auto_wb() and _on(app) == []
    assert files[1]["auto_wb"] == (False, None), "off by hand, so it is not new any more"

    app.session.set_auto_wb_new(True)
    assert _on(app) == ["hc"]


def test_only_a_color_negative_offers_it(app) -> None:
    files = _load(app, "a", "b", "c")
    app.session.select_file(0)
    _save(app, files[1], process_mode=ProcessMode.BW)
    app.state.config = replace(app.state.config, process=replace(app.state.config.process, process_mode=ProcessMode.BW))
    for selected, offered in (([0], False), ([1], False), ([0, 1], False), ([1, 2], True)):
        app.state.selected_indices = selected
        assert app.selection_has_color_negative() is offered, selected


def test_the_buttons_ask_for_a_missing_model_and_run_after_it(app, model) -> None:
    model.here = False
    asked = []
    app.white_model_needed.connect(asked.append)
    _load(app, "a", "b")
    app.session.select_file(0)

    app.set_auto_wb(True)
    app.request_batch_auto_wb(assets=[app.state.uploaded_files[1]])
    app.run_auto_wb()
    assert len(asked) == 3 and _on(app) == []

    model.here = True
    asked[0]()
    assert _on(app) == ["ha"]
    app.set_auto_wb(False)
    asked[2]()
    assert _on(app) == ["ha"]
    asked[1]()
    assert _on(app) == ["ha", "hb"]


@pytest.mark.parametrize("setting", [{"lock_bounds": True}, {"process_mode": ProcessMode.E6}, {"manual_dmax": (-2.0, -2.0, -2.0)}])
def test_a_frame_it_cannot_change_says_why_and_asks_for_no_download(app, model, setting) -> None:
    model.here = False
    asked, texts = [], []
    app.white_model_needed.connect(asked.append)
    app.set_status = lambda text, *_a, **_k: texts.append(text)
    _load(app, "a")
    app.session.select_file(0)
    app.state.config = replace(app.state.config, process=replace(app.state.config.process, **setting))

    app.set_auto_wb(True)
    app.request_batch_auto_wb()

    assert asked == [] and _on(app) == [] and len(texts) == 2 and all("can't change this" in t for t in texts)


def test_a_rolls_own_edit_shares_the_mark(app) -> None:
    app.session.store_auto_wb({"ha#roll:7": (True, CONTRAST)})
    assert app.session.repo.load_auto_wb_marks(["ha"]) == {"ha": (True, CONTRAST)}


def test_clear_saved_edits_and_a_moved_edit_take_the_mark_along(app) -> None:
    repo = app.session.repo
    repo.save_auto_wb_marks({"ha": (True, CONTRAST), "hb": (False, None)})
    repo.save_file_settings("ha", app.state.config, file_path="/r/a.tif")

    assert repo.copy_file_edits("ha", "hc", "/r/c.tif", lambda config: config)
    repo.rehome_file_settings("ha", "hd", "/r/d.tif")
    assert repo.load_auto_wb_marks(["ha", "hb", "hc", "hd"]) == {"hb": (False, None), "hc": (True, CONTRAST), "hd": (True, CONTRAST)}

    repo.clear_saved_edits()
    assert repo.load_auto_wb_marks(["hb", "hc", "hd"]) == {}


def test_a_render_without_a_window_follows_the_mark() -> None:
    recipe = parse_launch_args(["--render", "/r/a.tif"]).recipe
    marked = render_config(None, recipe, lambda: None, auto_wb=(True, CONTRAST))
    assert marked.process.auto_wb and marked.process.auto_wb_contrast == CONTRAST
    assert not render_config(None, recipe, lambda: None).process.auto_wb
    assert not render_config(
        replace(marked, process=replace(marked.process, auto_wb=False)), recipe, lambda: None, auto_wb=(True, None)
    ).process.auto_wb


def test_it_belongs_to_the_photo_and_not_to_the_roll() -> None:
    assert not [name for card in rolls.ROLL_DEFAULT_FIELDS for name in rolls.card_fields(card) if name.startswith("auto_wb")]


def test_a_thumbnail_drawn_without_the_model_becomes_stale_once_it_downloads(app, model) -> None:
    from PIL import Image
    from negpy.services.assets.thumbnails import asset_thumbnail_key

    files = _load(app, "unmeasured", "measured")
    _save(app, files[0], auto_wb=True, auto_wb_contrast=CONTRAST)
    _save(app, files[1], auto_wb=True, auto_wb_contrast=CONTRAST, **BOUNDS)
    plain = app.thumbnail_fingerprint_for(app.session.config_for_asset(files[0]))
    plain_off = app.thumbnail_fingerprint_for(
        replace(app.session.config_for_asset(files[0]), process=replace(_process(app, files[0]), auto_wb=False, auto_wb_contrast=None))
    )
    assert plain != plain_off

    model.here = False
    img = Image.new("RGB", (app.asset_store.thumb_size if hasattr(app.asset_store, "thumb_size") else 256, 256))
    for f in files:
        fp = app.thumbnail_fingerprint_for(app._config_for_batch_asset(f))
        app.asset_store.save_thumbnail(asset_thumbnail_key(f), img, fingerprint=fp)
    assert app.thumbnail_fingerprint_for(app._config_for_batch_asset(files[0])) == plain_off
    assert not app.thumbnail_is_stale(files[0]) and not app.thumbnail_is_stale(files[1])

    model.here = True
    assert app.thumbnail_is_stale(files[0]), "drawn on metered white before the model arrived"
    assert not app.thumbnail_is_stale(files[1]), "saved bounds already hold the model's white"


def test_opening_an_auto_wb_photo_without_the_model_does_not_bake_metered_bounds(app, model) -> None:
    from negpy.features.exposure.normalization import LogNegativeBounds

    model.here = False
    files = _load(app, "open_frame", "offscreen")
    _save(app, files[0], auto_wb=True, auto_wb_contrast=CONTRAST)
    _save(app, files[1], auto_wb=True, auto_wb_contrast=CONTRAST)
    app.session.select_file(0)
    memo_before = app._render_memo_key()

    app._on_metrics_updated(
        {
            "source_hash": files[0]["hash"],
            "log_bounds_base": LogNegativeBounds((-1.8, -1.9, -2.0), (-0.8, -0.9, -1.0)),
        }
    )
    assert not app.state.config.process.is_local_initialized, "metered fallback must not save as ML AWB bounds"

    app.request_render.reset_mock()
    synced = []
    app.config_updated.connect(lambda: synced.append(True))
    model.here = True
    app.white_model_arrived()

    assert memo_before != app._render_memo_key()
    assert synced and app.request_render.called


def test_turning_on_ml_awb_new_photos_flags_rendered_offscreen_thumbnails_stale(qapp, app) -> None:
    from PIL import Image
    from negpy.services.assets.thumbnails import asset_thumbnail_key

    files = _load(app, "open_frame", "offscreen")
    app.session.select_file(0)
    img = Image.new("RGB", (256, 256))
    key = asset_thumbnail_key(files[1])
    app.asset_store.save_thumbnail(key, img, fingerprint=app.thumbnail_fingerprint_for(app._config_for_batch_asset(files[1])))
    assert not app.thumbnail_is_stale(files[1])

    app.session.set_auto_wb_new(True)
    qapp.processEvents()

    assert key in app.state.stale_thumbnails and app.thumbnail_is_stale(files[1])


def _window(tour: bool = False, orient_open: bool = False) -> SimpleNamespace:
    """What MainWindow._offer_white_model reads."""
    window = SimpleNamespace(
        controller=MagicMock(),
        _offering_orient_model=orient_open,
        _orient_offer_waits=False,
        _offering_white_model=False,
        _white_offer_waits=False,
        tutorial_overlay=SimpleNamespace(isVisible=lambda: tour),
    )
    window._offer_white_model = lambda then: MainWindow._offer_white_model(window, then)
    window._offer_orient_model = lambda then: MainWindow._offer_orient_model(window, then)
    window._resume_white_offer = lambda: MainWindow._resume_white_offer(window)
    return window


@pytest.mark.parametrize("accepted", [True, False])
@pytest.mark.parametrize("by_button", [True, False])
def test_the_download_prompt_goes_on_or_turns_the_preference_off(monkeypatch, accepted: bool, by_button: bool) -> None:
    code = QDialog.DialogCode.Accepted if accepted else QDialog.DialogCode.Rejected
    monkeypatch.setattr(main_window, "WhiteDownloadDialog", lambda *_a, **_k: SimpleNamespace(exec=lambda: code))
    window = _window()
    then = MagicMock() if by_button else None

    window._offer_white_model(then)

    assert window.controller.white_balance_new_frames.called is accepted
    assert window.controller.session.set_auto_wb_new.called is (not accepted and not by_button)
    if then is not None:
        assert then.called is accepted


def test_the_download_prompt_waits_for_the_tour_and_for_auto_orients(monkeypatch) -> None:
    order = []
    monkeypatch.setattr(main_window.QTimer, "singleShot", lambda _ms, run: run())
    monkeypatch.setattr(main_window, "WhiteDownloadDialog", lambda *_a, **_k: SimpleNamespace(exec=lambda: order.append("white")))

    window = _window(tour=True)
    window._offer_white_model(None)
    assert order == []
    window.tutorial_overlay.isVisible = lambda: False
    MainWindow._on_tutorial_finished(window, True)
    MainWindow._on_tutorial_finished(window, True)
    assert order == ["white"]

    def orient(*_a, **_k):
        def run():
            window._offer_white_model(None)  # the same roll needs both models
            order.append("orient")

        return SimpleNamespace(exec=run)

    monkeypatch.setattr(main_window, "OrientDownloadDialog", orient)
    order.clear()
    window._offer_orient_model(None)
    assert order == ["orient", "white"]
