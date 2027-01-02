"""Auto Orient's first look at a new photo: it runs once, is no edit, and asks for its model when that is missing."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
from photo_upright import OrientPrediction
import pytest
import tifffile
from PIL import Image
from PyQt6.QtGui import QIcon, QPixmap
from PyQt6.QtWidgets import QApplication, QDialog

from negpy.desktop import controller as controller_module
from negpy.desktop.controller import AppController, _autocrop_fingerprint, history_step_label
from negpy.desktop.headless import render_config
from negpy.desktop.launch import parse_launch_args
from negpy.desktop.session import (
    DesktopSessionManager,
    flipped_config,
    hand_rotated_config,
    resolve_asset_upright,
    rotated_config,
    turned_by_hand,
)
from negpy.desktop.settings_catalog import all_rows, apply_selected_fields
from negpy.desktop.sticky import STICKY_CONFIG_KEY, save_sticky_rows
from negpy.desktop.proof_session import ProofSession
from negpy.desktop.view.canvas.toolbar import ActionToolbar
from negpy.desktop.view.main_window import MainWindow
from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
from negpy.desktop.view.widgets.granular_settings_dialog import GranularSettingsDialog, open_apply_dialog, open_paste_dialog
from negpy.desktop.workers import render as render_module
from negpy.desktop.workers.export import ContactSheetJob, ExportWorker
from negpy.desktop.workers.render import (
    BatchAutoCropResult,
    BatchOrientInput,
    BatchOrientResult,
    BatchOrientTask,
    BatchOrientWorker,
    PreviewLoadTask,
    PreviewLoadWorker,
    ThumbnailWorker,
)
from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.logic import autocrop_detection_key, meter_detection_key, rotate_normalized_rect
from negpy.features.geometry.models import GeometryConfig, orients_on_arm, with_auto_crop
from negpy.features.geometry.orient import rotation_from_upright, upright_rotation
from negpy.features.process.models import ProcessMode
from negpy.features.proof.logic import ProofKind
from negpy.kernel.image.logic import apply_geometry_orientation
from negpy.infrastructure.storage.local_asset_store import LocalAssetStore
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.system.config import APP_CONFIG
from negpy.services.assets import rolls, thumbnail_fingerprint as thumbnail_fingerprint_module, thumbnails
from negpy.services.assets.half_frame import half_hash, remember_split_scans
from negpy.services.assets.thumbnail_fingerprint import OUT_OF_DATE, QUICK, placed, stands_as, write_mark
from negpy.services.assets.thumbnails import asset_thumbnail_key
from negpy.services.export.contact_sheet import ContactSheetService
from negpy.services.export.contact_sheet_layout import ContactSheetSettings
from negpy.services.export.contact_sheet_roll import FrameFacts, SheetFrame, SheetLook
from negpy.services.film_edge.geometry import SheetFormat
from negpy.services.rendering import image_processor
from negpy.services.rendering.preview_manager import PreviewManager

AS_SCANNED = (0, False, False)


@pytest.fixture
def model(monkeypatch):
    """Whether the model is on disk; a test may set ``here`` to False."""
    state = SimpleNamespace(here=True)
    for module in (controller_module, render_module):
        monkeypatch.setattr(module, "orient_model_available", lambda: state.here)
    return state


@pytest.fixture
def app(qapp, tmp_path, model):
    """A controller over a real session and database, with three new photos in the folder."""
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    session = DesktopSessionManager(repo)
    with (
        patch("negpy.desktop.controller.RenderWorker", return_value=MagicMock()),
        patch("negpy.desktop.controller.PreviewManager", return_value=MagicMock(spec=PreviewManager)),
    ):
        controller = AppController(session)
    controller._background_baseline_timer.stop()
    controller.rerender_active_view = MagicMock()
    controller.first_orient_requested.disconnect()
    yield controller
    controller._background_baseline_timer.stop()
    for thread in {t for t in vars(controller).values() if hasattr(t, "quit") and hasattr(t, "isRunning")}:
        if thread.isRunning():
            thread.quit()
            thread.wait()


def _add(controller, *names: str) -> list[dict]:
    session = controller.session
    session.add_files([], validated_info=[{"name": f"{n}.tif", "path": f"/r/{n}.tif", "hash": f"h{n}"} for n in names])
    controller._note_unseen_frames()
    return session.state.uploaded_files


def _rotation(controller, asset: dict) -> int:
    return controller.session.config_for_asset(asset).geometry.rotation


@pytest.mark.parametrize("flip_h", [False, True])
@pytest.mark.parametrize("flip_v", [False, True])
@pytest.mark.parametrize("rotation", range(4))
def test_the_upright_rotation_holds_under_every_mirror(rotation: int, flip_h: bool, flip_v: bool) -> None:
    """The way up is found on one set of mirrors and used on another: the picture must stand up on both."""
    from negpy.features.geometry.processor import GeometryProcessor
    from negpy.domain.interfaces import PipelineContext

    shown = GeometryConfig(rotation=rotation, flip_horizontal=flip_h, flip_vertical=flip_v)

    def top(geometry: GeometryConfig, scan: np.ndarray) -> float:
        h, w = scan.shape[:2]
        out = GeometryProcessor(geometry).process(
            scan, PipelineContext(original_size=(w, h), scale_factor=1.0, process_mode="Transparency")
        )
        return float(out[0].mean() - out[-1].mean())

    # The one scan of four that stands upright in `shown`: bright on top.
    scans = [np.rot90(np.repeat(np.linspace(1, 0, 8, dtype=np.float32), 8).reshape(8, 8, 1).repeat(3, 2), k).copy() for k in range(4)]
    (scan,) = [s for s in scans if top(shown, s) > 0.9]

    upright = upright_rotation(shown)
    for other_h in (False, True):
        for other_v in (False, True):
            other = GeometryConfig(flip_horizontal=other_h, flip_vertical=other_v)
            assert top(replace(other, rotation=rotation_from_upright(upright, other)), scan) > 0.9


def test_a_new_photo_opens_upright_and_is_no_edit(app) -> None:
    files = _add(app, "a", "b", "c")
    assert app._orient_unseen == {"ha", "hb", "hc"}

    app._turn_new_frames([BatchOrientResult(files[0], 1, AS_SCANNED), BatchOrientResult(files[1], 0, AS_SCANNED)])

    assert _rotation(app, files[0]) == 1 and _rotation(app, files[1]) == 0
    assert app.session.repo.saved_hashes(["ha", "hb", "hc"]) == set()
    assert app._orient_unseen == {"hc"}


def test_a_photo_is_looked_at_once(app) -> None:
    files = _add(app, "a", "b")
    app._turn_new_frames([BatchOrientResult(files[0], 3, AS_SCANNED), BatchOrientResult(files[1], 0, AS_SCANNED, unsure=True)])

    app.session.state.uploaded_files.clear()
    files = _add(app, "a", "b")

    assert app._orient_unseen == set()
    assert _rotation(app, files[0]) == 3 and _rotation(app, files[1]) == 0


def test_the_strip_can_show_just_the_photos_it_was_not_sure_about(app) -> None:
    files = _add(app, "a", "b", "c")
    app._turn_new_frames([BatchOrientResult(files[0], 1, AS_SCANNED), BatchOrientResult(files[1], 0, AS_SCANNED, unsure=True)])

    model = app.session.asset_model
    model.set_sheet_filter("unsure")
    assert model.visible_actual_indices() == {1}  # not "c", which it has not looked at yet

    app._turn_new_frames([BatchOrientResult(files[2], 0, AS_SCANNED, unsure=True)])
    assert model.visible_actual_indices() == {1, 2}


def test_a_frame_that_leaves_the_not_sure_list_is_written_before_another_opens(app) -> None:
    """The strip opens the next frame it shows when the open one leaves the list. The turn belongs to the first."""
    files = _add(app, "a", "b")
    app._turn_new_frames([BatchOrientResult(f, 0, AS_SCANNED, unsure=True) for f in files])
    session = app.session
    session.asset_model.set_sheet_filter("unsure")
    session.select_file(0)
    session.state.preview_raw = np.zeros((8, 8, 3), dtype=np.float32)
    session.files_changed.connect(lambda: session.select_file(1))

    with (
        patch.object(controller_module, "orient_prediction_for_linear", return_value=OrientPrediction(1, 0.95, 0.9)),
        patch.object(controller_module, "flatfield_source", side_effect=lambda raw, *_a, **_k: raw),
    ):
        app.auto_orient_frame()

    assert session.state.current_file_hash == "hb"
    assert _rotation(app, files[0]) == 1 and _rotation(app, files[1]) == 0
    assert session.asset_model.visible_actual_indices() == {1}


@pytest.mark.parametrize(
    ("turns", "unsure", "message"),
    [
        (1, False, "Auto Orient turned 2 new frames upright"),
        (0, True, "Auto Orient is not sure about 2 new frames; see the Sheet filter"),
        (0, False, None),
    ],
)
def test_the_first_look_says_what_it_did(app, turns: int, unsure: bool, message) -> None:
    files = _add(app, "a", "b")
    app.set_status = MagicMock()
    app._turn_new_frames([BatchOrientResult(f, turns, AS_SCANNED, unsure=unsure) for f in files])
    assert [c.args[0] for c in app.set_status.call_args_list] == ([message] if message else [])


def test_the_first_look_names_both_when_it_turned_some_and_doubts_others(app) -> None:
    files = _add(app, "a", "b", "c")
    app.set_status = MagicMock()
    app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED, unsure=f is files[0]) for f in files])
    assert app.set_status.call_args.args[0] == "Auto Orient turned 2 new frames upright and is not sure about 1; see the Sheet filter"


def test_a_photo_that_failed_is_looked_at_again_next_time(app) -> None:
    files = _add(app, "a")
    app._turn_new_frames([BatchOrientResult(files[0], 0, AS_SCANNED, failed=True)])
    assert app._orient_unseen == set()

    app._note_unseen_frames()
    assert app._orient_unseen == {"ha"}


def test_an_edited_photo_is_left_alone(app) -> None:
    app.session.repo.save_file_settings("ha", WorkspaceConfig(), file_path="/r/a.tif")

    _add(app, "a", "b")

    assert app._orient_unseen == {"hb"}


def test_the_preference_turns_the_first_look_off(app) -> None:
    app.session.set_auto_orient_new(False)
    _add(app, "a")
    assert app._orient_unseen == set()

    app.session.set_auto_orient_new(True)
    assert app._orient_unseen == {"ha"}

    app.session.set_auto_orient_new(False)
    assert app._orient_unseen == set()
    assert app.session.repo.get_global_setting("auto_orient_new") is False


def test_a_photo_turned_by_hand_during_the_look_keeps_its_turn(app) -> None:
    files = _add(app, "a", "b")
    app.session.repo.save_file_settings("ha", hand_rotated_config(WorkspaceConfig(), 2), file_path="/r/a.tif")

    app._turn_new_frames([BatchOrientResult(files[0], 1, AS_SCANNED)])

    assert _rotation(app, files[0]) == 2


def test_the_open_photo_turns_before_its_first_picture(app) -> None:
    files = _add(app, "a", "b")
    app.session.select_file(0)
    look = app._first_look_input()
    assert look is not None and look.file_info is files[0]

    app._on_first_look(BatchOrientResult(files[0], 1, AS_SCANNED), 7)
    app._turn_first_look(6)  # another load's look: dropped
    assert app.state.config.geometry.rotation == 0

    app._on_first_look(BatchOrientResult(files[0], 1, AS_SCANNED), 7)
    app._turn_first_look(7)
    assert app.state.config.geometry.rotation == 1
    assert app._first_look_input() is None
    assert app.session.repo.load_upright_turns(["ha"]) == {"ha": 1}
    assert app.session.repo.saved_hashes(["ha"]) == set()


def _make_thumbnails(controller) -> None:
    """Runs the thumbnail worker to its end, over scans with their bright side on the right."""
    scan = np.zeros((60, 90, 3), dtype=np.uint8)
    scan[:, 60:] = 255
    for f in controller.state.uploaded_files:
        f["process_mode"] = "Transparency"
    worker = ThumbnailWorker(controller.asset_store)
    worker.partial.connect(controller._apply_thumbnails)
    asked: list = []
    controller.thumbnail_requested.disconnect()
    controller.thumbnail_requested.connect(asked.append)
    controller.generate_missing_thumbnails()
    with patch.object(thumbnails, "decode_bounded_source_preview", side_effect=lambda *_a, **_k: Image.fromarray(scan)):
        for files in asked:
            worker.generate(files)
            while worker._active:
                QApplication.processEvents()


def _bright_side(controller, asset: dict) -> str:
    icon = controller.state.thumbnails[asset_thumbnail_key(asset)]
    image = icon.pixmap(icon.availableSizes()[0]).toImage()
    w, h = image.width(), image.height()
    at = {"right": (w * 9 // 10, h // 2), "top": (w // 2, h // 10), "left": (w // 10, h // 2), "bottom": (w // 2, h * 9 // 10)}
    return max(at, key=lambda side: image.pixelColor(*at[side]).lightness())


@pytest.mark.parametrize("made", ["before the look", "after it", "in the next session"])
def test_the_film_strip_shows_a_new_photo_as_the_look_turned_it(app, tmp_path, made: str) -> None:
    app.asset_store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    app.asset_store.initialize()
    files = _add(app, "a", "b", "c")
    if made == "before the look":
        _make_thumbnails(app)

    app._turn_new_frames([BatchOrientResult(f, turns, AS_SCANNED) for f, turns in zip(files, (1, 0, 3))])
    if made == "in the next session":
        app.session.clear_files()
        files = _add(app, "a", "b", "c")
    _make_thumbnails(app)

    assert [_bright_side(app, f) for f in files] == ["top", "right", "bottom"]
    app.state.thumbnails.clear()  # as after a restart: the copies on disk
    _make_thumbnails(app)
    assert [_bright_side(app, f) for f in files] == ["top", "right", "bottom"]


def test_a_sideways_thumbnail_from_before_the_mark_is_made_again(app, tmp_path) -> None:
    """An older one of a photo that Auto Orient turned may have stayed as scanned, and one that stands as scanned may
    have been turned."""
    app.asset_store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    app.asset_store.initialize()
    files = _add(app, "a", "b")
    app._turn_new_frames([BatchOrientResult(f, turns, AS_SCANNED) for f, turns in zip(files, (1, 0))])
    old = Image.new("RGB", (APP_CONFIG.thumbnail_size, APP_CONFIG.thumbnail_size * 2 // 3))
    old.paste((255, 255, 255), (old.width * 2 // 3, 0, old.width, old.height))
    for f, picture in zip(files, (old, old.transpose(Image.Transpose.ROTATE_180))):
        app.asset_store.save_thumbnail(asset_thumbnail_key(f), picture, fingerprint=QUICK)

    _make_thumbnails(app)

    assert [_bright_side(app, f) for f in files] == ["top", "right"]


def test_a_split_scan_joined_from_edited_halves_stands_as_its_file_does(app, tmp_path) -> None:
    """Its print joins the halves, each with its own edit, so the turn of the whole scan does not count."""
    app.asset_store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    app.asset_store.initialize()
    files = _add(app, "a", "b")
    app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED) for f in files])
    app.session.repo.save_file_settings(half_hash(files[0]["hash"], 1), WorkspaceConfig(), file_path=files[0]["path"])
    remember_split_scans(app.session.repo, [files[0]["hash"]])
    app._mark_diptychs(files)

    for _ in range(2):  # made, then read from disk
        _make_thumbnails(app)
        assert [_bright_side(app, f) for f in files] == ["right", "top"]
        app.state.thumbnails.clear()


def _until_straight(controller) -> None:
    while controller._straighten_pending:
        QApplication.processEvents()


def test_the_strip_follows_a_mirror_that_carries_to_photos_with_no_edit(app, tmp_path) -> None:
    app.asset_store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    app.asset_store.initialize()
    files = _add(app, "a", "c", *(f"n{i}" for i in range(controller_module._STRAIGHTEN_CHUNK + 2)))
    app.session.repo.save_file_settings("hc", WorkspaceConfig(), file_path=files[1]["path"])
    app.session.select_file(0)
    _make_thumbnails(app)

    repainted = MagicMock(wraps=app.session.asset_model.refresh_thumbnails)
    app.session.asset_model.refresh_thumbnails = repainted

    for flipped, side in ((True, "left"), (False, "right")):
        app.session.update_config(replace(app.state.config, geometry=GeometryConfig(flip_horizontal=flipped)), persist=True, render=False)
        repainted.reset_mock()
        _until_straight(app)
        assert [_bright_side(app, f) for f in files[1:]] == ["right"] + [side] * (len(files) - 2)
        assert {k for c in repainted.call_args_list for k in c.args[0]} == {asset_thumbnail_key(f) for f in files if f is not files[1]}

    # Nothing to do for an edit that leaves the mirror alone.
    app.session.update_config(replace(app.state.config, geometry=GeometryConfig(fine_rotation=1.0)), persist=True, render=False)
    assert not app._straighten_pending


def test_a_carried_mirror_is_stored_once(app, tmp_path) -> None:
    """The thumbnail worker does not know of it, so it must not turn a stored picture back."""
    app.asset_store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    app.asset_store.initialize()
    files = _add(app, "a", "b")
    app.session.select_file(0)
    app.session.update_config(replace(app.state.config, geometry=GeometryConfig(flip_horizontal=True)), persist=True, render=False)
    _make_thumbnails(app)
    assert _bright_side(app, files[1]) == "left"

    app.state.thumbnails.clear()
    with patch.object(app.asset_store, "save_thumbnail") as save:
        _make_thumbnails(app)
    assert _bright_side(app, files[1]) == "left"
    save.assert_not_called()


def test_the_strip_follows_a_reset_of_photos_that_are_not_open(app, tmp_path) -> None:
    app.asset_store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    app.asset_store.initialize()
    files = _add(app, "a", "b")
    app.session.select_file(0)
    turned = replace(WorkspaceConfig(), geometry=GeometryConfig(rotation=1))
    app.session.repo.save_file_settings("hb", turned, file_path=files[1]["path"])
    _make_thumbnails(app)
    assert _bright_side(app, files[1]) == "top"

    app.session.reset_roll([files[1]])
    _until_straight(app)

    assert _bright_side(app, files[1]) == "right"


def test_a_photo_painted_by_its_print_is_not_straightened(app, tmp_path) -> None:
    """Its copy on disk may still be the placeholder."""
    app.asset_store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    app.asset_store.initialize()
    files = _add(app, "a", "b")
    _make_thumbnails(app)
    app.state.rendered_thumbnails.add(asset_thumbnail_key(files[1]))
    app.session.repo.save_file_settings("hb", replace(WorkspaceConfig(), geometry=GeometryConfig(rotation=1)), file_path="/r/b.tif")

    app._straighten_thumbnails(files)
    _until_straight(app)

    assert _bright_side(app, files[1]) == "right"


def test_the_open_photos_thumbnail_turns_with_it(app, tmp_path) -> None:
    app.asset_store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    app.asset_store.initialize()
    files = _add(app, "a", "b")
    app.session.select_file(0)
    _make_thumbnails(app)

    app._on_first_look(BatchOrientResult(files[0], 1, AS_SCANNED), 7)
    app._turn_first_look(7)

    assert [_bright_side(app, f) for f in files] == ["top", "right"]


def test_an_unsure_open_photo_waits_for_its_roll(app) -> None:
    files = _add(app, "a")
    app.session.select_file(0)

    app._on_first_look(BatchOrientResult(files[0], 0, AS_SCANNED, unsure=True), 1)
    app._turn_first_look(1)

    assert app._orient_unseen == {"ha"}


def test_reset_settings_keeps_a_photo_upright(app) -> None:
    files = _add(app, "a")
    app.session.select_file(0)
    app._on_first_look(BatchOrientResult(files[0], 1, AS_SCANNED), 1)
    app._turn_first_look(1)

    app.session.reset_settings()

    assert app.state.config.geometry.rotation == 1


def test_the_turn_follows_a_carried_mirror() -> None:
    flipped = replace(WorkspaceConfig(), geometry=GeometryConfig(flip_vertical=True))

    assert resolve_asset_upright(flipped, {"upright": 0}).geometry.rotation == 2
    assert resolve_asset_upright(flipped, {"upright": None}) is flipped
    assert resolve_asset_upright(flipped, {}) is flipped


def test_clear_saved_edits_forgets_what_auto_orient_found(app) -> None:
    repo = app.session.repo
    repo.save_upright_turns({"ha": 1, "hb": None})
    repo.save_upright_turns({"ha": None, "hb": 2})  # a doubt never replaces a way up
    assert repo.load_upright_turns(["ha", "hb", "hc"]) == {"ha": 1, "hb": 2}

    repo.clear_saved_edits()

    assert repo.load_upright_turns(["ha", "hb"]) == {}


def test_an_export_of_unopened_photos_turns_each_its_own_way(app) -> None:
    files = _add(app, "a", "b", "c")
    app.session.select_file(0)
    app.state.config = replace(app.state.config, geometry=replace(app.state.config.geometry, rotation=2))
    app._turn_new_frames([BatchOrientResult(files[1], 1, AS_SCANNED)])

    assert app._config_for_batch_asset(files[1]).geometry.rotation == 1
    assert app._batch_params_for(files[1]).geometry.rotation == 1


def test_a_missing_model_is_asked_for_and_the_photos_wait(app, model) -> None:
    model.here = False
    asked = []
    app.orient_model_needed.connect(asked.append)
    _add(app, "a", "b")

    assert asked == [None] and set(app._orient_unseen) == {"ha", "hb"}

    tasks: list[BatchOrientTask] = []
    app.first_orient_requested.connect(tasks.append)
    app._run_background_passes()
    assert tasks == []
    model.here = True
    app.look_at_new_frames()
    assert [f.file_info["hash"] for f in tasks[0].frames] == ["ha", "hb"] and tasks[0].background


def test_the_buttons_ask_for_a_missing_model_and_run_after_it(app, model) -> None:
    model.here = False
    asked = []
    app.orient_model_needed.connect(asked.append)
    app.session.set_auto_orient_new(False)
    _add(app, "a", "b")
    app.session.select_file(0)
    app.state.preview_raw = np.zeros((8, 8, 3), dtype=np.float32)
    app.batch_orient_requested.disconnect()
    runs: list[BatchOrientTask] = []
    app.batch_orient_requested.connect(runs.append)

    app.auto_orient_frame()
    assert app.request_batch_auto_orient() is False
    app.set_orient_after_crop(True)
    assert len(asked) == 3 and not app.state.config.geometry.autocrop_orient

    model.here = True
    asked[1]()
    assert len(runs[0].frames) == 2
    asked[2]()
    assert app.state.config.geometry.autocrop_orient


def _window(tour: bool) -> SimpleNamespace:
    """What MainWindow._offer_orient_model reads, with or without the first-run tour on screen."""
    overlay = SimpleNamespace(isVisible=lambda: tour)
    return SimpleNamespace(
        controller=MagicMock(),
        _offering_orient_model=False,
        _orient_offer_waits=False,
        _resume_white_offer=lambda: None,
        tutorial_overlay=overlay,
    )


@pytest.mark.parametrize("accepted", [True, False])
@pytest.mark.parametrize("by_button", [True, False])
def test_the_download_prompt_goes_on_or_turns_the_preference_off(monkeypatch, accepted: bool, by_button: bool) -> None:
    from PyQt6.QtWidgets import QDialog

    from negpy.desktop.view import main_window

    code = QDialog.DialogCode.Accepted if accepted else QDialog.DialogCode.Rejected
    monkeypatch.setattr(main_window, "OrientDownloadDialog", lambda *_a, **_k: SimpleNamespace(exec=lambda: code))
    window = _window(tour=False)
    then = MagicMock() if by_button else None

    MainWindow._offer_orient_model(window, then)

    assert window.controller.look_at_new_frames.called is accepted
    assert window.controller.session.set_auto_orient_new.called is (not accepted and not by_button)
    if then is not None:
        assert then.called is accepted


def test_the_roll_average_pass_reads_new_frames_off_its_own_decode(app) -> None:
    files = _add(app, "a", "b", "c")
    app.background_normalization_requested.disconnect()
    tasks = []
    app.background_normalization_requested.connect(tasks.append)
    app.state.active_roll_id = "roll-1"
    app._orient_unseen.remove("hb")
    app._waits_for_auto_crop = MagicMock(return_value=False)

    app._run_background_passes()

    assert tasks[0].orient == {"ha", "hc"}
    assert app._first_orient_token is None  # one pass at a time
    assert files[0]["hash"] == "ha"


def test_new_frames_still_turn_when_the_roll_average_fails(app) -> None:
    _add(app, "a", "b")
    app.background_normalization_requested.disconnect()
    app.state.active_roll_id = "roll-1"
    app._waits_for_auto_crop = MagicMock(return_value=False)
    tasks: list[BatchOrientTask] = []
    app.first_orient_requested.connect(tasks.append)
    app._run_background_passes()
    assert tasks == []

    app.bg_norm_worker.error.emit("All files in batch failed analysis")

    assert [f.file_info["hash"] for f in tasks[0].frames] == ["ha", "hb"]


def test_the_background_run_uses_a_decoded_preview_and_caches_none() -> None:
    decoded = []

    def decode(_service, info, _config, _space, *, cache_for_navigation=True):
        decoded.append((info["hash"], cache_for_navigation))
        return np.zeros((8, 8, 3), np.float32), {}

    worker = BatchOrientWorker(preview_service=None)
    results: list[list[BatchOrientResult]] = []
    worker.finished.connect(results.append)
    frames = [BatchOrientInput({"hash": h, "name": h}, WorkspaceConfig()) for h in ("warm", "cold")]
    with (
        patch.object(render_module, "orient_model_available", return_value=True),
        patch.object(
            render_module,
            "_peek_asset_preview_with_meta",
            side_effect=lambda _s, info, *_a: (np.zeros((8, 8, 3), np.float32), {}) if info["hash"] == "warm" else None,
        ),
        patch.object(render_module, "_decode_asset_preview_with_meta", side_effect=decode),
        patch.object(render_module, "_predict_upright", return_value=OrientPrediction(1, 0.9, 0.8, (0.03, 0.9, 0.04, 0.03))),
    ):
        worker.process(BatchOrientTask(frames=frames, workspace_color_space="Adobe RGB", generation=1, background=True))

    assert decoded == [("cold", False)]
    assert [r.turns_ccw for r in results[0]] == [1, 1]


def _looks(controller) -> list[BatchOrientTask]:
    tasks: list[BatchOrientTask] = []
    controller.first_orient_requested.connect(tasks.append)
    return tasks


def test_a_photo_turned_by_hand_before_the_look_gets_none(app) -> None:
    files = _add(app, "a", "b", "c")
    app.session.select_file(0)
    app.state.selected_indices = [0, 1]
    app.rotate_thumbnails(app.session.rotate_selected_frames(1), 1)
    tasks = _looks(app)

    app._run_background_passes()

    assert [f.file_info["hash"] for f in tasks[0].frames] == ["ha", "hc"]
    app.session.select_file(1)
    assert app._first_look_input() is None and _rotation(app, files[1]) == 1


def _rotate(controller, *steps: int) -> None:
    """Rotate on the toolbar: the open frame, or the selected ones."""
    toolbar = SimpleNamespace(session=controller.session, controller=controller)
    for step in steps:
        ActionToolbar.rotate(toolbar, step)


@pytest.mark.parametrize("steps", [(1,), (1, -1), (1, 1, 1, 1)])  # also when it stands as before again
@pytest.mark.parametrize("loading", [False, True])
def test_the_open_photo_turned_by_hand_gets_no_look(app, steps: tuple, loading: bool) -> None:
    files = _add(app, "a", "b")
    app.session.select_file(0)
    look = app._first_look_input()
    _rotate(app, *steps)

    if loading:
        assert look is not None
        app._on_first_look(BatchOrientResult(look.file_info, 1, AS_SCANNED), 1)
        app._turn_first_look(1)
    else:
        assert app._first_look_input() is None
        app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED) for f in files])
        assert _rotation(app, files[1]) == 1
    assert app.state.config.geometry.rotation == sum(steps) % 4
    assert app.session.repo.load_upright_turns(["ha"]) == {}


def test_a_selected_photo_turned_there_and_back_gets_no_look(app) -> None:
    files = _add(app, "a", "b")
    app.session.select_file(0)
    app.state.selected_indices = [1]
    _rotate(app, 1, -1)

    app._turn_new_frames([BatchOrientResult(files[1], 1, AS_SCANNED)])

    assert _rotation(app, files[1]) == 0


@pytest.mark.parametrize("missed", [False, True])
def test_an_undone_turn_leaves_the_photo_to_the_look(app, missed: bool) -> None:
    """Also when the roll's look came by while the turn stood. Redo and a saved print still hold the turn by hand."""
    files = _add(app, "a")
    app.session.select_file(0)
    _rotate(app, 1)
    app.session.save_work_print("mine")
    if missed:
        app._turn_new_frames([BatchOrientResult(files[0], 3, AS_SCANNED)])
        assert app.state.config.geometry.rotation == 1
    app.session.undo()
    tasks = _looks(app)
    app._run_first_orient()
    assert [f.file_info for f in tasks[0].frames] == files

    app._on_first_orient_finished([BatchOrientResult(files[0], 3, AS_SCANNED)])

    assert app.state.config.geometry.rotation == 3
    assert app.session.repo.load_work_print("ha", "mine").geometry.rotation == 1
    app.session.redo()
    assert app.state.config.geometry.rotation == 1


def test_a_found_rotation_is_not_carried_onto_the_next_photo(app) -> None:
    """With Rotation set to carry, a photo Auto Orient is not sure about stays as scanned."""
    save_sticky_rows(app.session.repo, ["geometry.rotation"])
    files = _add(app, "a", "b", "c")
    app._turn_new_frames([BatchOrientResult(files[0], 1, AS_SCANNED), BatchOrientResult(files[1], 0, AS_SCANNED, unsure=True)])
    changed = MagicMock()
    app.session.carried_turn_changed.connect(changed)
    app.session.select_file(0)
    app.session.update_config(app.state.config, persist=True, render=False, record_history=False)
    assert _rotation(app, files[1]) == 0

    # Nor one that a button or Auto Crop turned while it was open.
    app._write_orient_results([BatchOrientResult(files[0], 2, (1, False, False))])
    assert app.state.config.geometry.rotation == 3 and _rotation(app, files[1]) == 0
    for batch in (False, True):
        app.session.store_upright({"ha": 0})
        armed = replace(GeometryConfig(), crop_from_auto=True, autocrop_orient=True)
        app.session.update_config(replace(app.state.config, geometry=armed), persist=True, render=False)
        if batch:
            app._active_batch, app._active_batch_token, app._autocrop_batch_token = "autocrop", 5, 5
            app._autocrop_started_auto, app._autocrop_dispatched, app._autocrop_preflight_skipped = {}, 1, 0
            shown = _autocrop_fingerprint(app.state.config, app.state.workspace_color_space)
            crop = BatchAutoCropResult(files[0], shown, (0.1, 0.1, 0.9, 0.9), 0.0, 1.0, True, orient_turns=1, oriented=True)
            app._on_batch_autocrop_finished([crop])
        else:
            with (
                patch.object(image_processor, "resolve_autocrop_rect", return_value=(0.1, 0.2, 0.9, 0.8)),
                patch.object(image_processor, "orient_turns_for_linear", return_value=1),
            ):
                _settings, found = image_processor._resolve_armed_autocrop(np.zeros((60, 80, 3), np.float32), app.state.config)
            app._freeze_resolved_auto_crop({"autocrop_resolved": found})
        assert app.state.config.geometry.rotation == 1 and _rotation(app, files[1]) == 0

    # One turned by hand carries, also to the same rotation.
    app.session.select_file(2)
    changed.reset_mock()
    _rotate(app, 1)
    assert _rotation(app, files[1]) == 1
    changed.assert_called()

    # So does one from a session before Auto Orient.
    stored = app.session.repo.get_global_setting(STICKY_CONFIG_KEY)
    del stored["rotated_by_hand"]
    app.session.repo.save_global_setting(STICKY_CONFIG_KEY, stored)
    assert _rotation(app, files[1]) == 1


def test_a_carried_auto_crop_stays_on_its_part_of_the_scan(app) -> None:
    """A photo that stands another way and has a hand-drawn crop was edited in between."""
    save_sticky_rows(app.session.repo, ["geometry.crop_rect"])
    files = _add(app, "a", "b", "c")
    app.session.select_file(0)
    found = GeometryConfig(crop_from_auto=True, crop_rect=(0.05, 0.1, 0.6, 0.9))
    found = replace(found, crop_detect_key=autocrop_detection_key(found))
    app.session.update_config(replace(app.state.config, geometry=found), persist=True, render=False)
    app.session.select_file(1)
    drawn = GeometryConfig(rotation=1, rotated_by_hand=True, crop_rect=(0.2, 0.2, 0.8, 0.8))
    app.session.update_config(replace(app.state.config, geometry=drawn), persist=True, render=False)

    assert app.session.config_for_asset(files[2]).geometry == found


def test_a_carried_rotation_is_no_turn_by_hand(app) -> None:
    """Rotation can be set to carry onto the next file, which then still gets its look."""
    save_sticky_rows(app.session.repo, ["geometry.rotation"])
    files = _add(app, "a", "b")
    app.session.select_file(0)
    _rotate(app, 1, 1)
    _edit(app, files[1], exposure={"density": 1.5})
    assert _rotation(app, files[1]) == 2

    app._turn_new_frames([BatchOrientResult(files[1], 3, (2, False, False))])

    assert _rotation(app, files[1]) == 1


def _edit(controller, asset: dict, **fields) -> WorkspaceConfig:
    """A saved edit with its undo steps on a photo that is not open."""
    before = controller.session.config_for_asset(asset)
    after = replace(before, **{section: replace(getattr(before, section), **changes) for section, changes in fields.items()})
    controller.session.push_external_history(asset["hash"], before, after)
    controller.session.repo.save_file_settings(asset["hash"], after, file_path=asset["path"])
    return after


def test_an_edited_photo_that_waited_turns_with_its_crop_and_its_undo_steps(app) -> None:
    """A preset applied to the whole roll before the look ends must not leave it sideways."""
    files = _add(app, "a", "b")
    edit = _edit(app, files[1], exposure={"density": 1.5}, geometry={"crop_rect": (0.1, 0.2, 0.6, 0.7)})
    app.session.repo.save_work_print("hb", "first", edit)

    app._turn_new_frames([BatchOrientResult(files[1], 1, AS_SCANNED)])

    assert app.session.repo.load_work_print("hb", "first") == rotated_config(edit, 1)
    app.session.select_file(1)
    config = app.state.config
    assert config.geometry.rotation == 1 and config.exposure.density == 1.5
    assert config.geometry.crop_rect == rotate_normalized_rect((0.1, 0.2, 0.6, 0.7), 1)
    app.session.undo()
    config = app.state.config
    assert config.geometry.rotation == 1 and config.exposure.density != 1.5 and config.geometry.crop_rect is None


def test_undo_last_batch_goes_past_the_look(app) -> None:
    files = _add(app, "a", "b", "c")
    session = app.session
    session.select_file(0)
    with session.recording_batch("Apply to Frames"):
        config = app.state.config
        session.update_config(replace(config, exposure=replace(config.exposure, density=1.7)), persist=True, render=False)
        for f in files[1:]:
            _edit(app, f, exposure={"density": 1.7}, geometry={"crop_rect": (0.1, 0.2, 0.6, 0.7)})

    app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED) for f in files])
    assert [_rotation(app, f) for f in files[1:]] == [1, 1] and app.state.config.geometry.rotation == 1

    assert app.can_undo_batch() and session.undo_last_batch() == (3, 0)
    for config in (app.state.config, session.config_for_asset(files[1]), session.config_for_asset(files[2])):
        assert config.geometry.rotation == 1 and config.geometry.crop_rect is None and config.exposure.density != 1.7


def test_redo_goes_past_the_look(app) -> None:
    files = _add(app, "a")
    session = app.session
    session.select_file(0)
    for density in (1.2, 1.4):
        config = app.state.config
        session.update_config(replace(config, exposure=replace(config.exposure, density=density)), persist=True, render=False)
    session.undo()

    app._turn_new_frames([BatchOrientResult(files[0], 1, AS_SCANNED)])

    session.redo()
    assert app.state.config.exposure.density == 1.4 and app.state.config.geometry.rotation == 1


@pytest.mark.parametrize("opened", [True, False])
def test_the_look_adds_no_undo_step_to_a_photo_without_one(app, opened: bool) -> None:
    """Measured values are saved without the user's doing, and are no edit. The metered box turns too."""
    files = _add(app, "a", "b")
    app.session.select_file(0 if opened else 1)
    base = WorkspaceConfig()
    key = f"{autocrop_detection_key(base.geometry)}|1.50"
    measured = replace(base, process=replace(base.process, meter_rect=(0.1, 0.2, 0.8, 0.7), meter_key=key))
    app.session.repo.save_file_settings("ha", measured, file_path="/r/a.tif")
    if opened:
        app.state.config = measured

    app._turn_new_frames([BatchOrientResult(files[0], 1, AS_SCANNED)])

    assert app.session.repo.load_file_settings("ha") == rotated_config(measured, 1)
    assert app.session.repo.load_history_step("ha", 0) is None and app.state.max_history_index == 0
    assert not opened or app.state.config == rotated_config(measured, 1)


@pytest.mark.parametrize(
    ("edit", "stands"), [({}, 1), ({"exposure": {"density": 1.5}}, 1), ({"geometry": {"rotation": 2, "rotated_by_hand": True}}, 2)]
)
def test_a_roll_closed_during_the_look_opens_upright(app, edit: dict, stands: int) -> None:
    """Also with an edit made meanwhile, unless that turned the photo."""
    files = _add(app, "a", "b")
    asked = list(files)
    if edit:
        _edit(app, files[0], **edit)
    app.session.clear_files()
    _add(app, "x")
    app.set_status = MagicMock()

    app._turn_new_frames([BatchOrientResult(asked[0], 1, AS_SCANNED), BatchOrientResult(asked[1], 0, AS_SCANNED, unsure=True)])

    app.set_status.assert_not_called()
    app.session.clear_files()
    files = _add(app, "a", "b")
    assert _rotation(app, files[0]) == stands and not app._waiting_frames()
    assert files[1]["upright"] is None


def test_an_edited_photo_waits_on_when_its_roll_closes_before_the_look(app) -> None:
    files = _add(app, "a", "b", "c")
    for f in files[:2]:
        _edit(app, f, exposure={"density": 1.5})
    app.session.clear_files()
    _add(app, "x")
    assert app._waiting_frames() == {"hx"}
    tasks = _looks(app)
    app._run_first_orient()
    assert [f.file_info["hash"] for f in tasks[0].frames] == ["hx"]
    app._on_first_orient_finished([BatchOrientResult(tasks[0].frames[0].file_info, 0, AS_SCANNED)])

    app.session.clear_files()
    files = _add(app, "a", "b", "c")
    app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED) for f in files])
    assert [_rotation(app, f) for f in files] == [1, 1, 1]


def test_a_photo_that_waits_in_another_roll_asks_for_no_model(app, model) -> None:
    _add(app, "a")
    app.session.clear_files()
    app.session.repo.save_upright_turns({"hx": 0})
    model.here = False
    asked = MagicMock()
    app.orient_model_needed.connect(asked)
    _add(app, "x")
    asked.assert_not_called()


def test_each_rolls_own_edit_gets_the_look(app) -> None:
    """Edit for This Roll in one of two rolls while the photo waits, then the look comes in the other."""
    app.load_file = MagicMock()
    files = _add(app, "a", "b")
    _edit(app, files[1], exposure={"density": 1.5})
    one, two = (rolls.create_virtual_roll(app.session.repo, n, [f["path"] for f in files]) for n in ("1", "2"))
    app.state.active_roll_id = one
    app.session.select_file(1)
    app.request_fork_edit_for_roll()
    own = files[1]["hash"]
    app.session.clear_files()

    app.state.active_roll_id = two
    files = _add(app, "a", "b")
    assert "hb" in app._waiting_frames()
    app._turn_new_frames([BatchOrientResult(files[1], 1, AS_SCANNED)])
    assert _rotation(app, files[1]) == 1
    app.session.clear_files()

    app.state.active_roll_id = one
    app.session.add_files([], validated_info=[{"name": "b.tif", "path": "/r/b.tif", "hash": own}])
    app._note_unseen_frames()
    assert app._waiting_frames() == {own}


def test_auto_crop_all_crops_a_photo_that_opens_meanwhile(app) -> None:
    """Its turn waits for the end of the run, which leaves out the crop of a photo that changed."""
    files = _add(app, "a", "b")
    app.session.select_file(0)
    app.batch_autocrop_requested.disconnect()
    asked: list = []
    app.batch_autocrop_requested.connect(asked.append)
    assert app.request_batch_auto_crop()
    app.session.select_file(1)
    app._on_first_look(BatchOrientResult(files[1], 1, AS_SCANNED), 1)
    app._turn_first_look(1)
    app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED) for f in files])  # a look that ended as the run began
    rect = (0.1, 0.2, 0.9, 0.9)
    app._on_batch_autocrop_finished([BatchAutoCropResult(f.file_info, f.fingerprint, rect, 0.0, 1.0, True) for f in asked[0].frames])
    assert app._waiting_frames() == {"ha", "hb"} and app.state.config.geometry.crop_rect == rect

    app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED) for f in files])
    for f in files:
        geometry = app.session.config_for_asset(f).geometry
        assert geometry.rotation == 1 and geometry.crop_rect == rotate_normalized_rect(rect, 1)


def test_orient_after_crop_applied_with_the_crop_looks_at_each_photo(app) -> None:
    """The Auto Crop card's Apply hands the crop over as found, and only a new one is looked at."""
    source = GeometryConfig(crop_rect=(0.1, 0.2, 0.7, 0.8), crop_from_auto=True, autocrop_orient=True, autocrop_oriented=True)
    source = replace(source, crop_detect_key=autocrop_detection_key(source))
    ids = ("geometry.crop_rect", "geometry.autocrop_orient")
    armed = _place(app, vars(source), WorkspaceConfig(), *ids)
    assert orients_on_arm(armed) and armed.crop_detect_key != autocrop_detection_key(armed)
    for settled in ({"rotated_by_hand": True}, {"autocrop_oriented": True}):
        target = replace(WorkspaceConfig(), geometry=GeometryConfig(**settled))
        placed = _place(app, vars(source), target, *ids)
        assert (placed.crop_detect_key == autocrop_detection_key(placed)) and placed.crop_rect == source.crop_rect


@pytest.mark.parametrize("horizontal", [True, False])
def test_flip_mirrors_each_selected_photo_once(app, horizontal: bool) -> None:
    """One with no edit takes the open photo's mirror as soon as that is saved, so the others go first."""
    files = _add(app, "a", "b")
    app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED) for f in files])
    app.session.select_file(0)
    app.session.update_selection([0, 1])
    want = [flipped_config(app.session.config_for_asset(f), horizontal).geometry for f in files]
    toolbar = SimpleNamespace(controller=MagicMock(), session=app.session, btn_flip_h=MagicMock(), btn_flip_v=MagicMock())

    ActionToolbar.flip(toolbar, "horizontal" if horizontal else "vertical")

    for f, geometry in zip(files, want):
        got = app.session.config_for_asset(f).geometry
        assert (got.rotation, got.flip_horizontal, got.flip_vertical) == (
            geometry.rotation,
            geometry.flip_horizontal,
            geometry.flip_vertical,
        )


@pytest.mark.parametrize("open_first", [True, False])
def test_a_pasted_mirror_reaches_every_selected_photo_alike(app, open_first: bool) -> None:
    """The open photo is written last: one with no edit would take its new mirror, and stand upright under it."""
    files = _add(app, "a", "b", "c")
    app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED) for f in files])
    app.session.select_file(0)
    app.session.update_selection([0, 1, 2] if open_first else [1, 2, 0])
    app.state.clipboard = replace(WorkspaceConfig(), geometry=GeometryConfig(flip_vertical=True))

    app.session.apply_pasted_fields([r for r in all_rows() if r.id == "geometry.flip_vertical"], include_bounds=False)

    for f in files:
        geometry = app.session.config_for_asset(f).geometry
        assert (geometry.rotation, geometry.flip_vertical) == (1, True)


def _strip_store(app, tmp_path) -> LocalAssetStore:
    app.asset_store = store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    store.initialize()
    return store


def _scan_picture(rotation: int = 0, flip_h: bool = False, flip_v: bool = False) -> Image.Image:
    """A scan with one bright corner, drawn as a frame that stands so."""
    long = APP_CONFIG.thumbnail_size
    pixels = np.zeros((long // 2, long, 3), np.uint8)
    pixels[: long // 4, : long // 2] = 220
    return Image.fromarray(np.ascontiguousarray(apply_geometry_orientation(pixels, rotation, flip_h, flip_v)))


def _same_picture(one: Image.Image, other: Image.Image) -> bool:
    return one.size == other.size and np.abs(np.asarray(one, np.int16) - np.asarray(other, np.int16)).mean() < 3


@pytest.mark.parametrize("version", [None, 1])
@pytest.mark.parametrize("turns", [1, 2])  # two undo a vertical mirror: the scan was upright
@pytest.mark.parametrize(("flip_h", "flip_v"), [(False, False), (True, False), (False, True), (True, True)])
def test_a_strip_picture_that_an_older_negpy_drew_since_is_turned_once(
    app, tmp_path, monkeypatch, flip_h, flip_v, turns: int, version
) -> None:
    """It knows no turn from Auto Orient, and draws the photo as scanned, with the mirror carried to it."""
    store = _strip_store(app, tmp_path)
    save_sticky_rows(app.session.repo, ["geometry.flip_horizontal", "geometry.flip_vertical"])
    files = _add(app, "a", "b")
    app.session.select_file(0)
    mirrored = GeometryConfig(flip_horizontal=flip_h, flip_vertical=flip_v)
    app.session.update_config(replace(app.state.config, geometry=mirrored), persist=True, render=False)
    key = asset_thumbnail_key(files[1])
    with monkeypatch.context() as older:
        if version:  # one whose pictures this version calls out of date
            older.setattr(thumbnail_fingerprint_module, "THUMBNAIL_RENDER_VERSION", version)
        mark = app.thumbnail_fingerprint_for(app._config_for_batch_asset(files[1]))
    app._turn_new_frames([BatchOrientResult(files[1], turns, (0, flip_h, flip_v))])
    geometry = app._config_for_batch_asset(files[1]).geometry
    assert geometry.rotation and (geometry.flip_horizontal, geometry.flip_vertical) == (flip_h, flip_v)
    store.save_thumbnail(key, _scan_picture(0, flip_h, flip_v), fingerprint=mark)
    app.state.stale_thumbnails = {key}

    for _start in range(2):
        app.state.thumbnails.clear()
        app._apply_thumbnails({key: store.get_thumbnail(key)})
        assert _same_picture(store.get_thumbnail(key), _scan_picture(geometry.rotation, flip_h, flip_v))
        size = app.state.thumbnails[key].availableSizes()[0]
        assert (size.width(), size.height()) == _scan_picture(turns).size
    assert app._thumbnail_matches(files[1], store.get_thumbnail_fingerprint(key)) == (version is None)
    assert app.state.stale_thumbnails == (set() if version is None else {key})


@pytest.mark.parametrize("look", ["after the strip", "before the strip", "in an earlier session"])
@pytest.mark.parametrize("upright", [0, 1, 2])
@pytest.mark.parametrize(("flip_h", "flip_v"), [(False, False), (True, False), (False, True), (True, True)])
def test_a_quick_picture_from_an_older_negpy_turns_with_a_photo_that_a_mirror_is_carried_to(
    app, tmp_path, look: str, upright: int, flip_h: bool, flip_v: bool
) -> None:
    """It shows the file as it is, without the mirror. One that a build before this rule turned wrong is made again."""
    store = _strip_store(app, tmp_path)
    save_sticky_rows(app.session.repo, ["geometry.flip_horizontal", "geometry.flip_vertical"])
    files = _add(app, "a", "b")
    app.session.select_file(0)
    mirrored = GeometryConfig(flip_horizontal=flip_h, flip_vertical=flip_v)
    app.session.update_config(replace(app.state.config, geometry=mirrored), persist=True, render=False)
    key = asset_thumbnail_key(files[1])
    asked = dict(files[1])
    store.save_thumbnail(key, _scan_picture(2 if look == "in an earlier session" else 0), fingerprint=QUICK)

    def show(asset: dict) -> None:
        _mode, orientation = app.session.stored_mode_and_orientation(asset)
        with patch.object(thumbnails, "decode_bounded_source_preview", return_value=_scan_picture()):
            img = thumbnails.get_thumbnail_worker(
                "/r/b.tif", "hb", store, process_mode=ProcessMode.E6, orientation=orientation, looked_at="upright" in asset, remake=True
            )
        app._apply_thumbnails({key: img})

    if look == "after the strip":
        show(asked)
        assert _same_picture(store.get_thumbnail(key), _scan_picture(0, flip_h, flip_v))
    turns = (upright + (2 if flip_v else 0)) % 4
    app._turn_new_frames([BatchOrientResult(files[1], -turns % 4 if flip_h != flip_v else turns, (0, flip_h, flip_v))])
    if look != "after the strip":
        show(asked if look == "before the strip" else files[1])

    geometry = app._config_for_batch_asset(files[1]).geometry
    assert files[1]["upright"] == upright and geometry.rotation == turns
    assert _same_picture(store.get_thumbnail(key), _scan_picture(turns, flip_h, flip_v))
    size = app.state.thumbnails[key].availableSizes()[0]
    assert (size.width(), size.height()) == _scan_picture(turns).size


@pytest.mark.parametrize("version", [None, 1])
@pytest.mark.parametrize("look", ["earlier", "after the strip", "before the strip"])
@pytest.mark.parametrize("by", ["an older NegPy", "this one"])
def test_a_drawn_strip_picture_follows_mirrors_that_changed_since(app, tmp_path, monkeypatch, by: str, look: str, version) -> None:
    """Out of date for another reason too (*version*), one that an older NegPy drew may keep the mirrors it was drawn
    with, unless those are today's. The picture says nothing about them, so its dot has to stay."""
    store = _strip_store(app, tmp_path)
    files = _add(app, "a", "b")
    app.session.select_file(0)
    key = asset_thumbnail_key(files[1])
    pairs = [(h, v) for h in (False, True) for v in (False, True)]

    def carry(mirrors: tuple) -> None:
        geometry = replace(app.state.config.geometry, flip_horizontal=mirrors[0], flip_vertical=mirrors[1])
        app.session.update_config(replace(app.state.config, geometry=geometry), persist=True, render=False)

    for drawn, now, upright in [(d, n, u) for d in pairs for n in pairs for u in range(4)]:
        files[1].pop("upright", None)
        app.state.thumbnails.clear()
        app.state.stale_thumbnails.clear()
        app._thumbnails_turned_unshown.clear()
        carry(drawn)
        stands = 0
        if by == "this one" and look == "earlier":  # drawn turned
            app.session.store_upright({"hb": upright})
            stands = app._config_for_batch_asset(files[1]).geometry.rotation
        with monkeypatch.context() as other:
            if version:
                other.setattr(thumbnail_fingerprint_module, "THUMBNAIL_RENDER_VERSION", version)
            mark = app.thumbnail_fingerprint_for(app._config_for_batch_asset(files[1]))
        mark = mark.partition("@")[0] if by == "an older NegPy" else mark
        store.save_thumbnail(key, _scan_picture(stands, *drawn), fingerprint=mark)
        carry(now)
        if look == "after the strip":
            app._apply_thumbnails({key: store.get_thumbnail(key)})
            _until_straight(app)
        turns = (upright + (2 if now[1] else 0)) % 4
        if look == "earlier":
            app.session.store_upright({"hb": upright})
        else:
            app._orient_unseen.add("hb")
            app._turn_new_frames([BatchOrientResult(files[1], -turns % 4 if now[0] != now[1] else turns, (0, *now))])
        if look == "after the strip":
            _until_straight(app)
        else:
            app._apply_thumbnails({key: store.get_thumbnail(key)})

        assert app._config_for_batch_asset(files[1]).geometry.rotation == turns
        matches = app._thumbnail_matches(files[1], store.get_thumbnail_fingerprint(key))
        assert matches == (version is None)
        if by == "this one" or version is None or drawn == now:
            assert _same_picture(store.get_thumbnail(key), _scan_picture(turns, *now)), (drawn, now, upright)


@pytest.mark.parametrize("carried", [0, 1])
@pytest.mark.parametrize("look", ["earlier", "while it loads", "of the roll"])
def test_the_open_photos_older_strip_picture_is_turned_before_it_renders(app, tmp_path, look: str, carried: int) -> None:
    """Also when a Rotation is carried to it, which the older NegPy drew it with."""
    store = _strip_store(app, tmp_path)
    files = _add(app, "a", "b")
    app.session.select_file(0)
    if carried:
        save_sticky_rows(app.session.repo, ["geometry.rotation"])
        app.session.update_config(hand_rotated_config(app.state.config, carried), persist=True, render=False)
    key, drawn = asset_thumbnail_key(files[1]), app.session.config_for_asset(files[1])
    assert drawn.geometry.rotation == carried
    store.save_thumbnail(key, _scan_picture(carried), fingerprint=app.thumbnail_fingerprint_for(drawn).partition("@")[0])
    result = BatchOrientResult(files[1], (3 - carried) % 4, (carried, False, False))
    if look == "earlier":
        app.session.store_upright({"hb": 3})
    app._apply_thumbnails({key: store.get_thumbnail(key)}) if look == "of the roll" else None
    app.session.select_file(1)
    if look == "while it loads":
        app._on_first_look(result, 7)
        app._turn_first_look(7)
    elif look == "of the roll":
        app._turn_new_frames([result])
        _until_straight(app)
    assert app.state.config.geometry.rotation == 3 and app.session.repo.load_file_settings("hb") is None

    app._apply_thumbnails({key: store.get_thumbnail(key)})

    assert _same_picture(store.get_thumbnail(key), _scan_picture(3))
    assert app._thumbnail_matches(files[1], store.get_thumbnail_fingerprint(key))


def test_the_look_keeps_the_dot_of_a_picture_that_was_out_of_date(app, tmp_path) -> None:
    store = _strip_store(app, tmp_path)
    files = _add(app, "a", "b")
    app.session.select_file(0)
    key = asset_thumbnail_key(files[1])
    store.save_thumbnail(key, _scan_picture(), fingerprint="drawn-with-other-settings")
    app._apply_thumbnails({key: store.get_thumbnail(key)})
    app._turn_new_frames([BatchOrientResult(files[1], 1, AS_SCANNED)])
    assert _same_picture(store.get_thumbnail(key), _scan_picture(1))

    app.state.stale_thumbnails.clear()  # the next start
    app._seed_stale_thumbnails([files[1]])
    while app._stale_seed_pending:
        app._seed_stale_chunk()
    assert app.state.stale_thumbnails == {key}


def test_a_strip_picture_follows_an_edited_photo_whose_roll_closed_before_the_look(app, tmp_path) -> None:
    store = _strip_store(app, tmp_path)
    files = _add(app, "a", "b")
    app.session.select_file(0)
    asked, key = dict(files[1]), asset_thumbnail_key(files[1])
    _edit(app, files[1], exposure={"density": 1.2})
    store.save_thumbnail(key, _scan_picture(), fingerprint=app.thumbnail_fingerprint_for(app._config_for_batch_asset(files[1])))
    app.session.clear_files()
    app._turn_new_frames([BatchOrientResult(asked, 1, AS_SCANNED)])
    files = _add(app, "a", "b")
    app._apply_thumbnails({key: store.get_thumbnail(key)})
    assert _rotation(app, files[1]) == 1 and _same_picture(store.get_thumbnail(key), _scan_picture(1))


@pytest.mark.parametrize("crop", [False, True])
def test_only_an_orient_after_crop_that_turns_the_photo_dates_its_picture(app, model, crop: bool) -> None:
    files = _add(app, "a", "b")
    app.session.select_file(0)
    config = app._config_for_batch_asset(files[1])
    armed = replace(config, geometry=replace(config.geometry, autocrop_orient=True, crop_from_auto=crop))
    drawn = app.thumbnail_fingerprint_for(armed)
    model.here = False
    assert thumbnail_fingerprint_module.is_current(drawn, app.thumbnail_fingerprint_for(armed)) != crop


def test_a_strip_picture_that_orient_after_crop_turned_is_not_turned_again_at_the_next_start(app, tmp_path) -> None:
    store = _strip_store(app, tmp_path)
    save_sticky_rows(app.session.repo, ["geometry.crop_from_auto", "geometry.autocrop_orient"])
    files = _add(app, "a", "b")
    app.session.select_file(0)
    armed = GeometryConfig(crop_from_auto=True, autocrop_orient=True)
    app.session.update_config(replace(app.state.config, geometry=armed), persist=True, render=False)
    key, config = asset_thumbnail_key(files[1]), app._config_for_batch_asset(files[1])
    assert orients_on_arm(config.geometry) and app.session.repo.load_file_settings("hb") is None
    store.save_thumbnail(key, _scan_picture(1), fingerprint=app.thumbnail_fingerprint_for(config))

    app._turn_new_frames([BatchOrientResult(files[1], 1, AS_SCANNED)])
    app._apply_thumbnails({key: store.get_thumbnail(key)})

    assert _same_picture(store.get_thumbnail(key), _scan_picture(1))


@pytest.mark.parametrize("drawn", ["turned", "edited", "after the crop", "none", "joined", "current"])
def test_other_strip_pictures_of_a_turned_photo_stay(app, tmp_path, drawn: str) -> None:
    store = _strip_store(app, tmp_path)
    files = _add(app, "a", "b")
    app.session.select_file(0)
    app._turn_new_frames([BatchOrientResult(files[1], 1, AS_SCANNED)])
    key = asset_thumbnail_key(files[1])
    current = app.thumbnail_fingerprint_for(app._config_for_batch_asset(files[1])).partition("@")[0]
    marks = {"turned": "old@100", "edited": "old", "after the crop": "old@upright", "none": None, "joined": "old", "current": current}
    mark = marks[drawn]
    if drawn == "edited":
        _edit(app, files[1], exposure={"density": 1.5})
    if drawn == "joined":  # the print of its halves, each with its own turn
        app.diptych_pair = MagicMock(return_value=(WorkspaceConfig(),) * 2)
    store.save_thumbnail(key, _scan_picture(), fingerprint=mark)
    app._apply_thumbnails({key: store.get_thumbnail(key)})
    assert _same_picture(store.get_thumbnail(key), _scan_picture())
    assert store.get_thumbnail_fingerprint(key) == (f"{current}@100" if drawn == "current" else mark)


def test_a_strip_picture_drawn_without_the_model_is_turned_once_it_is_there(app, tmp_path, model) -> None:
    """Orient After Crop was on, but had no model to turn the photo with as it was drawn."""
    store = _strip_store(app, tmp_path)
    files = _add(app, "a", "b", "c")
    app.session.select_file(0)
    armed = {"crop_from_auto": True, "autocrop_orient": True}
    for f in files[1:]:
        _edit(app, f, geometry=armed)
    keys = [asset_thumbnail_key(f) for f in files[1:]]
    for key, f, here in zip(keys, files[1:], (False, True)):
        model.here = here
        store.save_thumbnail(key, _scan_picture(), fingerprint=app.thumbnail_fingerprint_for(app._config_for_batch_asset(f)))
    model.here = True
    app.state.stale_thumbnails.clear()

    app._turn_new_frames([BatchOrientResult(f, 3, AS_SCANNED) for f in files[1:]])

    unturned, turned = (store.get_thumbnail(key) for key in keys)
    assert _same_picture(unturned, _scan_picture(3)) and _same_picture(turned, _scan_picture())


def test_a_late_answer_for_the_open_photo_changes_nothing(app) -> None:
    """Auto Orient was pressed, or the roll's look landed, while the photo loaded."""
    files = _add(app, "a", "b")
    app.session.select_file(0)
    app._turn_new_frames([BatchOrientResult(files[0], 1, AS_SCANNED)])
    app._on_first_look(BatchOrientResult(files[0], 3, AS_SCANNED), 1)
    app._turn_first_look(1)
    assert app.state.config.geometry.rotation == 1 and files[0]["upright"] == 1


def test_a_turn_by_hand_while_the_photo_loads_can_be_undone(app) -> None:
    files = _add(app, "a")
    app.session.select_file(0)
    _rotate(app, 1)
    for unsure in (True, False):
        app._on_first_look(BatchOrientResult(files[0], 3, AS_SCANNED, unsure=unsure), 1)
        app._turn_first_look(1)
        assert app.state.config.geometry.rotation == 1 and not app.session.repo.load_upright_turns(["ha"])
    app.session.undo()
    assert app._waiting_frames() == {"ha"}


@pytest.mark.parametrize("back", [False, True])
def test_undo_of_a_turn_by_hand_starts_the_look(app, model, back: bool) -> None:
    app.background_normalization_requested.disconnect()
    files = _add(app, "a", "b", "c")
    app.state.active_roll_id = rolls.create_virtual_roll(app.session.repo, "R", [f["path"] for f in files])
    app.session.select_file(0)
    _rotate(app, 1)
    app._turn_new_frames([BatchOrientResult(f, 0, AS_SCANNED) for f in files[1:]])

    def settle() -> None:
        for _ in range(4):
            app._background_baseline_timer.stop()
            app._run_background_passes()
            if app._background_baseline is not None:
                app._on_background_baseline((-2.0,) * 3, (-0.2,) * 3, [])
            app.config_updated.emit()

    for index in (1, 0) if back else ():
        settle()
        app.session.select_file(index)
    settle()
    assert not app._background_baseline_timer.isActive()

    model.here = False
    app.session.undo()
    app.config_updated.emit()
    assert app._background_baseline_timer.isActive() != back  # opened for the first time, it is measured first
    model.here = True
    app.config_updated.emit()
    assert app._background_baseline_timer.isActive() and app._waiting_frames() == {"ha"}


def test_the_roll_average_looks_at_no_photo_turned_by_hand(app) -> None:
    app.background_normalization_requested.disconnect()
    asked: list = []
    app.background_normalization_requested.connect(asked.append)
    files = _add(app, "a", "b", "c")
    app.state.active_roll_id = rolls.create_virtual_roll(app.session.repo, "R", [f["path"] for f in files])
    app.session.select_file(0)
    _rotate(app, 1)
    app._run_background_passes()
    assert asked[0].orient == {"hb", "hc"}


def test_the_look_keeps_out_of_a_batch_and_goes_on_for_later_photos(app) -> None:
    files = _add(app, "a", "b")
    tasks = _looks(app)
    app._active_batch = "export"
    app._run_first_orient()
    assert not tasks
    app._active_batch = None
    app._run_first_orient()
    _add(app, "c")
    app._background_baseline_timer.stop()

    app._on_first_orient_finished([BatchOrientResult(f, 0, AS_SCANNED) for f in files[:2]])

    assert app._background_baseline_timer.isActive() and app._waiting_frames() == {"hc"}


def test_quitting_stops_the_look(app) -> None:
    _add(app, "a", "b")
    app._run_first_orient()
    token = app._first_orient_token
    app.first_orient_worker = MagicMock()
    app.cleanup()
    app.first_orient_worker.cancel.assert_called_once_with(token)


def test_a_swapped_photo_and_a_merge_keep_the_way_up_known_for_them(app) -> None:
    files = _add(app, "a", "b", "c")
    app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED) for f in files])
    app.load_file = MagicMock()
    app.session.replace_assets({2: {"name": "c.tif", "path": "/r/c.tif", "hash": "hc"}})
    assert _rotation(app, app.state.uploaded_files[2]) == 1

    # Someone turned these parts' merge before; the parts' own answer does not overwrite it.
    app.session.repo.save_upright_turns({"hm#hdr": 2})
    merge = {"name": "m", "path": "/r/a.tif", "hash": "hm#hdr", "hdr_paths": ("/r/b.tif",), "hdr_ratios": (1.0, 2.0), "process_mode": "C41"}
    app.session.apply_composite([0, 1], merge)
    assert _rotation(app, app.state.uploaded_files[0]) == 2


def test_undo_last_batch_leaves_a_later_turn_by_hand_its_mark(app) -> None:
    """Rotation pasted onto the roll, then one photo turned further."""
    files = _add(app, "a", "b")
    app.load_file = MagicMock()
    app.session.select_file(0)
    _rotate(app, 1, 1)
    app.session.asset_model.refresh()
    app.session.sync_selected_settings([r for r in all_rows() if r.id == "geometry.rotation"], scope="roll")
    app.state.selected_indices = [1]
    _rotate(app, 1)

    app.session.undo_last_batch()

    geometry = app.session.config_for_asset(files[1]).geometry
    assert (geometry.rotation, geometry.rotated_by_hand) == (3, True) and "hb" not in app._waiting_frames()


@pytest.mark.parametrize("refresh", [False, True])
def test_a_strip_picture_that_misses_an_edit_keeps_its_dot_or_is_drawn_again(app, tmp_path, refresh: bool) -> None:
    """The look turned the photo after a preset, whose new picture was still to come."""
    app.asset_store = store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    store.initialize()
    files = _add(app, "a", "b")
    app.session.select_file(0)
    key = asset_thumbnail_key(files[1])
    long = APP_CONFIG.thumbnail_size
    store.save_thumbnail(key, Image.new("RGB", (long, long // 2)), fingerprint=QUICK)
    app.session.set_auto_thumbnail_refresh(refresh)
    app.thumbnail_render_requested.disconnect()
    app.thumbnail_update_requested.disconnect()
    tasks: list = []
    app.thumbnail_render_requested.connect(tasks.append)
    with patch.object(controller_module, "available_system_memory_bytes", return_value=None):
        _edit(app, files[1], exposure={"density": 1.5})
        app.session.frames_edited_offscreen.emit(["hb"])
        app._turn_new_frames([BatchOrientResult(files[1], 1, AS_SCANNED)])
        assert app.state.stale_thumbnails == {key}
        if refresh:
            app._on_thumbnail_rendered(tasks[0].frames[0], np.zeros((4, 4, 3), np.float32))
            app._on_thumbnail_render_finished(1)
            assert [f.config.geometry.rotation for t in tasks for f in t.frames] == [0, 1]


def test_a_look_goes_before_the_drawing_of_new_photos(app) -> None:
    """Both use norm_thread, and a roll takes a while to draw."""
    _add(app, "a", "b")
    app._thumbnail_render_running = True
    order: list = []
    app.first_orient_requested.connect(lambda _task: order.append("look"))
    with patch.object(app.thumbnail_render_worker, "cancel", side_effect=lambda _generation: order.append("stop")):
        app._run_first_orient()
        app._run_first_orient()
    app._thumbnail_render_running = False
    assert order == ["stop", "look"]


def _first_previews(app, tmp_path, *names: str) -> tuple:
    """New photos in the strip with their first previews, automatic updates on, and the runs that draw them."""
    app.asset_store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    app.asset_store.initialize()
    files = _add(app, *names)
    app.session.select_file(0)
    app.session.set_auto_thumbnail_refresh(True)
    app.thumbnail_render_requested.disconnect()
    app.thumbnail_update_requested.disconnect()
    tasks: list = []
    app.thumbnail_render_requested.connect(tasks.append)
    quick = Image.new("RGB", (APP_CONFIG.thumbnail_size,) * 2)
    write_mark(quick, placed(AS_SCANNED))
    app._apply_thumbnails({asset_thumbnail_key(f): quick for f in files})
    return files, tasks


def test_new_photos_are_drawn_the_way_a_look_found(app, tmp_path) -> None:
    """The drawing had started when the look landed: it starts again, and draws each photo once."""
    files, tasks = _first_previews(app, tmp_path, "a", "b", "c")
    landed: list = []
    app.thumbnail_update_requested.connect(landed.append)
    buffer = np.zeros((4, 4, 3), np.float32)
    with patch.object(controller_module, "available_system_memory_bytes", return_value=None):
        app._refresh_dotted_thumbnails()
        app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED) for f in files])
        with patch.object(app.thumbnail_render_worker, "cancel") as cancel:
            app._on_thumbnail_rendered(tasks[0].frames[0], buffer)
        cancel.assert_called_once()
        app._on_thumbnail_render_cancelled()
        for frame in tasks[1].frames:
            app._on_thumbnail_rendered(frame, buffer)
        app._on_thumbnail_render_finished(2)

    assert [[(f.file_info["hash"], f.config.geometry.rotation) for f in t.frames] for t in tasks] == [
        [("hb", 0), ("hc", 0)],
        [("hb", 1), ("hc", 1)],
    ]
    assert [stands_as(u.fingerprint) for u in landed] == [(1, False, False)] * 2 and not app.state.stale_thumbnails


@pytest.mark.parametrize("stop", ["button", "preference"])
def test_a_look_does_not_restart_an_update_that_the_user_stopped(app, tmp_path, stop: str) -> None:
    files, tasks = _first_previews(app, tmp_path, "a", "b", "c")
    with patch.object(controller_module, "available_system_memory_bytes", return_value=None):
        app._refresh_dotted_thumbnails()
        app.cancel_thumbnail_refresh() if stop == "button" else app.session.set_auto_thumbnail_refresh(False)
        app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED) for f in files])
        app._on_thumbnail_render_cancelled()
    assert len(tasks) == 1 and not app.thumbnail_refresh_running


def test_a_drawn_picture_follows_a_mirror_that_carries_and_a_reset(app, tmp_path) -> None:
    app.asset_store = store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    store.initialize()
    files = _add(app, "a", "b")
    app.session.select_file(0)
    keys = [asset_thumbnail_key(f) for f in files]
    drawn = _scan_picture()
    for f, key in zip(files, keys):
        store.save_thumbnail(key, drawn, fingerprint=app.thumbnail_fingerprint_for(app._config_for_batch_asset(f)))
        app._on_rendered_thumbnail({key: drawn})
    shown = app.state.thumbnails[keys[0]]

    for flipped in (True, False):
        mirrored = replace(app.state.config, geometry=GeometryConfig(flip_horizontal=flipped))
        app.session.update_config(mirrored, persist=True, render=False)
        _until_straight(app)
        assert _same_picture(store.get_thumbnail(keys[1]), _scan_picture(0, flipped, False))
        image = app.state.thumbnails[keys[1]].pixmap(drawn.width, drawn.height).toImage()
        corners = [image.pixelColor(x, 9).lightness() for x in (9, drawn.width - 9)]
        assert (corners[0] < corners[1]) == flipped
        assert app._thumbnail_matches(files[1], store.get_thumbnail_fingerprint(keys[1])) and not app.state.stale_thumbnails
    assert app.state.thumbnails[keys[0]] is shown  # the open photo shows its own print


def test_an_outdated_picture_turned_with_its_edit_is_not_turned_by_a_guess(app, tmp_path) -> None:
    """Its mark says neither how it stands nor what it shows. The photo lost its edit since."""
    app.asset_store = store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    store.initialize()
    files = _add(app, "a")
    app.session.store_upright({"ha": 1})
    key = asset_thumbnail_key(files[0])
    long = APP_CONFIG.thumbnail_size
    store.save_thumbnail(key, Image.new("RGB", (long, long // 2)), fingerprint=OUT_OF_DATE)
    app._apply_thumbnails({key: store.get_thumbnail(key)})
    assert store.get_thumbnail(key).size == (long, long // 2) and store.get_thumbnail_fingerprint(key) == OUT_OF_DATE


def test_a_photo_that_waits_for_its_roll_is_listed_as_not_sure_after_a_restart(app) -> None:
    """Its first render saves measured values, so the next start takes it for an edited photo."""
    files = _add(app, "a")
    app.session.select_file(0)
    app._on_first_look(BatchOrientResult(files[0], 0, AS_SCANNED, unsure=True), 1)
    app._turn_first_look(1)
    app.session.update_config(app.state.config, persist=True, render=False, record_history=False)
    app.session.clear_files()

    assert _add(app, "a")[0]["upright"] is None


def test_the_look_goes_on_when_the_roll_average_ends_late(app) -> None:
    _add(app, "a", "b")
    app.background_normalization_requested.disconnect()
    app.state.active_roll_id = "roll-1"
    app._waits_for_auto_crop = MagicMock(return_value=False)
    app._run_background_passes()
    app._background_baseline_timer.stop()

    app.bg_norm_worker.cancelled.emit()

    assert app._background_baseline is None and app._background_baseline_timer.isActive()


@pytest.mark.parametrize("closes", [False, True])
def test_a_waiting_edit_for_the_roll_gets_its_look_under_another_hash(app, closes: bool) -> None:
    """The frames saved as a new roll take a copy of it. A deleted roll takes it along, and leaves the shared edit."""
    files = _add(app, "a", "b")
    roll = rolls.create_virtual_roll(app.session.repo, "R", [f["path"] for f in files])
    app.state.active_roll_id = roll
    app.load_file = MagicMock()
    app.session.select_file(1)
    _edit(app, files[1], exposure={"density": 1.5})
    app.request_fork_edit_for_roll()
    before = files[1]["hash"]

    if closes:
        app.delete_rolls([roll])
    else:
        app.create_roll_from_session("Copy")

    assert before != files[1]["hash"] in app._orient_unseen
    app._turn_new_frames([BatchOrientResult(files[1], 1, AS_SCANNED)])
    assert _rotation(app, files[1]) == 1


@pytest.mark.parametrize("back", [False, True])
def test_a_shared_edit_turns_with_the_rolls_own(app, back: bool) -> None:
    """Edit for This Roll while the photo waits, and Revert to Shared: neither edit stays on its side."""
    files = _add(app, "a", "b")
    app.state.active_roll_id = rolls.create_virtual_roll(app.session.repo, "R", [f["path"] for f in files])
    app.session.select_file(1)
    app.load_file = MagicMock()
    _edit(app, files[1], exposure={"density": 1.5})

    app.request_fork_edit_for_roll()
    if back:
        app.request_unfork_edit_for_roll()
    app._turn_new_frames([BatchOrientResult(files[1], 1, AS_SCANNED)])

    assert _rotation(app, files[1]) == 1
    assert app.session.repo.load_file_settings("hb").geometry.rotation == 1


def test_a_photo_that_gets_its_own_edit_for_the_roll_still_gets_its_look(app) -> None:
    files = _add(app, "a", "b")
    app.state.active_roll_id = rolls.create_virtual_roll(app.session.repo, "R", [f["path"] for f in files])
    app.session.select_file(1)
    app.load_file = MagicMock()

    app.request_fork_edit_for_roll()
    app._turn_new_frames([BatchOrientResult(files[1], 1, AS_SCANNED)])

    assert "#roll:" in files[1]["hash"] and _rotation(app, files[1]) == 1


def test_the_way_up_follows_a_photo_to_its_new_hash(app) -> None:
    """Another program rewrote the file, or a merge was written as a TIFF: Reset Settings still keeps it upright."""
    repo = app.session.repo
    for h in ("old", "part"):
        repo.save_upright_turns({h: 1})
        repo.save_file_settings(h, WorkspaceConfig(), file_path=f"/r/{h}.tif")

    repo.rehome_file_settings("old", "new", "/r/old.tif")
    assert repo.copy_file_edits("part", "merged", "/r/merged.tif", lambda c: c)

    assert repo.load_upright_turns(["old", "new", "part", "merged"]) == {"new": 1, "part": 1, "merged": 1}


def test_a_diptych_shows_each_half_the_way_half_frame_mode_did(app) -> None:
    """The half with no edit takes the settings of the other one, but not its turn."""
    halves = [{"name": f"a{n}", "path": "/r/a.tif", "hash": half_hash("ha", n), "half": n} for n in (1, 2)]
    app.session.add_files([], validated_info=halves)
    app._note_unseen_frames()
    app._turn_new_frames([BatchOrientResult(halves[0], 0, AS_SCANNED), BatchOrientResult(halves[1], 1, AS_SCANNED)])
    region = {"analysis_rect": (0.2, 0.3, 0.4, 0.8)}
    _edit(app, halves[0], exposure={"density": 1.5}, process=region, geometry={"flip_vertical": True, "crop_rect": (0.1, 0.2, 0.6, 0.7)})
    remember_split_scans(app.session.repo, ["ha"])

    first, second = app.diptych_pair({"name": "a", "path": "/r/a.tif", "hash": "ha"})

    assert first.geometry.rotation == 0 and second.geometry.rotation == 3  # 1, on its head by the mirror
    assert second.exposure.density == 1.5 and second.geometry.crop_rect == rotate_normalized_rect((0.1, 0.2, 0.6, 0.7), 1)
    assert second.process.analysis_rect == rotate_normalized_rect((0.2, 0.3, 0.4, 0.8), 1)


def test_a_reset_of_the_straighten_card_keeps_a_photo_upright(app) -> None:
    files = _add(app, "a")
    app.session.select_file(0)
    app._on_first_look(BatchOrientResult(files[0], 1, AS_SCANNED), 1)
    app._turn_first_look(1)
    config = app.state.config
    turned = replace(config, geometry=replace(config.geometry, rotation=2, fine_rotation=1.0, flip_vertical=True))
    app.session.update_config(turned, persist=True, render=False)

    _rotate(app, 1)
    ControlsPanel._reset_geometry_fields(SimpleNamespace(controller=app))

    assert app.state.config.geometry == replace(WorkspaceConfig().geometry, rotation=1)


def test_the_straighten_card_counts_only_a_turn_by_hand(app) -> None:
    files = _add(app, "a")
    app.session.select_file(0)
    panel = ControlsPanel(app)
    app._on_first_look(BatchOrientResult(files[0], 1, AS_SCANNED), 1)
    app._turn_first_look(1)

    with patch.object(panel.geometry_section, "set_modified") as counted:
        panel._sync_modified_dots()
        app.session.update_config(rotated_config(app.state.config, 1), persist=True, render=False)
        panel._sync_modified_dots()

    assert [int(c.args[0]) for c in counted.call_args_list] == [0, 1]


def test_undo_after_a_slider_held_during_the_look_keeps_the_photo_upright(app) -> None:
    files = _add(app, "a")
    session = app.session
    session.select_file(0)

    def drag(density: float, persist: bool) -> None:
        config = app.state.config
        session.update_config(replace(config, exposure=replace(config.exposure, density=density)), persist=persist, render=False)

    before = app.state.config.exposure.density
    drag(1.3, persist=False)
    app._on_first_look(BatchOrientResult(files[0], 1, AS_SCANNED), 7)
    app._turn_first_look(7)
    drag(1.4, persist=True)
    session.undo()

    assert app.state.config.geometry.rotation == 1 and app.state.config.exposure.density == before


def test_undo_after_a_brush_size_set_during_the_look_keeps_the_photo_upright(app) -> None:
    files = _add(app, "a")
    app.session.select_file(0)
    before = app.state.config.retouch.manual_dust_size

    app.session.preview_brush_size(before + 7)
    app._turn_new_frames([BatchOrientResult(files[0], 1, AS_SCANNED)])
    app.session.commit_brush_size()
    app.session.undo()

    assert app.state.config.geometry.rotation == 1 and app.state.config.retouch.manual_dust_size == before


@pytest.mark.parametrize(("flip", "stands", "on_screen"), [("flip_horizontal", 1, 3), ("flip_vertical", 3, 1)])
def test_mirroring_during_the_look_keeps_its_answers(app, flip: str, stands: int, on_screen: int) -> None:
    """The sky is on the right of the scan. The mirror carries to the frames with no edit: a sideways one moves
    the sky to the left. The stored rotation acts before the mirrors."""
    files = _add(app, "a", "b", "c")
    app.session.select_file(0)
    config = app.state.config
    mirrored = replace(config, geometry=replace(config.geometry, **{flip: True}))
    app.session.update_config(mirrored, persist=True, render=False)
    assert getattr(app.session.config_for_asset(files[1]).geometry, flip)
    app.rotate_thumbnails = MagicMock()

    app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED) for f in files])

    assert [_rotation(app, f) for f in files[1:]] == [stands] * 2 and app.state.config.geometry.rotation == stands
    assert [c.args[1] for c in app.rotate_thumbnails.call_args_list if len(c.args[0]) == 2] == [on_screen]
    assert app.session.repo.load_upright_turns(["ha", "hb", "hc"]) == {"ha": 1, "hb": 1, "hc": 1}


def test_mirroring_the_open_photo_while_it_loads_keeps_the_answer(app) -> None:
    files = _add(app, "a")
    app.session.select_file(0)
    config = app.state.config
    app.session.update_config(replace(config, geometry=replace(config.geometry, flip_vertical=True)), persist=True, render=False)

    app._on_first_look(BatchOrientResult(files[0], 1, AS_SCANNED), 7)
    app._turn_first_look(7)

    assert app.state.config.geometry.rotation == 3 and _rotation(app, files[0]) == 3


def test_an_export_before_the_look_ends_leaves_the_open_photos_turn_out(app) -> None:
    files = _add(app, "a", "b", "c")
    app.session.select_file(0)
    app._on_first_look(BatchOrientResult(files[0], 1, AS_SCANNED), 7)
    app._turn_first_look(7)

    assert [app._batch_params_for(f).geometry.rotation for f in files] == [1, 0, 0]


def test_undo_of_a_turn_by_orient_after_crop_leaves_no_turn_by_hand(app) -> None:
    files = _add(app, "a")
    app.session.select_file(0)
    app._store_crop_turns({"ha": 1})
    assert files[0]["upright"] == 1

    assert not turned_by_hand(app.state.config.geometry, files[0])
    assert turned_by_hand(replace(app.state.config.geometry, rotated_by_hand=True), files[0])
    # Without an answer, every turn is one by hand.
    assert turned_by_hand(GeometryConfig(rotation=2, flip_vertical=True), {"upright": None})


@pytest.mark.parametrize("found", [None, 0, 1])
@pytest.mark.parametrize("mirror", [None, True, False])
def test_the_straighten_badge_counts_only_a_photo_that_stands_another_way(app, found: int | None, mirror: bool | None) -> None:
    files = _add(app, "a")
    app.session.select_file(0)
    app._turn_new_frames([BatchOrientResult(files[0], found or 0, AS_SCANNED, unsure=found is None)])
    if mirror is not None:
        app.session.update_config(flipped_config(app.state.config, mirror), persist=True, render=False)
    panel = ControlsPanel(app)

    def badge() -> int:
        with patch.object(panel.geometry_section, "set_modified") as counted:
            panel._sync_modified_dots()
        return int(counted.call_args.args[0]) - (mirror is not None)

    counts = [badge()]
    for direction in (1, -1):
        _rotate(app, direction)
        counts.append(badge())
    assert counts == [0, 1, 0]


@pytest.mark.parametrize("horizontal", [False, True])
def test_an_export_of_unopened_photos_takes_the_open_ones_mirror(app, horizontal: bool) -> None:
    """Also when mirrors are not set to carry, and each photo still stands its own way."""
    save_sticky_rows(app.session.repo, [])
    files = _add(app, "a", "b", "c")
    app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED, unsure=f is files[2]) for f in files])
    app.session.select_file(0)
    app.session.update_config(flipped_config(app.state.config, horizontal), persist=True, render=False)
    mirrors = {"flip_horizontal": horizontal, "flip_vertical": not horizontal}

    stands = GeometryConfig(rotation=1 if horizontal else 3, **mirrors)
    assert app._batch_params_for(files[1]).geometry == stands
    # A metering region keeps to the part of the scan it lay on.
    region = (0.1, 0.2, 0.5, 0.9)
    app.state.config = replace(app.state.config, process=replace(app.state.config.process, analysis_rect=region))
    for f, turns in ((files[1], 0 if horizontal else 2), (files[2], 1)):  # the mirror put the open photo on its head
        assert app._batch_params_for(f).process.analysis_rect == pytest.approx(rotate_normalized_rect(region, turns))
    assert app._batch_params_for(files[2]).geometry == GeometryConfig(rotation=0, **mirrors)


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("plain_geometry", [{"crop_from_auto": True}, {"autocrop_orient": True}])
@pytest.mark.parametrize("how", ["rotate", "auto_orient", "first_look", "flip_vertical", "flip_horizontal"])
def test_a_thumbnail_turned_by_orient_after_crop_waits_for_its_next_render(
    app, tmp_path, how: str, plain_geometry: dict, refresh: bool
) -> None:
    """The strip already shows the photo upright, and its edit does not say so before it opens."""
    app.asset_store = store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    store.initialize()
    files = _add(app, "a", "b", "c")
    app._orient_unseen.clear()
    app.session.select_file(0)
    long = APP_CONFIG.thumbnail_size
    turned, plain = (asset_thumbnail_key(f) for f in files[1:])
    for f, key, geometry in ((files[1], turned, {"crop_from_auto": True, "autocrop_orient": True}), (files[2], plain, plain_geometry)):
        _edit(app, f, geometry=geometry)
        app.state.thumbnails[key] = QIcon(QPixmap(8, 6))
        drawn = app.thumbnail_fingerprint_for(app._config_for_batch_asset(f))
        store.save_thumbnail(key, Image.new("RGB", (long, long // 2)), fingerprint=drawn)
    app.state.stale_thumbnails.clear()
    app.session.set_auto_thumbnail_refresh(refresh)
    app.refresh_thumbnails_for = MagicMock()
    app._first_previews = {plain}  # left by a stop, and not asked for by a turn

    app.state.selected_indices = [1, 2]
    before = app.thumbnail_turn_snapshot()
    if how.startswith("flip"):
        horizontal = how == "flip_horizontal"
        app.flip_thumbnails(app.session.flip_selected_frames(horizontal), horizontal, before)
        # Side to side, the picture that is drawn next is the mirrored one.
        assert app.state.stale_thumbnails & {turned, plain} == (set() if horizontal else {turned})
        assert app._thumbnail_matches(files[1], store.get_thumbnail_fingerprint(turned)) == horizontal
        assert app.refresh_thumbnails_for.call_args_list == ([call(["hb"])] if refresh and not horizontal else [])
        return
    if how == "rotate":
        app.rotate_thumbnails(app.session.rotate_selected_frames(1), 1, before)
    else:
        app._write_orient_results([BatchOrientResult(f, 1, AS_SCANNED) for f in files[1:]], background=how == "first_look")

    assert [_rotation(app, f) for f in files] == [0, 1, 1]
    assert app.state.stale_thumbnails & {turned, plain} == {turned}
    assert app.refresh_thumbnails_for.call_args_list == ([call(["hb"])] if refresh else [])
    assert store.get_thumbnail(turned).size == (long, long // 2) and store.get_thumbnail(plain).size == (long // 2, long)
    assert app.state.thumbnails[turned].availableSizes()[0].width() == 8
    assert not app._thumbnail_matches(files[1], store.get_thumbnail_fingerprint(turned))  # so it stays stale after a restart
    assert app._thumbnail_matches(files[2], store.get_thumbnail_fingerprint(plain))


def test_a_cancelled_look_runs_again_and_a_failed_one_does_not(app) -> None:
    _add(app, "a", "b")
    tasks = _looks(app)
    app._run_background_passes()
    app._background_baseline_timer.stop()

    app.first_orient_worker.cancelled.emit()
    assert app._background_baseline_timer.isActive()
    app._background_baseline_timer.stop()
    app._run_background_passes()
    assert len(tasks) == 2

    app.first_orient_worker.error.emit("broken")
    assert not app._background_baseline_timer.isActive()
    _add(app, "c")
    app._run_first_orient()
    assert len(tasks) == 3


@pytest.mark.parametrize(("uprights", "stands", "waits"), [((1, 1), 1, False), ((1, 2), 0, True), ((None, None), 0, True)])
def test_a_merge_stands_the_way_its_parts_do_or_waits_for_a_look(app, uprights: tuple, stands: int, waits: bool) -> None:
    files = _add(app, "a", "b")
    app._turn_new_frames([BatchOrientResult(f, u or 0, AS_SCANNED, unsure=u is None) for f, u in zip(files, uprights)])
    merge = {"name": "m", "path": "/r/a.tif", "hash": "hm#hdr", "hdr_paths": ("/r/b.tif",), "hdr_ratios": (1.0, 2.0), "process_mode": "C41"}

    app.session.apply_composite([0, 1], merge)
    app._queue_first_look()

    assert app.state.config.geometry.rotation == stands
    assert app._orient_unseen == ({"hm#hdr"} if waits else set())
    assert app._background_baseline_timer.isActive()


def test_a_damaged_answer_is_asked_again(app) -> None:
    import sqlite3

    with sqlite3.connect(app.session.repo.edits_db_path) as conn:
        conn.execute("INSERT INTO upright_turns VALUES ('ha', 'x')")
    files = _add(app, "a", "b")

    assert app._orient_unseen == {"ha", "hb"}
    app._turn_new_frames([BatchOrientResult(files[0], 1, AS_SCANNED)])
    assert app.session.repo.load_upright_turns(["ha"]) == {"ha": 1}


def test_auto_orient_turns_the_frames_that_rotate_would(app) -> None:
    files = _add(app, "a", "b", "c")
    app.session.select_file(0)
    app.auto_orient_frame = MagicMock()
    app.request_batch_auto_orient = MagicMock()

    app.auto_orient_selection()
    app.auto_orient_frame.assert_called_once_with()
    app.request_batch_auto_orient.assert_not_called()

    app.state.selected_indices = [1, 2]
    app.auto_orient_selection()
    app.auto_orient_frame.assert_called_once_with()
    app.request_batch_auto_orient.assert_called_once_with(assets=files[1:])


def test_the_download_prompt_waits_for_the_tour(monkeypatch) -> None:
    from negpy.desktop.view import main_window

    asked = MagicMock()
    monkeypatch.setattr(main_window, "OrientDownloadDialog", asked)
    monkeypatch.setattr(main_window.QTimer, "singleShot", lambda _ms, run: run())
    window = _window(tour=True)
    window._offer_orient_model = lambda then: MainWindow._offer_orient_model(window, then)

    window._offer_orient_model(None)
    asked.assert_not_called()

    window.tutorial_overlay.isVisible = lambda: False
    MainWindow._on_tutorial_finished(window, True)
    MainWindow._on_tutorial_finished(window, True)  # the tour can be run again: it asks no second time
    asked.assert_called_once()


@pytest.mark.parametrize("looked", [True, False])
def test_an_export_after_orient_after_crop_looks_at_each_photo(app, looked: bool) -> None:
    """The open photo's crop, turn and "already oriented" mark are its own."""
    app.session.set_auto_orient_new(looked)
    files = _add(app, "a", "b")
    if looked:
        app._turn_new_frames([BatchOrientResult(f, 0, AS_SCANNED, unsure=True) for f in files])
    app.session.select_file(0)
    geometry = replace(app.state.config.geometry, crop_from_auto=True, autocrop_orient=True, autocrop_oriented=True, rotation=1)
    geometry = replace(geometry, crop_rect=(0.1, 0.1, 0.9, 0.9))
    geometry = replace(geometry, crop_detect_key=autocrop_detection_key(geometry))
    app.session.update_config(replace(app.state.config, geometry=geometry), persist=True, render=False)

    exported = app._batch_params_for(files[1]).geometry

    assert exported.rotation == 0 and exported.crop_rect is None and orients_on_arm(exported)
    assert app._batch_params_for(files[0]).geometry == geometry


TRIPLET = {"name": "a (RGB)", "path": "/r/a.tif", "hash": "ha", "green_path": "/r/b.tif", "blue_path": "/r/c.tif"}


@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("by_mode", [False, True])
def test_a_trichrome_of_exposures_it_was_not_sure_about_gets_one_look(app, opened: bool, by_mode: bool) -> None:
    """It keeps the hash of its red exposure, and with that the answer about it. Its first render saved that one's levels."""
    files = _add(app, "a", "b", "c", "d")
    app._turn_new_frames([BatchOrientResult(f, 0, AS_SCANNED, unsure=True) for f in files])
    if opened:
        app.session.repo.save_file_settings("ha", app.session.config_for_asset(files[0]), file_path="/r/a.tif")

    if by_mode:  # Trichrome Mode loads the folder again
        app._replace_after_discovery = True
        app.load_file = MagicMock()
        app._on_discovery_finished([dict(TRIPLET)])
    else:
        app.session.apply_composite([0, 1, 2], dict(TRIPLET))
        app._queue_first_look()
    assert app._orient_unseen == {"ha"}

    app._turn_new_frames([BatchOrientResult(app.state.uploaded_files[0], 0, AS_SCANNED, unsure=True)])
    app._note_unseen_frames()
    assert not app._orient_unseen


@pytest.mark.parametrize("background", [True, False])
def test_a_run_by_button_frees_its_previews(background: bool) -> None:
    """The background run reads the previews of the open roll, which stay."""
    service = SimpleNamespace(_cache=MagicMock())
    BatchOrientWorker(preview_service=service).process(BatchOrientTask([], "Adobe RGB", generation=1, background=background))
    assert service._cache.clear.called is not background


def _metered(config: WorkspaceConfig) -> WorkspaceConfig:
    """*config* after its first render: a metered box, and the levels read inside it."""
    key = meter_detection_key(config.geometry, (80, 120, 3))
    levels = {"local_floors": (-1.9, -2.0, -2.2), "local_ceils": (-0.3, -0.5, -0.7)}
    return replace(config, process=replace(config.process, meter_rect=(0.1, 0.2, 0.8, 0.9), meter_key=key, **levels))


def test_auto_orient_keeps_the_levels_as_rotate_does(app) -> None:
    _add(app, "a")
    app.session.select_file(0)
    app.state.preview_raw = np.zeros((80, 120, 3), np.float32)
    config = app.state.config = _metered(app.state.config)
    with (
        patch("negpy.desktop.controller.orient_prediction_for_linear", return_value=OrientPrediction(1, 0.9, 0.8)),
        patch("negpy.desktop.controller.QApplication"),
    ):
        app.auto_orient_frame()

    assert app.state.config.process == rotated_config(config, 1).process
    assert app.state.config.process.meter_rect != config.process.meter_rect
    assert app.state.config.process.local_floors == config.process.local_floors
    assert not app._orient_unseen  # the button was this photo's look


def test_a_photo_turned_back_by_hand_is_not_turned_again(app) -> None:
    files = _add(app, "a", "b")
    app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED) for f in files])
    app.session.select_file(0)
    toolbar = SimpleNamespace(session=app.session, controller=MagicMock())
    toolbar.controller.thumbnail_turn_snapshot.return_value = {}
    app.state.selected_indices = [0, 1]

    ActionToolbar.rotate(toolbar, -1)

    for f in files:
        geometry = app.session.config_for_asset(f).geometry
        assert geometry.rotation == 0
        assert not orients_on_arm(replace(geometry, autocrop_orient=True))


def test_the_way_up_of_a_copied_photo_is_not_ticked_for_others(app) -> None:
    """Rotation is ticked only when a hand set it. The found way up belongs to the one photo."""
    files = _add(app, "a", "b")
    app._turn_new_frames([BatchOrientResult(files[0], 1, AS_SCANNED), BatchOrientResult(files[1], 3, AS_SCANNED)])
    app.session.select_file(0)
    dialogs = []

    def ticked(dialog) -> bool:
        dialogs.append(dialog)
        return QDialog.DialogCode.Rejected

    straighten = [r for r in all_rows() if r.section == "geometry" and "rotation" in r.id]
    with patch.object(GranularSettingsDialog, "exec", ticked):
        for by_hand in (False, True):
            if by_hand:
                app.session.update_config(hand_rotated_config(app.state.config, 1), persist=True, render=False)
            dialogs.clear()
            app.session.copy_settings()
            open_paste_dialog(None, app)
            app.session.copy_card_settings(straighten)
            open_paste_dialog(None, app)
            open_apply_dialog(None, app.session, rows=straighten)
            assert ["geometry.rotation" in [r.id for r in d.selected()] for d in dialogs] == [by_hand] * 3

    app.state.selected_indices = [1]  # one other photo, copied without opening it
    app.session.copy_settings()
    assert app.state.clipboard_rotation_found and app.state.clipboard.geometry.rotation == 3


def test_a_mirror_that_came_along_is_no_turn_by_hand(app) -> None:
    """Upright under a top-bottom mirror is another rotation."""
    files = _add(app, "a", "b", "c")
    config = app.session.config_for_asset(files[0])
    app.session.repo.save_global_setting(STICKY_CONFIG_KEY, {**config.to_dict(), "flip_vertical": True})
    app._turn_new_frames([BatchOrientResult(f, turns, (0, False, True)) for f, turns in zip(files, (1, 3, 2))])
    app.session.select_file(0)
    assert app.state.config.geometry.flip_vertical and app.state.config.geometry.rotation == 3

    panel = ControlsPanel(app)
    with patch.object(panel.geometry_section, "set_modified") as counted:
        panel._sync_modified_dots()
    assert int(counted.call_args.args[0]) == 1  # the mirror alone
    app.session.copy_settings()
    assert app.state.clipboard_rotation_found


def _place(app, source: dict, target: WorkspaceConfig, *row_ids: str) -> GeometryConfig:
    config = replace(WorkspaceConfig(), geometry=GeometryConfig(**source))
    return apply_selected_fields(config, target, [r for r in all_rows() if r.id in row_ids]).geometry


def test_a_crop_or_tilt_applied_to_a_photo_that_stands_another_way_lands_on_the_same_part_of_the_scan(app) -> None:
    rect = (0.05, 0.1, 0.8, 0.9)
    crop = {"crop_rect": rect, "converge_v": 3.0, "fine_rotation": 1.5}
    turned = rotated_config(WorkspaceConfig(), 1)
    ids = ("geometry.crop_rect", "geometry.converge_v", "geometry.fine_rotation")

    expected = rotated_config(replace(WorkspaceConfig(), geometry=GeometryConfig(**crop)), 1).geometry
    assert _place(app, crop, turned, *ids) == expected
    assert expected.crop_rect == rotate_normalized_rect(rect, 1) and expected.converge_h != 0.0

    # The same way up, or with Rotation applied too: the values as they are.
    assert _place(app, crop, WorkspaceConfig(), *ids) == GeometryConfig(**crop)
    with_rotation = _place(app, crop, turned, "geometry.rotation", *ids)
    assert with_rotation == GeometryConfig(**crop, rotated_by_hand=True)

    # A mirror applied along with it: the target stands that way first.
    assert (
        _place(app, {**crop, "flip_horizontal": True}, turned, "geometry.flip_horizontal", *ids)
        == rotated_config(replace(WorkspaceConfig(), geometry=GeometryConfig(**crop, flip_horizontal=True)), -1).geometry
    )

    # Tilt alone becomes Swing, and keeps the target's own value on the other axis.
    own = rotated_config(replace(WorkspaceConfig(), geometry=GeometryConfig(converge_h=-2.0)), 1)
    assert _place(app, crop, own, "geometry.converge_v") == replace(
        rotated_config(replace(WorkspaceConfig(), geometry=GeometryConfig(converge_h=-2.0, converge_v=3.0)), 1).geometry
    )


@pytest.mark.parametrize("which", ["neither", "source", "target"])
def test_an_auto_crop_applied_to_a_turned_photo_is_found(app, which: str) -> None:
    """Its key goes with it, so the next render does not look for the crop again. When a hand turned
    either photo, it does, as before Auto Orient."""
    source = GeometryConfig(crop_rect=(0.1, 0.2, 0.7, 0.8), crop_from_auto=True)
    source = replace(source, crop_detect_key=autocrop_detection_key(source))
    config = replace(WorkspaceConfig(), geometry=source)
    turned = hand_rotated_config if which != "neither" else rotated_config
    if which == "source":
        placed = _place(app, vars(turned(config, 1).geometry), WorkspaceConfig(), "geometry.crop_rect")
    else:
        placed = _place(app, vars(source), turned(WorkspaceConfig(), 1), "geometry.crop_rect")
    assert placed.crop_from_auto and (placed.crop_detect_key == autocrop_detection_key(placed)) == (which == "neither")


def test_a_turn_makes_no_outdated_crop_fit(app) -> None:
    """A carried auto crop from a frame that stood on its side: its key names the rotation this frame turns to."""
    geometry = GeometryConfig(
        crop_rect=(0.1, 0.2, 0.7, 0.8), crop_from_auto=True, crop_detect_key=autocrop_detection_key(GeometryConfig(rotation=1))
    )
    config = replace(WorkspaceConfig(), geometry=geometry)
    alone = parse_launch_args(["--render", "--auto-orient", "scan.tif"]).recipe
    for turned in (
        resolve_asset_upright(config, {"upright": 1}).geometry,
        hand_rotated_config(config, 1).geometry,
        render_config(config, alone, lambda: None, orient=lambda _c: 1).geometry,
    ):
        assert turned.crop_detect_key != autocrop_detection_key(turned)


def test_an_export_after_a_turn_or_a_crop_by_hand_gives_other_photos_neither_wrong(app) -> None:
    """Orient After Crop turned the open photo, which then got a turn or a crop of its own."""
    app.session.set_auto_orient_new(False)
    files = _add(app, "a", "b")
    app.session.select_file(0)
    geometry = replace(app.state.config.geometry, crop_from_auto=True, autocrop_orient=True, autocrop_oriented=True, rotation=1)
    geometry = replace(geometry, crop_rect=(0.1, 0.1, 0.9, 0.9), crop_detect_key=autocrop_detection_key(geometry))
    app.session.update_config(replace(app.state.config, geometry=geometry), persist=True, render=False)

    _rotate(app, 1)
    assert orients_on_arm(app._batch_params_for(files[1]).geometry)

    drawn = replace(app.state.config.geometry, crop_rect=(0.2, 0.3, 0.7, 0.7), crop_from_auto=False)
    app.session.update_config(replace(app.state.config, geometry=drawn), persist=True, render=False)
    exported = app._batch_params_for(files[1]).geometry
    assert exported.rotation == 0 and not exported.crop_from_auto
    assert exported.crop_rect == pytest.approx(rotate_normalized_rect((0.2, 0.3, 0.7, 0.7), -drawn.rotation))


@pytest.mark.parametrize("trash", [False, True])
def test_a_merge_written_as_a_tiff_during_its_look_stands_the_same_way(app, tmp_path, trash: bool) -> None:
    app.session.add_files([], validated_info=[{**TRIPLET, "process_mode": "C41"}])
    app._note_unseen_frames()
    app.load_file = MagicMock()
    out = tmp_path / "m.tif"
    out.write_bytes(b"x")
    asset = dict(app.state.uploaded_files[0])  # what the merge began with
    app._turn_new_frames([BatchOrientResult(asset, 1, AS_SCANNED)])

    app._frame_merge_trash = trash
    app._active_batch = "frame_merge"
    with patch.object(app, "_already_merged_to", return_value=None), patch.object(controller_module, "move_to_trash", return_value=""):
        app._on_frame_merge_finished([SimpleNamespace(error="", asset=asset, kind="rgb", new_hash="hm", out_path=str(out))], False)

    assert _rotation(app, next(f for f in app.state.uploaded_files if f["hash"] == "hm")) == 1


@pytest.mark.parametrize("trash", [False, True])
def test_a_merge_written_as_a_tiff_before_its_look_gets_it_there(app, tmp_path, trash: bool) -> None:
    app.session.add_files([], validated_info=[{**TRIPLET, "process_mode": "C41"}])
    app._note_unseen_frames()
    out = tmp_path / "m.tif"
    out.write_bytes(b"x")
    app.load_file = MagicMock()
    app._frame_merge_trash = trash
    app._active_batch = "frame_merge"
    asset = app.state.uploaded_files[0]
    with patch.object(app, "_already_merged_to", return_value=None), patch.object(controller_module, "move_to_trash", return_value=""):
        app._on_frame_merge_finished([SimpleNamespace(error="", asset=asset, kind="rgb", new_hash="hm", out_path=str(out))], False)
    assert app._background_baseline_timer.isActive()

    merged = next(f for f in app.state.uploaded_files if f["hash"] == "hm")
    app._turn_new_frames([BatchOrientResult(merged, 1, AS_SCANNED)])
    app.session.clear_files()  # the next start
    app.session.add_files([], validated_info=[{"name": "m.tif", "path": str(out), "hash": "hm"}])
    assert _rotation(app, app.state.uploaded_files[0]) == 1


def test_rotate_is_named_rotation_in_the_history() -> None:
    base = WorkspaceConfig()
    assert history_step_label(base, hand_rotated_config(base, 1)) == ("Straighten", "Rotation")


def test_a_damaged_undo_step_does_not_stop_the_others(app) -> None:
    import sqlite3

    files = _add(app, "a", "b")
    _edit(app, files[0], exposure={"density": 1.5})
    with sqlite3.connect(app.session.repo.edits_db_path) as conn:
        conn.execute("UPDATE edit_history SET settings_json = '{broken' WHERE file_hash = 'ha' AND step_index = 0")

    app._turn_new_frames([BatchOrientResult(f, 1, AS_SCANNED) for f in files])

    assert [_rotation(app, f) for f in files] == [1, 1]


def test_reset_everything_forgets_what_auto_orient_found(app) -> None:
    app.session.repo.save_upright_turns({"ha": 1})
    app.session.repo.reset_everything()
    assert app.session.repo.load_upright_turns(["ha"]) == {}


def test_only_one_background_look_runs_and_a_batch_or_the_preference_ends_it(app) -> None:
    _add(app, "a", "b")
    tasks = _looks(app)
    app.first_orient_worker = MagicMock()
    app._run_first_orient()
    app._run_first_orient()
    assert len(tasks) == 1

    token = app._begin_batch("autocrop", "x", True)
    app.first_orient_worker.cancel.assert_called_once_with(tasks[0].generation)
    app._end_batch("autocrop", token)
    app.session.set_auto_orient_new(False)
    assert app.first_orient_worker.cancel.call_count == 2 and not app._orient_unseen


def test_a_diptych_gets_no_look_as_one_photo_until_it_is_unsplit(app) -> None:
    """Each half stands its own way."""
    repo = app.session.repo
    remember_split_scans(repo, {"ha"})
    for n in (1, 2):
        repo.save_file_settings(half_hash("ha", n), WorkspaceConfig(), file_path="/r/a.tif")
    app.session.add_files([], validated_info=[{"name": "a.tif", "path": "/r/a.tif", "hash": "ha", "diptych": True}])
    app._note_unseen_frames()
    assert not app._orient_unseen
    app.load_file = MagicMock()
    app.session.select_file(0)

    app.request_undiptych()

    assert app._first_look_input() is not None


def test_an_answer_for_a_photo_that_has_one_changes_nothing(app) -> None:
    files = _add(app, "a", "b")
    app._turn_new_frames([BatchOrientResult(files[0], 1, AS_SCANNED)])
    app._turn_new_frames([BatchOrientResult(files[0], 3, AS_SCANNED), BatchOrientResult(files[1], 3, AS_SCANNED)])
    assert [_rotation(app, f) for f in files] == [1, 3]


def test_the_open_photo_is_read_as_the_film_just_detected() -> None:
    worker = PreviewLoadWorker(MagicMock())
    frame = BatchOrientInput({"name": "a", "hash": "ha"}, WorkspaceConfig())
    task = PreviewLoadTask(file_path="a", workspace_color_space="Adobe RGB", use_camera_wb=False, orient=frame)
    with patch.object(render_module, "_predict_upright", return_value=None) as predict:
        worker._orient(task, np.zeros((4, 4, 3), np.float32), {}, ProcessMode.E6.value)
    assert predict.call_args.args[0].config.process.process_mode == ProcessMode.E6


def test_a_cancel_after_the_last_photo_still_counts(model) -> None:
    worker = BatchOrientWorker(preview_service=MagicMock())
    ended: list = []
    worker.finished.connect(lambda _r: ended.append("finished"))
    worker.cancelled.connect(lambda: ended.append("cancelled"))

    def smooth(predictions, **_kw):
        worker.cancel(1)
        return predictions

    with patch.object(render_module, "smooth_roll", side_effect=smooth):
        worker.process(BatchOrientTask([], "Adobe RGB", generation=1))
    assert ended == ["cancelled"]


@pytest.mark.parametrize("turns", [1, 3])
def test_a_contact_sheet_strip_shows_a_photo_orient_after_crop_turns_as_it_lies_on_the_film(tmp_path, turns: int) -> None:
    """The same as once that turn is in the photo's edit."""
    path = str(tmp_path / "a.tif")
    tifffile.imwrite(path, (np.random.default_rng(0).random((200, 300, 3)) * 60000).astype(np.uint16), photometric="rgb")
    geometry = GeometryConfig(crop_from_auto=True, autocrop_orient=True)
    armed = replace(WorkspaceConfig(), geometry=geometry)
    worker = ExportWorker()
    laid: list = []

    def compose(_plan, _page, _tiles, turned, *_args, **_kwargs):
        laid.append(turned)
        return np.zeros((8, 8, 3), np.uint8)

    with (
        patch.object(image_processor, "resolve_autocrop_rect", return_value=(0.0, 0.0, 1.0, 1.0)),
        patch.object(image_processor, "orient_turns_for_linear", return_value=turns),
        patch.object(ContactSheetService, "render_sheet", side_effect=compose),
    ):
        for config in (armed, rotated_config(replace(armed, geometry=replace(geometry, autocrop_oriented=True)), turns)):
            frame = SheetFrame({"path": path, "name": "a.tif", "hash": "ha"}, config, FrameFacts(scan_size=(300, 200)))
            settings = ContactSheetSettings(dpi=150)
            worker.run_contact_sheet(
                ContactSheetJob((frame,), SheetFormat.FULL_FRAME, "6×6", settings, SheetLook(), str(tmp_path), gpu_enabled=False)
            )
    assert laid == [[-turns % 4]] * 2


@pytest.mark.parametrize("looked", [False, True])
def test_a_turn_by_orient_after_crop_is_no_turn_by_hand(app, looked: bool) -> None:
    """The photo opens that way from now on, and other photos do not get its turn."""
    app.session.set_auto_orient_new(looked)
    files = _add(app, "a", "b")
    app.session.select_file(0)
    config = replace(app.state.config, geometry=replace(app.state.config.geometry, autocrop_orient=True))
    app.session.update_config(with_auto_crop(config, True), persist=True, render=False)
    with (
        patch.object(image_processor, "resolve_autocrop_rect", return_value=(0.1, 0.2, 0.9, 0.8)),
        patch.object(image_processor, "orient_turns_for_linear", return_value=1),
    ):
        _settings, armed = image_processor._resolve_armed_autocrop(np.zeros((60, 80, 3), np.float32), app.state.config)
    app._freeze_resolved_auto_crop({"autocrop_resolved": armed})

    assert app.state.config.geometry.rotation == 1 and files[0]["upright"] == 1 and "ha" not in app._orient_unseen
    app.session.copy_settings()
    assert app.state.clipboard_rotation_found
    ControlsPanel._reset_geometry_fields(SimpleNamespace(controller=app))
    assert app.state.config.geometry.rotation == 1


def test_a_look_leaves_the_proof_view_open_and_prints_its_cells_again(app) -> None:
    files = _add(app, "a")
    app.session.select_file(0)
    app.rerender_active_view = MagicMock(side_effect=app.request_render)
    app.proof_requested.disconnect()
    printed: list = []
    app.proof_requested.connect(printed.append)
    app.state.preview_raw = np.zeros((4, 6, 3), np.float32)
    app.toggle_proof(ProofKind.TONE)
    proof = app.state.proof
    for exposure in printed[0].exposures:
        app.on_proof_frame(printed[0].request, exposure, "a frame")

    app._turn_new_frames([BatchOrientResult(files[0], 1, AS_SCANNED)])

    assert app.state.proof is proof and not proof.frames
    assert [(t.config.geometry.rotation, t.exposures) for t in printed] == [(0, printed[0].exposures), (1, printed[0].exposures)]
    app._write_orient_results([BatchOrientResult(files[0], 1, (1, False, False))])  # Auto Orient closes it, as Rotate does
    assert app.state.proof is None and app.state.config.geometry.rotation == 2


@pytest.mark.parametrize("leave", ["undo", "cancel_proof", "keep_proof"])
def test_a_photo_that_turns_in_the_proof_view_stays_upright(app, leave: str) -> None:
    files = _add(app, "a")
    app.session.select_file(0)
    before = app.state.config.exposure
    app.state.proof = ProofSession(ProofKind.TONE, picks=[(before, None)])
    picked = replace(before, density=before.density + 0.5)
    app.session.update_config(replace(app.state.config, exposure=picked), persist=False, render=False)

    app._turn_new_frames([BatchOrientResult(files[0], 1, AS_SCANNED)])
    assert app.state.config.geometry.rotation == 1 and app.state.config.exposure == picked
    getattr(app, leave)()

    assert app.state.config.geometry.rotation == 1
    assert app.state.config.exposure == (picked if leave == "keep_proof" else before)


@pytest.mark.parametrize("kind", ["plain", "rgb", "hdr", "stitch"])
def test_each_kind_of_photo_is_looked_at_while_it_loads(kind: str) -> None:
    service = MagicMock()
    decoded = (np.zeros((8, 8, 3), np.float32), (8, 8), {})
    for load in ("load_linear_preview", "load_linear_preview_rgb", "load_linear_preview_hdr", "load_linear_preview_stitch"):
        getattr(service, load).return_value = decoded
    worker = PreviewLoadWorker(service)
    looks: list = []
    worker.oriented.connect(lambda result, _generation: looks.append(result.turns_ccw))
    frame = BatchOrientInput({"name": "a", "hash": "ha"}, WorkspaceConfig())
    task = PreviewLoadTask(file_path="a", workspace_color_space="Adobe RGB", use_camera_wb=False, use_splash=False, orient=frame)
    with (
        patch.object(render_module, "stitch_active", return_value=kind == "stitch"),
        patch.object(render_module, "hdr_active", return_value=kind == "hdr"),
        patch.object(render_module, "is_rgb_triplet", return_value=kind == "rgb"),
        patch.object(render_module, "_predict_upright", return_value=OrientPrediction(1, 0.95, 0.9)),
    ):
        worker.process(task)
    assert looks == [1]


@pytest.mark.parametrize("roll_choice", [True, False])
def test_a_new_roll_has_its_own_auto_orient(app, roll_choice: bool) -> None:
    from dataclasses import asdict

    from negpy.desktop.new_roll import NewRollPlan, NewRollSettings

    repo = app.session.repo
    app.session.set_auto_orient_new(not roll_choice)
    roll_id = rolls.recognize_folder(repo, "/r")
    rolls.start_roll(repo, roll_id, asdict(NewRollPlan(NewRollSettings(auto_orient=roll_choice))), {}, {})
    app.state.active_roll_id = roll_id
    _add(app, "a")
    assert app._orient_unseen == ({"ha"} if roll_choice else set())

    now = NewRollPlan(NewRollSettings(auto_orient=not roll_choice))
    app.update_started_roll(roll_id, now)
    assert app._orient_unseen == (set() if roll_choice else {"ha"})


def test_a_closed_frame_of_another_roll_waits_on_when_a_roll_changes_its_choice(app) -> None:
    from dataclasses import asdict

    from negpy.desktop.new_roll import NewRollPlan, NewRollSettings

    roll_id = rolls.recognize_folder(app.session.repo, "/r")
    rolls.start_roll(app.session.repo, roll_id, asdict(NewRollPlan(NewRollSettings())), {}, {})
    app.state.active_roll_id = roll_id
    _add(app, "a")
    app._orient_unseen.add("hclosed")
    app.update_started_roll(roll_id, NewRollPlan(NewRollSettings(auto_orient=False)))
    assert app._orient_unseen == {"hclosed"}
