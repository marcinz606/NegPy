"""The new album's film and scanning setup: the choices it asks for, and the
ones every frame of that album then follows.
"""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace

import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.services.assets import rolls
from tests.conftest import FakeRepo


@pytest.fixture
def repo():
    with tempfile.TemporaryDirectory() as tmp:
        yield FakeRepo(), tmp


def _roll(repo, tmp, name: str = "Roll A") -> str:
    folder = os.path.join(tmp, name)
    os.makedirs(folder, exist_ok=True)
    return rolls.recognize_folder(repo, folder, name)


def _dialog(qapp):
    from negpy.desktop.view.albums.create_dialog import CreateAlbumDialog

    return CreateAlbumDialog(library=None)


def test_the_new_album_asks_for_the_film_type_and_the_rig(qapp) -> None:
    """The dialog opens on a color negative scanned by a camera under white light."""
    dialog = _dialog(qapp)
    try:
        assert dialog.process_mode() == "Color Negative"
        assert dialog.scan_setup() == ("camera", "white")
    finally:
        dialog.deleteLater()


def test_the_film_type_travels_with_the_album(qapp) -> None:
    """The chosen film type is a roll default, so every frame of the album follows it."""
    dialog = _dialog(qapp)
    try:
        dialog.mode_btn.setCurrentIndex(1)

        assert dialog.album_metadata()["process_mode"] == "B&W Negative"
    finally:
        dialog.deleteLater()


def test_the_rig_decides_the_decode_of_every_frame(qapp) -> None:
    """A camera under narrowband light decodes neutral, so the album's frames take
    the linear decode."""
    dialog = _dialog(qapp)
    try:
        dialog.light_btn.setCurrentIndex(dialog.light_btn.findData("narrowband"))

        assert dialog.album_metadata()["linear_raw"] is True
    finally:
        dialog.deleteLater()


def test_a_black_and_white_negative_hides_the_light(qapp) -> None:
    """A B&W negative prints the same under either light, so the choice hides."""
    dialog = _dialog(qapp)
    try:
        dialog.mode_btn.setCurrentIndex(1)

        assert dialog.process_mode() == "B&W Negative"
        assert not dialog.light_btn.isVisible()
    finally:
        dialog.deleteLater()


def test_an_album_keeps_its_own_rig(repo) -> None:
    """The rig the album was scanned on is the album's own, not the app's."""
    store, tmp = repo
    roll_id = _roll(store, tmp)

    assert rolls.roll_scan_setup(store, roll_id) is None

    rolls.set_roll_scan_setup(store, roll_id, "scanner", "narrowband")

    assert rolls.roll_scan_setup(store, roll_id) == ("scanner", "narrowband")


def test_resetting_the_album_drops_its_rig(repo) -> None:
    """A reset takes the rig with it, so the album follows the app's setup again."""
    store, tmp = repo
    roll_id = _roll(store, tmp)
    rolls.set_roll_scan_setup(store, roll_id, "scanner", "narrowband")

    dropped = rolls.reset_roll_settings(store, roll_id)

    assert "scan_setup" in dropped
    assert rolls.roll_scan_setup(store, roll_id) is None


def test_the_album_rig_leads_the_app_setup(repo) -> None:
    """An album that names its own rig shows that one in the Setup card."""
    from negpy.desktop.view.sidebar.scan_setup import resolved_rig

    store, tmp = repo
    roll_id = _roll(store, tmp)
    rolls.set_roll_scan_setup(store, roll_id, "scanner", "narrowband")
    store.save_global_setting("scan_setup", {"capture": "camera", "light": "white"})
    state = SimpleNamespace(active_roll_id=roll_id, current_file_hash=None)

    assert resolved_rig(store, state) == ("scanner", "narrowband")


def test_the_setup_card_shows_the_album_rig(repo, qapp) -> None:
    """The Setup card shows the album's own rig, so a narrowband album does not
    read as white light while it is open."""
    from negpy.desktop.view.sidebar.scan_setup import ScanSetupSidebar

    store, tmp = repo
    roll_id = _roll(store, tmp)
    rolls.set_roll_scan_setup(store, roll_id, "camera", "narrowband")
    store.save_global_setting("scan_setup", {"capture": "camera", "light": "white"})

    controller = SimpleNamespace(
        session=SimpleNamespace(repo=store),
        state=SimpleNamespace(active_roll_id=roll_id, current_file_hash=None, config=WorkspaceConfig()),
    )
    card = ScanSetupSidebar(controller)

    card.sync_ui()

    assert card.capture_btn.currentData() == "camera"
    assert card.light_btn.currentData() == "narrowband"


def test_the_setup_card_shows_the_app_setup_without_an_album(repo, qapp) -> None:
    """No album open: the card shows the app's own setup."""
    from negpy.desktop.view.sidebar.scan_setup import ScanSetupSidebar

    store, _tmp = repo
    store.save_global_setting("scan_setup", {"capture": "camera", "light": "white"})

    controller = SimpleNamespace(
        session=SimpleNamespace(repo=store),
        state=SimpleNamespace(active_roll_id=None, current_file_hash=None, config=WorkspaceConfig()),
    )
    card = ScanSetupSidebar(controller)

    card.sync_ui()

    assert card.light_btn.currentData() == "white"


def test_every_frame_of_the_album_follows_its_setup(repo) -> None:
    """The film type, the decode and the print stock are the album's own, so a frame
    of it starts from them."""
    from negpy.domain.models import WorkspaceConfig

    store, tmp = repo
    roll_id = _roll(store, tmp)
    rolls.set_roll_defaults(
        store,
        roll_id,
        process_mode="B&W Negative",
        linear_raw=True,
        paper_profile="pakon",
    )

    frame = rolls.resolve_roll_config(store, roll_id, "frame-a", WorkspaceConfig())

    assert frame.process.process_mode == "B&W Negative"
    assert frame.process.linear_raw is True
    assert frame.exposure.paper_profile == "pakon"


def test_a_created_album_carries_its_setup_into_every_frame(repo, qapp) -> None:
    """Creating an album writes its film type and its rig, and every frame of the
    new album starts from them."""
    from negpy.desktop.controller import AppController
    from negpy.desktop.session import DesktopSessionManager
    from negpy.domain.models import WorkspaceConfig

    store, tmp = repo
    folder = os.path.join(tmp, "Roll X")
    os.makedirs(folder)
    controller = AppController(DesktopSessionManager(store))
    # The controller owns the background threads; a test that builds one has to stop them too.
    try:
        roll_id = controller.create_album(
            "Test Album",
            folder=folder,
            metadata={"process_mode": "B&W Negative", "linear_raw": True, "paper_profile": "pakon"},
            scan_setup=("scanner", "narrowband"),
        )
    finally:
        controller.cleanup()

    assert roll_id is not None
    assert rolls.roll_scan_setup(store, roll_id) == ("scanner", "narrowband")
    frame = rolls.resolve_roll_config(store, roll_id, "frame-a", WorkspaceConfig())
    assert frame.process.process_mode == "B&W Negative"
    assert frame.process.linear_raw is True
    assert frame.exposure.paper_profile == "pakon"


def test_changing_the_rig_of_an_album_changes_its_frames(repo, qapp) -> None:
    """The Setup card writes to the album's own rig, so the album's frames follow
    the new light."""
    from negpy.desktop.controller import AppController
    from negpy.desktop.session import DesktopSessionManager

    store, tmp = repo
    folder = os.path.join(tmp, "Roll X")
    os.makedirs(folder)
    controller = AppController(DesktopSessionManager(store))
    try:
        roll_id = controller.create_album(
            "Test Album",
            folder=folder,
            metadata={"process_mode": "Color Negative", "linear_raw": False, "paper_profile": "neutral"},
            scan_setup=("camera", "white"),
        )
    finally:
        controller.cleanup()
    assert roll_id is not None

    try:
        controller.apply_roll_scan_setup(roll_id, "camera", "narrowband")
    finally:
        controller.cleanup()

    assert rolls.roll_scan_setup(store, roll_id) == ("camera", "narrowband")
    defaults = rolls.roll_defaults(store, roll_id)
    assert defaults["linear_raw"] is True
    assert defaults["paper_profile"] == "pakon"
