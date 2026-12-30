"""A scan's roll name and frame number, for files whose names do not carry them."""

import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import negpy.desktop.session as session_mod
from negpy.desktop.controller import AppController
from negpy.desktop.session import AppState, DesktopSessionManager
from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.models import AspectRatio
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.scanners.params import FILM_FORMATS, FILM_TYPES
from negpy.services.assets.capture_facts import capture_facts, record_capture_facts, scan_film, scan_process_mode


class _Repo:
    def __init__(self):
        self.settings: dict = {}
        self.saves = 0

    def get_global_setting(self, key, default=None):
        return self.settings.get(key, default)

    read_global_setting = get_global_setting

    def save_global_setting(self, key, value):
        self.settings[key] = value
        self.saves += 1


def test_recorded_facts_read_back_by_path():
    repo = _Repo()
    record_capture_facts(repo, "/scans/R7/20261202_005.tif", "", 5)
    record_capture_facts(repo, "/scans/R7/20261202_006.tif", "R7", None)
    assert capture_facts(repo, "/scans/R7/20261202_005.tif") == ("", 5)
    assert capture_facts(repo, "/scans/R7/20261202_006.tif") == ("R7", None)
    assert capture_facts(repo, "/scans/R7/20261202_007.tif") == ("", None)


def test_nothing_to_record_writes_nothing():
    repo = _Repo()
    record_capture_facts(repo, "/scans/R7/a.tif", "", None)
    record_capture_facts(repo, "/scans/R7/b.tif", "", 2)
    record_capture_facts(repo, "/scans/R7/b.tif", "", 2)
    assert repo.saves == 1


def test_facts_follow_a_renamed_folder(tmp_path):
    from negpy.infrastructure.storage.repository import StorageRepository
    from negpy.services.assets.rehome import rehome_path_prefix

    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    old, new = os.path.join(str(tmp_path), "R7"), os.path.join(str(tmp_path), "Roll 7")
    record_capture_facts(repo, os.path.join(old, "a.tif"), "R7", 5)
    record_capture_facts(repo, os.path.join(old, "sub", "b.tif"), "", 2)
    record_capture_facts(repo, os.path.join(str(tmp_path), "R70", "c.tif"), "R70", 1)

    rehome_path_prefix(repo, old, new)

    assert capture_facts(repo, os.path.join(new, "a.tif")) == ("R7", 5)
    assert capture_facts(repo, os.path.join(new, "sub", "b.tif")) == ("", 2)
    assert capture_facts(repo, os.path.join(old, "a.tif")) == ("", None)
    assert capture_facts(repo, os.path.join(str(tmp_path), "R70", "c.tif")) == ("R70", 1)


@pytest.fixture
def session(monkeypatch):
    s = DesktopSessionManager.__new__(DesktopSessionManager)
    s.state = AppState()
    s.repo = _Repo()
    s._apply_sticky_settings = lambda c, only_global=False, path="", asset=None: c
    s._overlay_roll_defaults = lambda c, asset, fresh=False: c
    s._roll_sets_positive = lambda asset: True
    saved = {}
    monkeypatch.setattr(session_mod, "load_or_promote", lambda repo, h, path, **k: saved.get(h))
    s.saved = saved
    return s


def test_a_fresh_frame_takes_its_scan_facts(session):
    record_capture_facts(session.repo, "/scans/R7/a.tif", "R7", 5)
    meta = session._hydrate_asset_config({"hash": "a", "path": "/scans/R7/a.tif"}).metadata
    assert (meta.capture_roll, meta.capture_frame) == ("R7", 5)


def test_a_saved_edit_keeps_what_the_user_typed(session):
    record_capture_facts(session.repo, "/scans/R7/a.tif", "R7", 5)
    typed = WorkspaceConfig()
    session.saved["a"] = replace(typed, metadata=replace(typed.metadata, capture_roll="Trip", capture_frame=9))
    meta = session._hydrate_asset_config({"hash": "a", "path": "/scans/R7/a.tif"}).metadata
    assert (meta.capture_roll, meta.capture_frame) == ("Trip", 9)


def test_a_reset_keeps_the_scan_facts(session):
    record_capture_facts(session.repo, "/scans/R7/a.tif", "", 5)
    session._with_brush_size = lambda c: c
    session._with_scan_setup = lambda c, asset=None: c
    assert session._reset_frame({"path": "/scans/R7/a.tif"}).metadata.capture_frame == 5


def test_a_roll_name_set_on_the_roll_wins_over_the_scan_facts(session):
    record_capture_facts(session.repo, "/scans/R7/a.tif", "R7", 5)
    session._overlay_roll_defaults = lambda c, asset, fresh=False: replace(c, metadata=replace(c.metadata, capture_roll="Trip"))
    asset = {"hash": "a", "path": "/scans/R7/a.tif"}
    fresh = session._hydrate_asset_config(asset).metadata
    assert (fresh.capture_roll, fresh.capture_frame) == ("Trip", 5)


def test_an_unedited_frame_exports_its_own_roll_and_frame_not_the_open_ones():
    open_config = WorkspaceConfig()
    open_config = replace(open_config, metadata=replace(open_config.metadata, capture_roll="Open", capture_frame=1, film="Portra"))
    own = replace(WorkspaceConfig(), metadata=replace(WorkspaceConfig().metadata, capture_roll="", capture_frame=7))
    ctrl = SimpleNamespace(
        state=SimpleNamespace(current_file_hash="open", config=open_config, selected_file_idx=-1, uploaded_files=[]),
        session=SimpleNamespace(repo=MagicMock(load_file_settings=lambda h: None), config_for_asset=lambda f: own),
        _with_sibling_crosstalk=lambda params, f: params,
        _with_frame_setup=lambda params, f: params,
    )
    meta = AppController._batch_params_for(ctrl, {"hash": "b", "path": "/scans/R7/b.tif"}).metadata  # ty: ignore[invalid-argument-type]
    assert (meta.capture_roll, meta.capture_frame, meta.film) == ("", 7, "Portra")


def test_a_scan_records_its_film_and_format():
    repo = _Repo()
    record_capture_facts(repo, "/scans/R7/a.tif", "", None, "positive", "66")
    assert scan_film(repo, "/scans/R7/a.tif") == (ProcessMode.E6, "66")
    assert capture_facts(repo, "/scans/R7/a.tif") == ("", None)
    assert scan_film(repo, "/scans/R7/b.tif") == (None, None)


def test_every_scanner_film_type_has_a_film_mode():
    assert {t: scan_process_mode(t) for t in FILM_TYPES} == {
        "negative": ProcessMode.C41,
        "mono": ProcessMode.BW,
        "positive": ProcessMode.E6,
        "kodachrome": ProcessMode.E6,
    }


def test_every_film_format_has_a_crop_ratio():
    assert all(AspectRatio(ratio) for _label, ratio in FILM_FORMATS.values())


def test_a_fresh_frame_takes_the_scans_film_mode_and_crop_ratio(session):
    record_capture_facts(session.repo, "/scans/R7/a.tif", "", 3, "positive", "66")
    config = session._hydrate_asset_config({"hash": "a", "path": "/scans/R7/a.tif"})
    assert (config.process.process_mode, config.geometry.autocrop_ratio) == (ProcessMode.E6, AspectRatio.R_1_1)


def test_a_saved_edit_keeps_its_own_film_mode(session):
    record_capture_facts(session.repo, "/scans/R7/a.tif", "", 3, "positive", "66")
    session.saved["a"] = WorkspaceConfig()
    config = session._hydrate_asset_config({"hash": "a", "path": "/scans/R7/a.tif"})
    assert config.process.process_mode == ProcessMode.C41
