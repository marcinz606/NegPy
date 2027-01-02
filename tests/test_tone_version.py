"""A saved edit keeps the automatic tone it was made with; a new photo gets the current one."""

from dataclasses import replace

import numpy as np
import pytest

from negpy.desktop.controller import baseline_compare_config, history_step_label
from negpy.desktop.session import DesktopSessionManager
from negpy.desktop.settings_catalog import (
    all_rows,
    apply_selected_fields,
    catalog_sections,
    preset_config,
    selected_flat_dict,
    setting_moves,
)
from negpy.domain.interfaces import PipelineContext
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.auto_sliders import print_shown_values
from negpy.features.exposure.logic import auto_highlight_from_metrics
from negpy.features.exposure.models import EXPOSURE_CONSTANTS, TONE_VERSION, print_constants
from negpy.features.exposure.papers import effective_constants, effective_paper_profile
from negpy.features.process.models import ProcessMode, with_process_mode
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from negpy.services.assets.sidecar import read_sidecar
from negpy.services.assets.thumbnail_fingerprint import thumbnail_fingerprint
from negpy.services.rendering.engine import DarkroomEngine


def _on(version: int, **exposure) -> WorkspaceConfig:
    base = WorkspaceConfig()
    return replace(base, exposure=replace(base.exposure, tone_version=version, **exposure))


def _rows(*labels: str) -> list:
    return [r for r in all_rows() if r.label in labels]


def _old_flat(**fields) -> dict:
    """An edit as a build without tone versions wrote it."""
    flat = {**WorkspaceConfig().to_dict(), **fields}
    del flat["tone_version"], flat["highlight_hold"]
    return flat


def test_an_edit_saved_without_a_version_keeps_the_first(tmp_path):
    import json

    assert WorkspaceConfig().exposure.tone_version == DEFAULT_WORKSPACE_CONFIG.exposure.tone_version == TONE_VERSION
    assert WorkspaceConfig.from_flat_dict(_old_flat()).exposure.tone_version == 1

    sidecar = tmp_path / "a.negpy"
    sidecar.write_text(json.dumps(_old_flat()))
    assert read_sidecar(str(sidecar)).exposure.tone_version == 1

    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    for version in (1, TONE_VERSION):
        repo.save_file_settings("h", _on(version))
        assert repo.load_file_settings("h").exposure.tone_version == version


@pytest.mark.parametrize("paper", ["neutral", "pakon"])
def test_only_the_first_version_overrides_the_constants(paper):
    current = effective_constants(effective_paper_profile(paper, ProcessMode.C41))
    first = effective_constants(effective_paper_profile(paper, ProcessMode.C41, 1))
    assert {k for k in current if current[k] != first[k]} == {"assumed_anchor", "highlight_hold_zone_offset"}
    assert first["assumed_anchor"] == 0.46
    assert first["highlight_hold_zone_offset"] == first["zone_density_highlight_offset"]
    assert print_constants() is EXPOSURE_CONSTANTS


def test_a_paste_brings_the_version_with_the_brightness():
    old, new = _on(1, density=1.2), _on(TONE_VERSION)
    assert apply_selected_fields(old, new, _rows("Print Density")).exposure.tone_version == 1
    assert apply_selected_fields(old, new, _rows("Auto Density")).exposure.tone_version == 1
    assert apply_selected_fields(new, old, _rows("Print Density")).exposure.tone_version == TONE_VERSION
    assert apply_selected_fields(old, new, _rows("ISO-R Grade", "Saturation")).exposure.tone_version == TONE_VERSION


def test_settings_carried_to_a_new_photo_leave_it_on_the_current_version():
    carried = apply_selected_fields(_on(1, density=1.2), WorkspaceConfig(), _rows("Print Density", "Auto Density"), by_hand=False)
    assert carried.exposure.density == 1.2
    assert carried.exposure.tone_version == TONE_VERSION


def test_a_preset_prints_as_it_did_when_it_was_saved():
    rows = _rows("Print Density")
    assert apply_selected_fields(preset_config({"density": 1.2}), WorkspaceConfig(), rows).exposure.tone_version == 1
    for version in (1, TONE_VERSION):
        saved = selected_flat_dict(_on(version, density=1.2), rows)
        assert apply_selected_fields(preset_config(saved), _on(3 - version), rows).exposure.tone_version == version
    assert "tone_version" not in selected_flat_dict(_on(1), _rows("Saturation"))


def test_a_reset_moves_an_old_edit_on_and_undo_takes_it_back(qapp, tmp_path):
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    repo.save_file_settings("old", _on(1, density=1.4), file_path="/tmp/old.dng")
    session = DesktopSessionManager(repo)
    session.state.uploaded_files = [{"name": f"{n}.dng", "path": f"/tmp/{n}.dng", "hash": n} for n in ("old", "new")]

    def exposure():
        return session.state.config.exposure

    session.select_file(0)
    assert exposure().tone_version == 1
    session.update_config(replace(session.state.config, exposure=replace(exposure(), density=1.5)), persist=True)
    assert exposure().tone_version == 1

    session.select_file(1)
    assert exposure().tone_version == TONE_VERSION, "the last photo's version was carried to a new one"

    session.select_file(0)
    session.reset_settings()
    assert (exposure().density, exposure().tone_version) == (DEFAULT_WORKSPACE_CONFIG.exposure.density, TONE_VERSION)
    session.undo()
    assert (exposure().density, exposure().tone_version) == (1.5, 1)


def test_the_before_view_keeps_the_version():
    assert baseline_compare_config(_on(1, density=1.4)) == replace(baseline_compare_config(WorkspaceConfig()), exposure=_on(1).exposure)


def test_history_names_a_reset_that_only_changes_the_version():
    assert history_step_label(_on(1), _on(TONE_VERSION)) == ("Tone", "")


def test_an_old_edit_keeps_its_thumbnail_and_a_new_photo_does_not(monkeypatch):
    # The render version 0.72.0 had. A later one renders every thumbnail again by itself.
    monkeypatch.setattr("negpy.services.assets.thumbnail_fingerprint.THUMBNAIL_RENDER_VERSION", 51)

    def mark(config: WorkspaceConfig) -> str:
        return thumbnail_fingerprint(config, workspace_color_space="Adobe RGB", input_icc_path=None)

    # What main at 0.72.0 writes for a photo at its defaults.
    assert mark(_on(1)) == "911591eb99db1c74e342ee047324cf087704b3d0e5355de22dda20d3a578c057@000"
    assert mark(_on(TONE_VERSION)) != mark(_on(1))


def _bright_frame() -> np.ndarray:
    """A dark scene with a textured bright part, whose whites need the Highlight Hold."""
    y, x = np.mgrid[0:200, 0:300] / np.array([200, 300])[:, None, None]
    scene = 0.05 * (1 + 0.8 * np.sin(40 * x) * np.sin(31 * y)) * (0.4 + 1.2 * y)
    scene = np.where(x > 0.7, 0.7 + 0.3 * np.sin(60 * y) * np.sin(50 * x), scene)
    return np.stack([10 ** -(b + g * np.log10(scene / 0.002)) for b, g in ((0.25, 0.62), (0.6, 0.66), (0.85, 0.70))], -1).astype(np.float32)


@pytest.mark.parametrize("version", [1, TONE_VERSION])
def test_a_baked_frame_prints_as_the_automatic_one(version):
    img, engine = _bright_frame(), DarkroomEngine()
    cfg = _on(version, highlight_density=0.1, cast_removal_strength=0.0)

    def render(config: WorkspaceConfig) -> tuple:
        ctx = PipelineContext(scale_factor=1.0, original_size=img.shape[:2], process_mode=config.process.process_mode)
        return np.asarray(engine.process(img, config, "bake", ctx)).copy(), ctx.metrics

    auto, metrics = render(cfg)
    assert auto_highlight_from_metrics(cfg.exposure, cfg.process.process_mode, metrics) > 0.1
    shown = print_shown_values(cfg.exposure, cfg.process.process_mode, metrics)
    baked, _ = render(replace(cfg, exposure=replace(cfg.exposure, auto_exposure=False, auto_normalize_contrast=False, **shown)))
    np.testing.assert_allclose(baked, auto, atol=1e-5)


def _baked(**exposure) -> WorkspaceConfig:
    return _on(TONE_VERSION, **{"auto_exposure": False, "auto_normalize_contrast": False, "highlight_hold": 0.32, **exposure})


def test_the_burn_that_bake_froze_shows_next_to_the_slider():
    assert "Highlights Density 0 → 0 / 0.32" in setting_moves(WorkspaceConfig(), _baked())
    rows = {
        row.label: (text, edited) for _title, entries in catalog_sections(_baked(highlight_density=0.1)) for row, text, edited in entries
    }
    assert rows["Highlights Density"] == ("0.1 / 0.32", True)
    assert rows["Highlight Recovery"] == ("Off", False)


def test_a_frozen_burn_ends_where_it_does_nothing():
    """No slider shows it, so a leftover would count as an edit and print again at the next switch."""
    auto_on = replace(_baked(), exposure=replace(_baked().exposure, auto_normalize_contrast=True))
    pasted = apply_selected_fields(WorkspaceConfig(), _baked(), _rows("Auto Grade"))
    loaded = WorkspaceConfig.from_flat_dict({**WorkspaceConfig().to_dict(), "highlight_hold": 0.32})
    slide = with_process_mode(_baked(), ProcessMode.E6)
    onto_slide = apply_selected_fields(_baked(), with_process_mode(WorkspaceConfig(), ProcessMode.E6), _rows("Highlights Density"))
    for name, cfg in {"auto_on": auto_on, "pasted": pasted, "loaded": loaded, "slide": slide, "onto_slide": onto_slide}.items():
        assert cfg.exposure.highlight_hold == 0.0, name
    assert replace(auto_on, exposure=replace(auto_on.exposure, auto_normalize_contrast=False)).exposure.highlight_hold == 0.0
    assert _baked().exposure.highlight_hold == 0.32
    assert replace(_baked(), exposure=replace(_baked().exposure, auto_exposure=True)).exposure.highlight_hold == 0.32, "Auto Density alone"
