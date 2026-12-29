"""RollAnalysisSidebar: a plain picker over the library's rolls. Picking one is the
whole action -- it loads that roll's saved Roll Analysis baseline immediately, no
separate Apply. Analyze Roll, on the Roll Baseline header, runs Roll Analysis itself (the metering
run that fills the tick in) -- the same action the Library's "Roll Analysis" offers
(tested in test_library_tree.py), reachable here too, enabled only for the loaded roll."""

from dataclasses import replace
from unittest.mock import MagicMock, patch

from negpy.desktop.session import AppState
from negpy.desktop.view.sidebar.roll import STALE_ROLL_HINT, STALE_SCENE_TOOLTIP, RollAnalysisSidebar
from negpy.desktop.view.styles.templates import wrap_tooltip
from negpy.desktop.view.styles.theme import THEME
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.assets import rolls


def _repo() -> MagicMock:
    """A repository whose global settings live in a dict, so a write is readable back."""
    repo = MagicMock(spec=StorageRepository)
    store: dict = {}
    repo.get_global_setting.side_effect = lambda key, default=None: store.get(key, default)
    repo.save_global_setting.side_effect = lambda key, value: store.__setitem__(key, value)
    return repo


def _sidebar(roll_names=(), analyzed=(), active_name=None):
    """Builds a real repo with one virtual roll per name, a controller stub pointed at
    it, and the sidebar under test. Returns (controller, sidebar, {name: roll_id})."""
    repo = _repo()
    ids = {}
    for name in roll_names:
        roll_id = rolls.create_virtual_roll(repo, name, [])
        ids[name] = roll_id
        if name in analyzed:
            rolls.set_roll_normalization(repo, roll_id, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))

    controller = MagicMock()
    controller.session.repo = repo
    controller.state = AppState()
    controller.state.active_roll_id = ids.get(active_name)
    return controller, RollAnalysisSidebar(controller), ids


def test_picker_owns_its_batch_analysis_subheader(qapp):
    """The subheader belongs to the picker itself, not the composite Normalization
    body -- everything else in that card (Analysis Buffer, clip sliders, White/Black
    Point) isn't Roll Analysis, and labeling it that way would mislead."""
    _, sidebar, _ids = _sidebar()
    body = sidebar.body.layout()
    assert body.itemAt(0).layout().itemAt(0).widget().text() == "ROLL BASELINE"
    assert sidebar.other_roll_fold.content.isAncestorOf(sidebar.roll_combo)
    assert not sidebar.other_roll_fold.is_open()


def test_picker_defaults_to_the_active_roll_and_lists_every_library_roll(qapp):
    _, sidebar, ids = _sidebar(roll_names=["Portra 400", "Tri-X"], active_name="Tri-X")
    assert sidebar.roll_combo.selected_id() == ids["Tri-X"]
    assert sidebar.roll_combo.line_edit().text() == "Tri-X"
    sidebar.roll_combo.set_selected_id(ids["Portra 400"])
    assert sidebar.roll_combo.line_edit().text() == "Portra 400"


def test_reanalyze_button_runs_batch_normalization(qapp):
    controller, sidebar, _ids = _sidebar(roll_names=["Tri-X"], active_name="Tri-X")
    sidebar.reanalyze_btn.click()
    controller.request_batch_normalization.assert_called_once()


def test_reanalyze_button_enabled_only_for_the_loaded_roll(qapp):
    _, sidebar, ids = _sidebar(roll_names=["Portra 400", "Tri-X"], active_name="Tri-X")
    assert sidebar.reanalyze_btn.isEnabled()

    # set_selected_id alone only updates the display; _on_roll_picked is what
    # selection_changed actually fires, so drive it directly here.
    sidebar._on_roll_picked(ids["Portra 400"])

    assert not sidebar.reanalyze_btn.isEnabled()
    assert "Open this roll first" in sidebar.reanalyze_btn.toolTip()


def test_reanalyze_button_disabled_with_no_roll_loaded(qapp):
    _, sidebar, _ids = _sidebar(roll_names=["Tri-X"])
    assert not sidebar.reanalyze_btn.isEnabled()


def test_use_this_frame_writes_the_frames_bounds_as_the_baseline(qapp):
    controller, sidebar, ids = _sidebar(roll_names=["Tri-X"], active_name="Tri-X")
    with patch("negpy.desktop.view.sidebar.roll.confirm_action", return_value=False):
        sidebar.from_frame_btn.click()
    controller.set_roll_baseline_from_frame.assert_not_called()

    with patch("negpy.desktop.view.sidebar.roll.confirm_action", return_value=True):
        sidebar.from_frame_btn.click()
    controller.set_roll_baseline_from_frame.assert_called_once_with(ids["Tri-X"])


def test_use_this_frame_is_gated_the_same_way_reanalyze_is(qapp):
    """Both write onto the files currently loaded, so neither is offered for a roll
    that is only being looked at."""
    _, sidebar, ids = _sidebar(roll_names=["Portra 400", "Tri-X"], active_name="Tri-X")
    assert sidebar.from_frame_btn.isEnabled()

    sidebar._on_roll_picked(ids["Portra 400"])

    assert not sidebar.from_frame_btn.isEnabled()
    assert "Open this roll first" in sidebar.from_frame_btn.toolTip()


def test_analyze_sits_on_the_baseline_header_and_the_other_baselines_fold(qapp):
    _, sidebar, _ids = _sidebar()

    row = sidebar.body.layout().itemAt(0).layout()
    widgets = [row.itemAt(i).widget() for i in range(row.count())]
    assert widgets[1:] == [sidebar.reanalyze_btn]
    assert widgets[0].text() == "ROLL BASELINE"
    for widget in (sidebar.from_frame_btn, sidebar.roll_combo):
        assert sidebar.other_roll_fold.isAncestorOf(widget)


def test_the_baseline_actions_carry_their_names(qapp):
    _, sidebar, ids = _sidebar(roll_names=["Portra 400"], active_name="Portra 400")
    sidebar._on_roll_picked(ids["Portra 400"])
    assert sidebar.reanalyze_btn.text().strip() == "Analyze Roll"
    assert sidebar.from_frame_btn.text().strip() == "Use This Frame"
    assert "Roll Analysis" in sidebar.reanalyze_btn.toolTip()
    assert "Use This Frame" in sidebar.from_frame_btn.toolTip()


def test_the_loaded_roll_is_pinned_first_in_the_dropdown(qapp):
    _, sidebar, ids = _sidebar(roll_names=["Agfa", "Tri-X", "Velvia"], active_name="Velvia")
    listed_ids = [item_id for _label, item_id, _search in sidebar.roll_combo._entries]
    assert listed_ids == [ids["Velvia"], ids["Agfa"], ids["Tri-X"]]


def test_dropdown_stays_alphabetical_without_an_active_roll(qapp):
    _, sidebar, ids = _sidebar(roll_names=["Agfa", "Tri-X", "Velvia"])
    listed_ids = [item_id for _label, item_id, _search in sidebar.roll_combo._entries]
    assert listed_ids == [ids["Agfa"], ids["Tri-X"], ids["Velvia"]]


def test_analyzed_rolls_get_a_tick_in_their_label(qapp):
    _, sidebar, ids = _sidebar(roll_names=["Tri-X", "Portra 400"], analyzed=["Tri-X"], active_name="Tri-X")
    assert sidebar.roll_combo.line_edit().text() == "✓ Tri-X"
    sidebar.roll_combo.set_selected_id(ids["Portra 400"])
    assert sidebar.roll_combo.line_edit().text() == "Portra 400"


def test_picking_a_roll_loads_its_saved_baseline(qapp):
    controller, sidebar, ids = _sidebar(roll_names=["Tri-X", "Portra 400"], analyzed=["Tri-X"], active_name="Portra 400")

    sidebar._on_roll_picked(ids["Tri-X"])

    controller.apply_normalization_roll.assert_called_once_with(ids["Tri-X"])


def test_picking_blank_does_not_touch_the_controller(qapp):
    controller, sidebar, _ids = _sidebar(roll_names=["Tri-X"], active_name="Tri-X")

    sidebar._on_roll_picked("")

    controller.apply_normalization_roll.assert_not_called()


def test_sync_ui_selects_the_config_roll_name_when_it_still_exists(qapp):
    controller, sidebar, ids = _sidebar(roll_names=["Tri-X", "Portra 400"], active_name="Portra 400")
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, roll_name="Tri-X"))
    sidebar.sync_ui()
    assert sidebar.roll_combo.selected_id() == ids["Tri-X"]


def test_sync_ui_selects_the_baseline_roll_by_id_when_two_rolls_share_its_name(qapp):
    controller, sidebar, _ids = _sidebar(roll_names=["Roll99", "Portra 400"], active_name="Portra 400")
    second = rolls.create_virtual_roll(controller.session.repo, "Roll99", [])
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, roll_name="Roll99", baseline_source=f"roll:{second}"))
    sidebar.sync_ui()
    assert sidebar.roll_combo.selected_id() == second


def test_sync_ui_follows_the_baseline_roll_after_it_is_renamed(qapp):
    controller, sidebar, ids = _sidebar(roll_names=["Tri-X", "Portra 400"], active_name="Portra 400")
    rolls.rename_roll(controller.session.repo, ids["Tri-X"], "Tri-X 2026")
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, roll_name="Tri-X", baseline_source=f"roll:{ids['Tri-X']}"))
    sidebar.sync_ui()
    assert sidebar.roll_combo.selected_id() == ids["Tri-X"]


def test_sync_ui_falls_back_to_the_active_roll_when_the_baseline_roll_is_deleted(qapp):
    controller, sidebar, ids = _sidebar(roll_names=["Tri-X", "Portra 400"], active_name="Portra 400")
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, roll_name="Tri-X", baseline_source="roll:gone"))
    sidebar.sync_ui()
    assert sidebar.roll_combo.selected_id() == ids["Portra 400"]


def test_sync_ui_falls_back_to_the_active_roll_when_the_saved_name_is_gone(qapp):
    """A deleted or renamed roll_name must not leave the picker pointed at nothing
    while a roll is loaded."""
    controller, sidebar, ids = _sidebar(roll_names=["Portra 400"], active_name="Portra 400")
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, roll_name="Deleted Roll"))
    sidebar.sync_ui()
    assert sidebar.roll_combo.selected_id() == ids["Portra 400"]


def test_sync_ui_falls_back_to_blank_without_an_active_roll(qapp):
    controller, sidebar, _ids = _sidebar(roll_names=["Portra 400"])
    cfg = controller.state.config
    controller.state.config = replace(cfg, process=replace(cfg.process, roll_name="Deleted Roll"))
    sidebar.sync_ui()
    assert sidebar.roll_combo.selected_id() == ""


def test_status_hint_warns_when_a_different_roll_is_picked(qapp):
    _, sidebar, ids = _sidebar(roll_names=["Tri-X", "Portra 400"], active_name="Portra 400")

    sidebar._on_roll_picked(ids["Tri-X"])

    assert "Tri-X" in sidebar.roll_status_hint.text()
    assert "different roll" in sidebar.roll_status_hint.text()
    assert sidebar.roll_status_hint.property("hint") == "warning"


def test_status_hint_reads_the_active_rolls_own_state(qapp):
    _, sidebar, ids = _sidebar(roll_names=["Tri-X", "Portra 400"], active_name="Portra 400")

    sidebar._on_roll_picked(ids["Portra 400"])

    assert sidebar.roll_status_hint.text() == "Not measured yet."
    assert sidebar.roll_status_hint.property("hint") == "muted"


def test_status_hint_counts_the_measured_frames_and_follows_a_new_analysis(qapp):
    controller, sidebar, ids = _sidebar(roll_names=["Tri-X"], active_name="Tri-X")
    repo, roll = controller.session.repo, ids["Tri-X"]
    rolls.set_roll_normalization(repo, roll, (0.1,) * 3, (0.9,) * 3, frames=("a", "b", "c"))
    sidebar.sync_ui()
    assert sidebar.roll_status_hint.text() == "3 frames measured."

    rolls.set_roll_normalization(repo, roll, (0.1,) * 3, (0.9,) * 3, frames=("a", "b", "c"), outliers=("c",))
    sidebar.sync_ui()
    assert sidebar.roll_status_hint.text() == "3 frames measured, 1 left out."
    assert "keeps its own" in sidebar.roll_status_hint.toolTip()


def test_status_hint_is_blank_without_an_active_roll(qapp):
    _, sidebar, _ids = _sidebar(roll_names=["Portra 400"])
    assert sidebar.roll_status_hint.text() == ""


def test_status_hint_flags_a_baseline_from_an_older_analysis_until_reanalyze(qapp, monkeypatch):
    controller, sidebar, ids = _sidebar(roll_names=["Tri-X"], analyzed=["Tri-X"], active_name="Tri-X")
    monkeypatch.setattr(rolls, "BOUNDS_VERSION", rolls.BOUNDS_VERSION + 1)
    sidebar.sync_ui()
    assert sidebar.roll_status_hint.text() == STALE_ROLL_HINT
    assert sidebar.roll_status_hint.property("hint") == "warning"

    rolls.set_roll_normalization(controller.session.repo, ids["Tri-X"], (0.1,) * 3, (0.9,) * 3, bounds_version=rolls.BOUNDS_VERSION)
    sidebar.sync_ui()
    assert sidebar.roll_status_hint.text() == ""


def _scene_button(sidebar, k: int):
    return sidebar._scene_rows_layout.itemAt(k).widget().layout().itemAt(0).widget()


def _scene_labels(sidebar):
    faces = [_scene_button(sidebar, k).layout() for k in range(sidebar._scene_rows_layout.count())]
    return [" ".join(face.itemAt(i).widget().text() for i in range(1, face.count())) for face in faces]


def test_scene_list_shows_each_scene_with_its_loaded_frames(qapp):
    controller, sidebar, ids = _sidebar(roll_names=["Tri-X"], active_name="Tri-X")
    repo = controller.session.repo
    beach = rolls.create_scene(repo, ids["Tri-X"], "Beach", ["h1", "h2"])
    rolls.create_scene(repo, ids["Tri-X"], "Night", ["h3"])
    rolls.set_scene_normalization(repo, ids["Tri-X"], beach, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))
    controller.state.uploaded_files = [{"hash": "h1", "scene": (1, beach, "Beach")}, {"hash": "h2", "scene": (1, beach, "Beach")}]

    sidebar._refresh_scenes()

    assert _scene_labels(sidebar) == ["Beach 2 frames · ✓", "Night 0 frames"]
    assert not sidebar.scenes_hint.isVisibleTo(sidebar)


def test_a_scene_from_an_older_analysis_gets_an_amber_tick(qapp, monkeypatch):
    controller, sidebar, ids = _sidebar(roll_names=["Tri-X"], active_name="Tri-X")
    repo = controller.session.repo
    beach = rolls.create_scene(repo, ids["Tri-X"], "Beach", ["h1"])
    rolls.set_scene_normalization(repo, ids["Tri-X"], beach, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9))
    monkeypatch.setattr(rolls, "BOUNDS_VERSION", rolls.BOUNDS_VERSION + 1)

    sidebar._refresh_scenes()

    assert f'<span style="color:{THEME.warn_amber}">✓</span>' in _scene_labels(sidebar)[0]
    assert _scene_button(sidebar, 0).toolTip() == wrap_tooltip(STALE_SCENE_TOOLTIP)


def test_a_click_on_a_scene_selects_its_frames(qapp):
    controller, sidebar, ids = _sidebar(roll_names=["Tri-X"], active_name="Tri-X")
    repo = controller.session.repo
    beach = rolls.create_scene(repo, ids["Tri-X"], "Beach", ["h1"])
    rolls.create_scene(repo, ids["Tri-X"], "Night", ["h9"])
    controller.state.uploaded_files = [{"hash": "h1", "scene": (1, beach, "Beach")}]
    sidebar._refresh_scenes()

    _scene_button(sidebar, 0).click()
    controller.select_scene_frames.assert_called_once_with(beach)
    assert not _scene_button(sidebar, 1).isEnabled(), "no loaded frame to select"


def test_the_scene_menu_analyzes_renames_and_deletes(qapp):
    controller, sidebar, ids = _sidebar(roll_names=["Tri-X"], active_name="Tri-X")
    sid = rolls.create_scene(controller.session.repo, ids["Tri-X"], "Beach", ["h1"])
    analyze, rename, delete = sidebar._scene_menu(sid, "Beach", 1).actions()
    assert not sidebar._scene_menu(sid, "Beach", 0).actions()[0].isEnabled()

    analyze.trigger()
    controller.request_scene_analysis.assert_called_once_with(sid)

    with patch("negpy.desktop.view.sidebar.roll.QInputDialog.getText", return_value=("  Harbor ", True)):
        rename.trigger()
    controller.request_rename_scene.assert_called_once_with(sid, "Harbor")

    with patch("negpy.desktop.view.confirm.confirm_delete_named", return_value=False):
        delete.trigger()
    controller.request_delete_scene.assert_not_called()
    with patch("negpy.desktop.view.confirm.confirm_delete_named", return_value=True) as ask:
        delete.trigger()
    assert ask.call_args.args[1:3] == ("Scene", "Beach")
    controller.request_delete_scene.assert_called_once_with(sid)


def test_empty_roll_shows_the_grouping_hint(qapp):
    _, sidebar, _ids = _sidebar(roll_names=["Tri-X"], active_name="Tri-X")
    assert sidebar.scenes_hint.isVisibleTo(sidebar)


def test_scene_block_is_hidden_outside_a_roll(qapp):
    _, sidebar, _ids = _sidebar()
    assert not sidebar.scenes_header.isVisibleTo(sidebar)
    assert not sidebar.scenes_hint.isVisibleTo(sidebar)


def _found(sidebar, k: int, column: int):
    return sidebar._found_rows_layout.itemAt(k).widget().layout().itemAt(column).widget()


def test_found_scenes_list_once_detection_ends_even_when_the_scenes_are_unchanged(qapp):
    controller, sidebar, _ids = _sidebar(roll_names=["Tri-X"], active_name="Tri-X")
    assert not sidebar.found_rows.isVisibleTo(sidebar)
    roll_id = controller.state.active_roll_id
    controller.state.found_scenes = [
        {"roll": roll_id, "name": "Scene 1", "hashes": ["h1", "h2"]},
        {"roll": roll_id, "name": "Scene 2", "hashes": ["h3"]},
    ]

    sidebar._refresh_scenes()

    assert sidebar._found_rows_layout.count() == 2
    assert _found(sidebar, 0, 1).text() == "Scene 1"
    assert _found(sidebar, 1, 2).text() == "1 frame"
    assert sidebar.found_actions.isVisibleTo(sidebar)


def test_accept_takes_the_typed_name_and_discard_forgets_the_group(qapp):
    controller, sidebar, _ids = _sidebar(roll_names=["Tri-X"], active_name="Tri-X")
    roll_id = controller.state.active_roll_id
    controller.state.found_scenes = [
        {"roll": roll_id, "name": "Scene 1", "hashes": ["h1"]},
        {"roll": roll_id, "name": "Scene 2", "hashes": ["h2"]},
    ]
    sidebar._refresh_scenes()

    _found(sidebar, 1, 1).setText("Kitchen")
    _found(sidebar, 1, 3).click()
    controller.accept_found_scenes.assert_called_once_with({1: "Kitchen"})
    _found(sidebar, 0, 4).click()
    controller.discard_found_scenes.assert_called_once_with([0])
    sidebar.accept_all_btn.click()
    controller.accept_found_scenes.assert_called_with({0: "Scene 1", 1: "Kitchen"})


def test_detect_scenes_sits_on_the_scenes_header(qapp):
    controller, sidebar, _ids = _sidebar(roll_names=["Tri-X"], active_name="Tri-X")
    sidebar.detect_scenes_btn.click()
    controller.request_detect_scenes.assert_called_once()


def test_without_a_roll_the_panel_grays_under_one_hint(qapp):
    controller, sidebar, ids = _sidebar(roll_names=["Portra 400"])
    sidebar.sync_ui()
    assert not sidebar.no_roll_hint.isHidden()
    assert sidebar.no_roll_hint.text() == "Open or save a roll to use Roll Analysis."
    assert not sidebar.body.isEnabled()
    assert sidebar.reanalyze_btn.toolTip() == wrap_tooltip("Open or save a roll to use Roll Analysis.")

    controller.state.active_roll_id = ids["Portra 400"]
    sidebar.sync_ui()
    assert sidebar.no_roll_hint.isHidden()
    assert sidebar.body.isEnabled()
