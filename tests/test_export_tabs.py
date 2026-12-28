"""Export's sub-tabs: the form, the proof, the presets and the side jobs each on a tab, with
the Export button pinned above all of them."""

import re
from dataclasses import replace
from unittest.mock import patch

from negpy.desktop.view.sidebar.export import ExportSidebar
from negpy.domain.models import ExportPresetOutputMode
from tests.conftest import FakeController, FakeRepo


def _sidebar() -> ExportSidebar:
    return ExportSidebar(FakeController(repo=FakeRepo()))


def _page(sidebar: ExportSidebar, key: str):
    return sidebar.tabs.stack.widget(sidebar.tabs.keys.index(key))


def test_two_named_tabs_then_two_icon_tabs(qapp) -> None:
    sidebar = _sidebar()

    assert [btn.text() for btn in sidebar.tabs.buttons] == ["File", "Proof", "Presets", "Alongside Exports"]
    assert [btn._icon_only for btn in sidebar.tabs.buttons] == [False, False, True, True]


def test_each_card_sits_on_its_tab(qapp) -> None:
    sidebar = _sidebar()

    assert _page(sidebar, "file").isAncestorOf(sidebar.form)
    assert _page(sidebar, "proof").isAncestorOf(sidebar._soft_proof_section)
    assert _page(sidebar, "presets").isAncestorOf(sidebar._presets_section)
    assert _page(sidebar, "alongside").isAncestorOf(sidebar.alongside_section)


def test_the_export_button_is_pinned_outside_the_tabs(qapp) -> None:
    sidebar = _sidebar()

    assert sidebar.isAncestorOf(sidebar.export_main_btn)
    assert not sidebar.tabs.isAncestorOf(sidebar.export_main_btn)


def test_the_proof_tab_counts_no_edit_while_the_proof_is_on(qapp) -> None:
    """The tab dot means an edit; the frame info strip says the proof is on."""
    sidebar = _sidebar()
    sidebar.state.soft_proof_enabled = True
    sidebar.sync_ui()
    assert not sidebar.tabs.button("proof").edits()


def test_linear_grays_out_presets_and_hides_bake_and_sidecars(qapp) -> None:
    sidebar = _sidebar()
    sidebar.intent_btn.setCurrentIndex(2)

    assert not sidebar.manage_presets_btn.isEnabled()
    assert not sidebar.export_presets_group.isEnabled()
    assert sidebar.presets_linear_hint.isVisibleTo(sidebar._presets_section)
    assert not sidebar.bake_on_export_btn.isVisibleTo(sidebar.alongside_section)
    assert not sidebar.sidecars_enabled_btn.isVisibleTo(sidebar.alongside_section)
    assert sidebar.printing_notes_btn.isVisibleTo(sidebar.alongside_section)

    sidebar.intent_btn.setCurrentIndex(0)
    assert sidebar.manage_presets_btn.isEnabled()
    assert not sidebar.presets_linear_hint.isVisibleTo(sidebar._presets_section)
    assert sidebar.bake_on_export_btn.isVisibleTo(sidebar.alongside_section)


def _open(sidebar: ExportSidebar, *paths: str, **export) -> None:
    """Frames at `paths`, the first one open, with the export settings `export`."""
    state = sidebar.state
    state.uploaded_files = [{"path": path, "hash": path} for path in paths]
    state.current_file_path = state.current_file_hash = paths[0]
    state.config = replace(state.config, export=replace(state.config.export, **export))
    sidebar.controller._mock.recipe_export_config.return_value = state.config.export
    sidebar.controller.session.asset_model.visible_actual_indices_ordered.return_value = list(range(len(paths)))
    sidebar._refresh_export_enabled()


def _summary(sidebar: ExportSidebar) -> str:
    return re.sub(r"<(?!br)[^>]+>", "", sidebar.export_summary.text())


def test_the_export_button_sits_above_the_tabs(qapp) -> None:
    sidebar = _sidebar()
    sidebar.resize(500, 800)
    sidebar.layout.activate()

    button = sidebar.export_main_btn
    assert button.mapTo(sidebar, button.rect().bottomLeft()).y() < sidebar.tabs.y()


def test_export_waits_for_an_open_frame(qapp) -> None:
    sidebar = _sidebar()
    assert not sidebar.export_main_btn.isEnabled() and not sidebar.export_menu_btn.isEnabled()
    assert _summary(sidebar) == "Open a frame to export it."

    _open(sidebar, "/scans/roll/a.tif")
    assert sidebar.export_main_btn.isEnabled() and sidebar.export_menu_btn.isEnabled()


def test_the_summary_says_what_a_click_writes_and_where(qapp) -> None:
    sidebar = _sidebar()
    _open(sidebar, "/scans/roll/a.tif", "/scans/roll/b.tif", jpeg_quality=90, output_subfolder="export")
    assert _summary(sidebar) == "1 frame  ·  JPEG 90  ·  sRGB<br>Saves to roll/export"
    assert sidebar.export_summary.toolTip() == "/scans/roll/export"

    sidebar.state.uploaded_files[1]["excluded"] = True
    sidebar._set_export_scope("all")
    assert _summary(sidebar).startswith("1 frame ")

    _open(sidebar, "/scans/roll/a.tif", "/scans/other/b.tif")
    assert _summary(sidebar).startswith("2 frames ")
    assert _summary(sidebar).endswith("Saves to 2 folders")


def test_the_summary_follows_the_output_intent(qapp) -> None:
    sidebar = _sidebar()
    sidebar.state.flat_output = True
    _open(sidebar, "/scans/roll/a.tif")
    assert _summary(sidebar).startswith("1 frame  ·  Flat  ·  TIFF")

    sidebar.state.flat_output, sidebar.state.linear_output, sidebar.state.linear_format = False, True, "jxl"
    sidebar._refresh_export_summary()
    assert _summary(sidebar).startswith("1 frame  ·  Linear  ·  JXL<br>")


def test_the_summary_names_no_folder_while_none_is_picked(qapp) -> None:
    sidebar = _sidebar()
    _open(sidebar, "/scans/roll/a.tif", output_mode=ExportPresetOutputMode.ABSOLUTE, export_path="")
    assert "Saves to" not in _summary(sidebar)


def test_a_folder_name_shows_as_written(qapp) -> None:
    sidebar = _sidebar()
    _open(sidebar, "/scans/roll/a.tif", output_mode=ExportPresetOutputMode.ABSOLUTE, export_path="/out/<b>50%</b>")
    assert "&lt;b&gt;50%" in sidebar.export_summary.text()


def test_the_menu_stays_on_while_the_format_blocks_export(qapp) -> None:
    sidebar = _sidebar()
    _open(sidebar, "/scans/roll/a.tif")
    with patch.object(sidebar.form, "is_export_blocked", return_value=True):
        sidebar._refresh_export_enabled()
    assert not sidebar.export_main_btn.isEnabled() and sidebar.export_menu_btn.isEnabled()


def test_every_row_of_the_file_card_ends_at_one_edge(qapp) -> None:
    sidebar = _sidebar()
    sidebar.resize(500, 1200)
    sidebar.show()
    qapp.processEvents()
    form = sidebar.form
    rows = (sidebar.intent_btn, form.fmt_combo, form.jpeg_progressive_btn, form.mode_btn, sidebar.export_size_btn, form.ratio_combo)
    assert len({w.mapTo(sidebar, w.rect().topRight()).x() for w in rows}) == 1
