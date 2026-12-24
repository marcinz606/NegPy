"""The ⓘ in a section header and the guide it renders out of docs/USER_GUIDE.md."""

import re
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QWidget

from negpy.desktop.view.widgets.collapsible import CollapsibleSection
from negpy.desktop.view.widgets.section_help_dialog import SectionHelpDialog, _guides, guide_markdown, has_guide

# Every section make_section builds, plus the strip-preview dialog's own ⓘ. A key here with
# no marker in the doc silently drops that ⓘ, which nothing else would catch;
# tests/test_section_guides.py checks the reverse direction against the live call sites.
GUIDED_KEYS = (
    "basic",
    "analysis",
    "presets",
    "work_prints",
    "edit_history",
    "film",
    "assembly",
    "sensor",
    "fade",
    "demosaic",
    "baseline",
    "process",
    "geometry",
    "autocrop",
    "optics",
    "color",
    "tone",
    "paper",
    "local",
    "lab",
    "altproc",
    "toning",
    "retouch",
    "finish",
    "library",
    "frames",
    "export_presets",
    "export_alongside",
    "contact_sheet",
    "soft_proof",
    "metadata_gear",
    "metadata_capture",
    "assign_capture_times",
    "metadata_process",
    "metadata_scanning",
    "metadata_exposure",
    "metadata_preview",
    "gear_items",
    "gear_presets",
    "scan_source",
    "scan_device",
    "scan_quality",
    "scan_framing",
    "scan_camera",
    "scan_light",
    "scan_output",
    "scan_strip",
)


def test_every_panel_key_resolves_to_a_guide() -> None:
    assert set(_guides()) == set(GUIDED_KEYS)
    for key in GUIDED_KEYS:
        assert has_guide(key), f"no <!-- panel:{key} --> marker above a heading in USER_GUIDE.md"


def test_a_slice_stops_at_the_next_section() -> None:
    """Slices end at the next same-or-higher heading, so a panel can't show its neighbour's
    controls; the #### topics inside §3 are deeper and must stay in. Roll Analysis is
    legitimately part of "process" now (one merged Normalization card), not a neighbour
    bleeding in -- "Presets", its actual next-heading neighbour, is the boundary to check."""
    assert "Presets" not in guide_markdown("process")
    assert "Setup tab" not in guide_markdown("analysis")
    assert "step wedge" in guide_markdown("analysis")


def test_cross_doc_links_are_flattened_to_their_text() -> None:
    """Qt paints anchors in the app's accent red, unreadable at body size, and the modal has
    nowhere to navigate to anyway."""
    # The CROSSTALK.md links live in the Calibration section, which owns the crosstalk
    # matrix; Process only cross-references it in prose.
    sensor = guide_markdown("sensor")

    assert "CROSSTALK.md" in sensor
    for key in ("sensor", "process"):
        assert "](" not in guide_markdown(key), f"unflattened link in the {key} guide"


def test_the_analysis_guide_still_covers_every_read_out() -> None:
    """One topic per widget stacked in the Analysis section; a dropped topic leaves that
    part of the panel unexplained with nothing else in the UI to explain it."""
    text = guide_markdown("analysis")

    for topic in ("Curve", "histogram", "**Log**", "Clipping", "step wedge", "zone strip", "Readouts"):
        assert topic in text, f"the guide never mentions {topic!r}"


@pytest.mark.parametrize("key", GUIDED_KEYS)
def test_the_dialog_renders_markdown_for_every_panel(key: str) -> None:
    dlg = SectionHelpDialog(key, key.title())
    text = dlg.body.toPlainText()

    assert text.strip()
    assert "###" not in text, "markdown syntax leaked into the rendered body"


def test_a_guide_table_draws_its_grid_in_the_card_edge_color() -> None:
    from PyQt6.QtGui import QColor, QTextTable

    from negpy.desktop.view.styles.theme import THEME

    dlg = SectionHelpDialog("frames", "Film Strip")
    tables = [f for f in dlg.body.document().rootFrame().childFrames() if isinstance(f, QTextTable)]

    assert tables
    assert {t.format().borderBrush().color().name() for t in tables} == {QColor(THEME.border_primary).name()}


def test_the_info_button_is_opt_in() -> None:
    """CollapsibleSection also backs the Export and Metadata sections, which have no guide."""
    assert CollapsibleSection("Plain").info_btn is None
    assert CollapsibleSection("Analysis", info=True).info_btn is not None


def test_expanded_section_does_not_show_orphan_content(top_level_show_spy) -> None:
    CollapsibleSection("Analysis", expanded=True)

    assert top_level_show_spy.events == []


def test_the_guide_is_parented_to_the_section_not_the_panel() -> None:
    """Qt centres a dialog on parent.window(). ControlsPanel is never added to a layout —
    only its pages are — so as the parent it centres the guide on a phantom window at 0,0
    and the guide opens in the screen corner. The section is in the tree."""
    from negpy.desktop.view.widgets import section_help_dialog as shd
    from negpy.desktop.view.widgets.collapsible import make_section

    repo = SimpleNamespace(get_global_setting=lambda _k: None, save_global_setting=lambda _k, _v: None)
    parents: list[object] = []
    with patch.object(shd, "SectionHelpDialog", lambda k, t, parent, repo=None: parents.append(parent) or MagicMock()):
        section = make_section(repo, "Analysis", "analysis", QWidget(), "fa5s.chart-bar", True)
        section.info_requested.emit()

    assert parents == [section]


def test_clicking_info_asks_for_help_without_collapsing_the_section() -> None:
    """The button is nested inside the header's toggle button, so a click that leaked
    through would fold the panel shut behind the dialog."""
    section = CollapsibleSection("Analysis", expanded=True, info=True)
    section.show()
    requests: list[int] = []
    section.info_requested.connect(lambda: requests.append(1))

    assert section.info_btn is not None
    QTest.mouseClick(section.info_btn, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(10, 10))

    assert requests == [1]
    assert section.toggle_button.isChecked()


@pytest.mark.parametrize("key", GUIDED_KEYS)
def test_a_panel_guide_stays_short(key: str) -> None:
    """The ⓘ opens over the work: a panel that grows past one screen of reading is skipped."""
    words = re.findall(r"[^\W\d_][\w'’-]*", guide_markdown(key))
    assert len(words) <= 350, f"panel:{key} has {len(words)} words; cut it, the full detail belongs in docs/PIPELINE.md"
