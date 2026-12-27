from PyQt6.QtWidgets import QHBoxLayout, QVBoxLayout

from conftest import FakeController, FakeRepo
from negpy.desktop.view.sidebar.controls_panel import ControlsPanel
from negpy.desktop.view.sidebar.right_panel import RightPanel
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import CollapsibleSection
from negpy.desktop.view.widgets.sliders import CompactSlider, SliderGroup


def test_no_row_holds_two_sliders(qapp):
    panel = ControlsPanel(FakeController(FakeRepo()))
    # Cards sit in RightPanel's pages, not under the panel.
    sections = [v for v in vars(panel).values() if isinstance(v, CollapsibleSection)]
    assert len(sections) > 10
    crowded = []
    for section in sections:
        for row in section.findChildren(QHBoxLayout):
            items = [row.itemAt(i).widget() for i in range(row.count())]
            sliders = [w for w in items if isinstance(w, CompactSlider)]
            if len(sliders) > 1:
                crowded.append([s.label.text() for s in sliders])
    assert crowded == []


def test_consecutive_sliders_in_a_card_sit_at_one_spacing(qapp):
    panel = RightPanel(FakeController(FakeRepo()))
    pairs, uneven = 0, []
    for section in panel.findChildren(CollapsibleSection):
        for column in section.findChildren(QVBoxLayout):
            rows = [column.itemAt(i).widget() for i in range(column.count())]
            for above, below in zip(rows, rows[1:]):
                if isinstance(above, CompactSlider) and isinstance(below, (CompactSlider, SliderGroup)):
                    pairs += 1
                    if column.spacing() != THEME.space_sm:
                        uneven.append((section.title_label.text(), above.label.text()))
    assert pairs > 20
    assert uneven == []
