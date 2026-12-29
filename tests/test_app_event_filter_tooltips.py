from PyQt6.QtWidgets import QLabel, QPushButton

from negpy.desktop.main import AppEventFilter
from negpy.desktop.view.shortcut_registry import tooltip_with_shortcut
from negpy.desktop.view.styles.templates import header_button, icon_button, tool_toggle, wrap_tooltip
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice, ToggleMenuButton


def _installed(qapp):
    guard = AppEventFilter(qapp)
    qapp.installEventFilter(guard)
    return guard


def test_a_plain_tooltip_wraps_and_keeps_its_line_breaks(qapp):
    guard = _installed(qapp)
    try:
        label = QLabel()
        label.setToolTip("Filter the sheet.\nFields: film & camera")
        assert label.toolTip() == "<qt>Filter the sheet.<br>Fields: film &amp; camera</qt>"
    finally:
        qapp.removeEventFilter(guard)


def test_an_icon_only_button_is_named_after_its_tooltip(qapp):
    guard = _installed(qapp)
    try:
        icon_btn = QPushButton()
        icon_btn.setToolTip("Hot Folder: load new images as they appear")
        assert icon_btn.accessibleName() == "Hot Folder"

        dash_btn = QPushButton()
        dash_btn.setToolTip("Hot Folder — load new images as they appear")
        assert dash_btn.accessibleName() == "Hot Folder"

        chip_btn = QPushButton()
        chip_btn.setToolTip(wrap_tooltip(tooltip_with_shortcut("Undo", "undo")))
        assert chip_btn.accessibleName() == "Undo"

        text_btn = QPushButton("Scan")
        text_btn.setToolTip("Scan the selected frames")
        assert text_btn.accessibleName() == ""
    finally:
        qapp.removeEventFilter(guard)


def test_control_factories_strip_shortcut_markup_and_detail_from_accessible_names(qapp):
    from PyQt6.QtGui import QIcon

    guard = _installed(qapp)
    try:
        undo_tip = tooltip_with_shortcut("Undo: step back one edit", "undo")
        assert icon_button("ph.arrow-u-up-left", undo_tip).accessibleName() == "Undo"
        assert tool_toggle("ph.arrow-u-up-left", "", undo_tip).accessibleName() == "Undo"
        assert header_button(QIcon(), undo_tip).accessibleName() == "Undo"
        assert ToggleMenuButton("ph.magic-wand", "", undo_tip).accessibleName() == "Undo"

        seg = SegmentedChoice(
            (("np.film-strip", "Negative"), ("ph.image", "Print")),
            tooltip_with_shortcut("Curve view: choose what the plot shows", "toggle_parade_overlay"),
            icon_only=(0, 1),
        )
        assert seg.accessibleName() == "Curve view"
        assert seg.accessibleDescription() == "Negative"
        seg.setCurrentIndex(1)
        assert seg.accessibleDescription() == "Print"
    finally:
        qapp.removeEventFilter(guard)
