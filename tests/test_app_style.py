"""The application style's deliberate deviations from Fusion."""

import sys

import pytest
from PyQt6.QtWidgets import QStyle, QStyleFactory

from negpy.desktop.main import _AppStyle


@pytest.fixture
def style(qapp):
    return _AppStyle("Fusion")


def test_tooltips_wait_longer_than_the_fusion_default(style):
    fusion = QStyleFactory.create("Fusion")
    fusion_default = fusion.styleHint(QStyle.StyleHint.SH_ToolTip_WakeUpDelay)
    wakeup = style.styleHint(QStyle.StyleHint.SH_ToolTip_WakeUpDelay)
    assert wakeup == _AppStyle._TOOLTIP_WAKEUP_MS
    assert wakeup > fusion_default


@pytest.mark.skipif(sys.platform != "darwin", reason="the hint is only overridden on macOS")
def test_no_mnemonic_underline_on_macos(style):
    """Qt puts the mnemonic in its own standard-button text ("&Yes"), but macOS binds no
    mnemonics — QKeySequence.mnemonic() is empty there — so Fusion's underline marks a key
    that cannot be pressed. The native style draws none; match it."""
    from PyQt6.QtGui import QKeySequence

    assert QKeySequence.mnemonic("&Yes").isEmpty(), "macOS bound a mnemonic; the underline may be honest now"
    assert style.styleHint(QStyle.StyleHint.SH_UnderlineShortcut) == 0


@pytest.mark.skipif(sys.platform == "darwin", reason="only macOS suppresses the underline")
def test_mnemonic_underline_kept_where_it_works(style):
    """Alt+letter is a real binding on Windows and Linux — do not take the cue away."""
    assert style.styleHint(QStyle.StyleHint.SH_UnderlineShortcut) != 0


def test_dock_and_splitter_grips_draw_no_fusion_dots(style):
    """Flush hairlines separate panes instead of Fusion's 6-dot splitter and dock grips."""
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QImage, QPainter
    from PyQt6.QtWidgets import QStyleOption

    img = QImage(32, 32, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    opt = QStyleOption()
    opt.rect = img.rect()
    painter = QPainter(img)
    style.drawPrimitive(QStyle.PrimitiveElement.PE_IndicatorDockWidgetResizeHandle, opt, painter)
    style.drawControl(QStyle.ControlElement.CE_Splitter, opt, painter)
    painter.end()
    assert all(img.pixel(x, y) == 0 for x in range(32) for y in range(32))
