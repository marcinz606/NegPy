"""The app's icons are one family, Phosphor: "ph." from qtawesome, and "np." for what its version lacks
or draws differently (media/icons/negpy-icons.ttf, built by scripts/build_icon_font.py)."""

import qtawesome as qta
from PyQt6.QtGui import QRawFont
from qtawesome import iconic_font

from negpy.kernel.system.paths import get_resource_path


class _OutlineFont(QRawFont):
    """Before it draws a shape, qtawesome reads the font's whole outline table, only to see that there is
    one. Both fonts have it, and Phosphor's 1.4 MB took longer to copy than the icon to draw."""

    def fontTable(self, tag):
        return b"glyf" if tag == "glyf" and self.isValid() else super().fontTable(tag)


def load_icons() -> None:
    """Make the "np." icons known to qtawesome and size both fonts alike. Needs a QApplication."""
    font = ("np", "negpy-icons.ttf", "negpy-icons.json", get_resource_path("media/icons"))
    qta.load_font(*font)
    # When the system's font list changes, Qt can drop all of them, and qtawesome loads back only these.
    if font not in qta._BUNDLED_FONTS:
        qta._BUNDLED_FONTS += (font,)
    # qtawesome draws an em at 7/8 of the icon's box. These drawings carry their own margin, so the em
    # fills the box, and a line is one whole pixel wide at 16 px. Drawn as text, macOS would thicken some
    # lines of an icon and thin others, by the direction of each outline.
    qta.set_defaults(scale_factor=8 / 7, draw="path")
    iconic_font.QRawFont = _OutlineFont


def small(icon_name: str) -> str:
    """The heavier drawing, for an icon of 14 px or less: its lines come out as thick as a larger icon's."""
    return icon_name if icon_name.endswith(("-bold", "-fill")) else f"{icon_name}-bold"
