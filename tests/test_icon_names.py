"""Every icon name in the source draws something: qtawesome raises on an unknown one only when it is used."""

import re
from pathlib import Path

import pytest
import qtawesome as qta
from PyQt6.QtCore import qInstallMessageHandler
from PyQt6.QtGui import QFontDatabase

from negpy.desktop.main import _filter_qt_messages
from negpy.desktop.view.styles.icons import small

ROOT = Path(__file__).resolve().parents[1]
ICON = re.compile(r"""["']((?:ph|np)\.[a-z0-9-]+)["']""")
# Also a name that is put together while the app runs, such as f"fa5s.chevron-{side}".
OTHER_FAMILY = re.compile(r"""["'](?:fa|fa5|fa5s|fa5r|fa5b|fa6|fa6s|fa6r|fa6b|mdi|mdi6|ri|msc|ei)\.[a-z0-9{]""")


def _names() -> list[tuple[Path, str]]:
    return [
        (path.relative_to(ROOT), name)
        for path in sorted((ROOT / "negpy").rglob("*.py"))
        for name in sorted(set(ICON.findall(path.read_text(encoding="utf-8"))))
    ]


def test_every_icon_name_draws_something(qapp):
    unknown, blank = [], []
    for path, name in _names():
        for drawing in (name, small(name)):
            try:
                image = qta.icon(drawing, color="#ffffff").pixmap(16, 16).toImage()
            except Exception:
                unknown.append(f"{path}: {drawing}")
                continue
            if not any(image.pixelColor(x, y).alpha() for x in range(image.width()) for y in range(image.height())):
                blank.append(f"{path}: {drawing}")
    assert unknown == []
    assert blank == []


def test_every_icon_is_from_the_one_family():
    """Two icon sets side by side differ in line weight, size and fill."""
    assert [path.name for path in (ROOT / "negpy").rglob("*.py") if OTHER_FAMILY.search(path.read_text(encoding="utf-8"))] == []


def test_own_icons_survive_a_font_reset(qapp):
    """Qt can drop an app's fonts when the system's font list changes. qtawesome then starts over."""

    def drawn():
        return qta.icon("np.broom", color="#ffffff").pixmap(16, 16).toImage()

    before = drawn()
    QFontDatabase.removeAllApplicationFonts()
    assert drawn() == before


def test_the_lines_of_an_icon_are_equally_thick(qapp):
    """macOS thickens text by the direction of its outlines, and the two bars of "equals" run opposite ways."""
    image = qta.icon("ph.equals", color="#ffffff").pixmap(32, 32).toImage()
    middle = image.height() // 2
    upper, lower = (
        sum(image.pixelColor(x, y).alpha() for x in range(image.width()) for y in rows)
        for rows in (range(middle), range(middle, image.height()))
    )
    assert abs(upper - lower) < 0.05 * upper


@pytest.mark.parametrize("prefix", ["ph", "np"])
def test_drawing_an_icon_does_not_copy_its_font(qapp, prefix):
    """qtawesome asks for this table before each drawing. A copy of Phosphor's is 1.4 MB."""
    font = qta._instance().rawfont(prefix, 16)
    assert 0 < len(font.fontTable("glyf")) < 100
    # A font that did not load has to say so, or qtawesome does not fall back to drawing text.
    assert not type(font)().fontTable("glyf")


def test_an_icon_without_a_size_prints_no_warnings(qapp, capsys):
    """A button can be painted before its first layout. Qt's warnings about that would fill the terminal."""
    previous = qInstallMessageHandler(_filter_qt_messages)
    try:
        qta.icon("ph.x", color="#ffffff").pixmap(0, 0)
    finally:
        qInstallMessageHandler(previous)
    assert capsys.readouterr().err == ""
