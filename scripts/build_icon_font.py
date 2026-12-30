"""Build media/icons/negpy-icons.ttf, the icons that qtawesome's Phosphor 1.3 lacks or draws differently.

    uv run --with fonttools python scripts/build_icon_font.py

One glyph per file in scripts/icons, named after it and used in the app as "np.<name>". Each icon has a
regular and a "-bold" drawing, or one "-fill" drawing for every size. The filled files are Phosphor 2.1
(MIT, scripts/icons/LICENSE), except film-roll, film-strip-fill and cursor-click, which are "film",
"filmstrip" and "cursor-default-click" from Material Design Icons (Apache 2.0), pen-nib-fill, which is
"pen-nib" from Font Awesome Free 5 (CC BY 4.0), and barcode, braille, broom, dots, dots-vertical,
frame-split, gradient-square, histogram, pages-plus, phone, squares-nine, test-tubes, tones-reversed, tools,
vignette and yin-yang. Those and the stroked files are NegPy's own, on the same 256 grid, with the same 16
and 24 unit lines. Only grid-nine-bold and lens-bold have 18, since their many lines would look too heavy.
"""

import json
import re
from pathlib import Path

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.svgLib.path import parse_path
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPainterPath, QPainterPathStroker

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "scripts" / "icons"
OUT = ROOT / "media" / "icons"
# qtawesome's Phosphor font has the same em and line box, so both land on the same pixels.
EM = 1024
GRID = 256
FIRST_CODE = 0xE000


def outline(svg: str) -> RecordingPen:
    """The file's shape as filled contours."""
    pen = RecordingPen()
    for path in re.findall(r' d="([^"]+)"', svg):
        parse_path(path, pen)
    width = re.search(r'stroke-width="(\d+)"', svg)
    return pen if width is None else _stroked(pen, int(width[1]))


def _stroked(lines: RecordingPen, width: int) -> RecordingPen:
    path = QPainterPath()
    for op, points in lines.value:
        flat = [v for point in points for v in point]
        if op == "moveTo":
            path.moveTo(*flat)
        elif op == "lineTo":
            path.lineTo(*flat)
        elif op == "curveTo":
            path.cubicTo(*flat)
        elif op == "closePath":
            path.closeSubpath()
    stroker = QPainterPathStroker()
    stroker.setWidth(width)
    stroker.setCapStyle(Qt.PenCapStyle.RoundCap)
    stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    stroker.setCurveThreshold(0.02)
    shape = stroker.createStroke(path).simplified()

    pen, open_contour, i = RecordingPen(), False, 0
    while i < shape.elementCount():
        e = shape.elementAt(i)
        if e.type == QPainterPath.ElementType.MoveToElement:
            if open_contour:
                pen.closePath()
            pen.moveTo((e.x, e.y))
            open_contour = True
        elif e.type == QPainterPath.ElementType.LineToElement:
            pen.lineTo((e.x, e.y))
        else:
            pen.curveTo(*((p.x, p.y) for p in (shape.elementAt(i + k) for k in range(3))))
            i += 2
        i += 1
    if open_contour:
        pen.closePath()
    return pen


def main() -> None:
    drawings = {path.stem: outline(path.read_text(encoding="utf-8")) for path in sorted(SOURCES.glob("*.svg"))}
    scale = EM / GRID
    glyphs = {".notdef": TTGlyphPen(None).glyph()}
    for name, drawing in sorted(drawings.items()):
        pen = TTGlyphPen(None)
        drawing.replay(TransformPen(Cu2QuPen(pen, max_err=0.5), (scale, 0, 0, -scale, 0, EM)))
        glyphs[name] = pen.glyph()
    codes = {name: FIRST_CODE + i for i, name in enumerate(sorted(drawings))}

    font = FontBuilder(EM, isTTF=True)
    font.setupGlyphOrder(list(glyphs))
    font.setupCharacterMap({code: name for name, code in codes.items()})
    font.setupGlyf(glyphs)
    font.setupHorizontalMetrics({name: (EM, getattr(glyph, "xMin", 0)) for name, glyph in glyphs.items()})
    font.setupHorizontalHeader(ascent=EM, descent=0)
    names = {"familyName": "NegPy Icons", "styleName": "Regular", "uniqueFontIdentifier": "NegPy Icons Regular"}
    font.setupNameTable({**names, "fullName": "NegPy Icons Regular", "version": "Version 1.0", "psName": "NegPyIcons-Regular"})
    font.setupOS2(sTypoAscender=EM, sTypoDescender=0, usWinAscent=EM, usWinDescent=0)
    font.setupPost()
    # The same sources give the same bytes.
    font.font["head"].created = font.font["head"].modified = 0
    font.font.recalcTimestamp = False
    font.save(OUT / "negpy-icons.ttf")
    charmap = json.dumps({name: f"0x{code:x}" for name, code in codes.items()}, indent=1)
    (OUT / "negpy-icons.json").write_text(charmap + "\n", encoding="utf-8")
    print(f"{len(codes)} glyphs")


if __name__ == "__main__":
    main()
