"""The proof view: the current edit in the center and its alternatives around it, each a whole print."""

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Dict, List, Sequence, Tuple

from negpy.features.exposure.models import ExposureConfig
from negpy.features.exposure.placement import DENSITY_RANGE
from negpy.kernel.system.i18n import mark, tr

Slot = Tuple[float, float]  # (column, row) offset from the center, in cells
Rect = Tuple[float, float, float, float]  # x, y, width, height


class ProofKind(StrEnum):
    TONE = "tone"
    COLOR = "color"
    PAPER = "paper"
    PICK = "pick"


MEDIUM = 1
RING_CC_PER_UNIT = 20.0  # 1.0 on a filtration slider, see filtration_offsets
RING_STEPS_CC = (1.0, 2.0, 5.0)
TONE_STEPS = ((0.1, 5.0), (0.2, 10.0), (0.3, 20.0))  # (density, grade)
PICK_SCALES = (0.5, 1.0, 2.0)
RING_FIELDS = (("wb_magenta", "wb_yellow"), ("shadow_magenta", "shadow_yellow"), ("highlight_magenta", "highlight_yellow"))

_LARGER_BY = 1.1  # the least that one page size grows the cells of the one before
_FILTER_RANGE = (-1.0, 1.0)
_GRADE_RANGE = (50.0, 180.0)

# (magenta, yellow) steps per color. One filter comes before two, so at the end of a slider the
# cell that survives a duplicate carries the color it really moves toward.
_RING_MOVES = {"Y": (0, 1), "M": (1, 0), "G": (-1, 0), "B": (0, -1), "R": (1, 1), "C": (-1, -1)}
_HUE_NAMES = {
    "Y": mark("Yellow"),
    "M": mark("Magenta"),
    "G": mark("Green"),
    "B": mark("Blue"),
    "R": mark("Red"),
    "C": mark("Cyan"),
}
_RING_WIDE: Dict[str, Slot] = {"G": (-0.5, -1), "Y": (0.5, -1), "C": (-1, 0), "R": (1, 0), "B": (-0.5, 1), "M": (0.5, 1)}
_RING_TALL: Dict[str, Slot] = {"G": (-1, -0.5), "Y": (1, -0.5), "C": (-2, 0), "R": (2, 0), "B": (-1, 0.5), "M": (1, 0.5)}


@dataclass(frozen=True)
class ProofCell:
    label: str  # the name under the picture
    slot: Slot
    exposure: ExposureConfig
    hue: str = ""
    group: str = ""  # Paper Test Strip: the heading of its rows; `slot` is then its place in the group, and the group


def _step(value: float, by: float, bounds: Tuple[float, float]) -> float:
    # Under an auto the value is an offset, which can lie past the bounds; the step must not pull it back.
    return round(min(max(value + by, min(bounds[0], value)), max(bounds[1], value)), 6)


def _distinct(cells: Sequence[ProofCell]) -> List[ProofCell]:
    """The cells without those a slider's end makes equal to an earlier one."""
    seen: Dict[ExposureConfig, ProofCell] = {}
    for cell in cells:
        seen.setdefault(cell.exposure, cell)
    return list(seen.values())


def ring_cells(exposure: ExposureConfig, step: int, region: int) -> List[ProofCell]:
    """The six filtration steps of the color wheel, on the filters of one tonal range."""
    magenta, yellow = RING_FIELDS[region]
    size = RING_STEPS_CC[step] / RING_CC_PER_UNIT
    cells = [ProofCell(tr("Your edit"), (0, 0), exposure)]
    for hue, (m, y) in _RING_MOVES.items():
        moved = {field: _step(getattr(exposure, field), by * size, _FILTER_RANGE) for field, by in ((magenta, m), (yellow, y)) if by}
        cells.append(ProofCell(tr(_HUE_NAMES[hue]), _RING_WIDE[hue], replace(exposure, **moved), hue))
    return _distinct(cells)


def tone_cells(exposure: ExposureConfig, step: int) -> List[ProofCell]:
    """Density down the rows and grade across the columns, one step each way. A higher ISO-R is softer.
    The cells take no label: the view names each row and column once."""
    d_step, g_step = TONE_STEPS[step]
    cells = [ProofCell("", (0, 0), exposure)]
    for row, col in ((-1, 0), (0, -1), (0, 1), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        moved = {}
        if row:
            moved["density"] = _step(exposure.density, row * d_step, DENSITY_RANGE)
        if col:
            moved["grade"] = _step(exposure.grade, -col * g_step, _GRADE_RANGE)
        cells.append(ProofCell("", (col, row), replace(exposure, **moved)))
    return _distinct(cells)


def paper_cells(exposure: ExposureConfig, groups: Sequence[Tuple[str, Sequence[Tuple[str, str]]]]) -> List[ProofCell]:
    """One cell per (print stock, name) of each named group. A paper keeps its slot whichever one the edit
    is on; the edit's own comes first in the list, as the center of every proof does."""
    cells = [
        ProofCell(name, (column, row), replace(exposure, paper_profile=key), group=group)
        for row, (group, papers) in enumerate(groups)
        for column, (key, name) in enumerate(papers)
    ]
    return sorted(cells, key=lambda cell: cell.exposure.paper_profile != exposure.paper_profile)


def paper_order(cells: Sequence[ProofCell]) -> List[str]:
    """The papers as they follow each other on the page."""
    return [c.exposure.paper_profile for c in sorted(cells, key=lambda c: (c.slot[1], c.slot[0]))]


def in_order(cells: Sequence[ProofCell], order: Sequence[str]) -> List[ProofCell]:
    """The same papers in one run without groups. A paper that `order` does not name goes last."""
    papers = paper_order(cells)
    place = {key: i for i, key in enumerate(key for key in dict.fromkeys([*order, *papers]) if key in papers)}
    return [replace(c, slot=(place[c.exposure.paper_profile], 0), group="") for c in cells]


def put_at(order: Sequence[str], paper: str, place: int) -> List[str]:
    """`order` with one paper taken out and put back at `place`."""
    rest = [key for key in order if key != paper]
    return [*rest[:place], paper, *rest[place:]]


def pick_cells(exposure: ExposureConfig, left: ExposureConfig, right: ExposureConfig) -> List[ProofCell]:
    return [ProofCell(tr("Your edit"), (0, 0), exposure), ProofCell("A", (-1, 0), left), ProofCell("B", (1, 0), right)]


def cell_rects(slots: Sequence[Slot], aspect: float, width: float, height: float, gap: float, caption: float = 0) -> List[Rect]:
    """Equal cells of the print's aspect, as large as the area takes, each with `caption` free under it;
    empty when there is no room."""
    if not slots or aspect <= 0:
        return []
    reach_x, reach_y = (max(abs(s[axis]) for s in slots) for axis in (0, 1))
    w = min((width - 2 * reach_x * gap) / (2 * reach_x + 1), ((height - 2 * reach_y * gap) / (2 * reach_y + 1) - caption) * aspect)
    return _placed(slots, w, aspect, width, height, gap, caption)


def _placed(slots: Sequence[Slot], w: float, aspect: float, width: float, height: float, gap: float, caption: float) -> List[Rect]:
    """Cells `w` wide about the middle of an area."""
    h = w / aspect
    if w < 1 or h < 1:
        return []
    tall = h + caption
    return [(width / 2 + x * (w + gap) - w / 2, height / 2 + y * (tall + gap) - tall / 2, w, h) for x, y in slots]


def _wrapped(cells: Sequence[ProofCell], per_row: int) -> List[Slot]:
    """Slots of papers: each group on rows of its own, `per_row` at most, all from one left edge."""
    first_row, rows = {}, 0
    for group in sorted({c.slot[1] for c in cells}):
        first_row[group] = rows
        rows += -(-sum(c.slot[1] == group for c in cells) // per_row)
    columns = min(per_row, 1 + int(max(c.slot[0] for c in cells)))
    return [(c.slot[0] % per_row - (columns - 1) / 2, first_row[c.slot[1]] + c.slot[0] // per_row - (rows - 1) / 2) for c in cells]


def paper_pages(
    cells: Sequence[ProofCell], aspect: float, width: float, height: float, gap: float, caption: float = 0, bar: float = 0
) -> List[List[Rect]]:
    """The sizes of a page of papers: the largest cells that all fit the area, then larger ones with fewer to
    a row, up to one picture that fills the area. Those pages are taller than the area and leave `bar` free
    at the right for a scroll bar."""
    if not cells or aspect <= 0:
        return [[]]
    longest = 1 + int(max(c.slot[0] for c in cells))
    wraps = {n: _wrapped(cells, n) for n in range(1, longest + 1)}
    tries = [cell_rects(slots, aspect, width, height, gap, caption) for slots in wraps.values()]
    pages = [max(tries, key=lambda rects: rects[0][2] if rects else 0.0)]
    if not pages[0]:
        return pages
    for n, slots in reversed(wraps.items()):
        w = min((width - bar - (n - 1) * gap) / n, (height - caption) * aspect)
        if w >= pages[-1][0][2] * _LARGER_BY:
            rows = 1 + 2 * max(y for _x, y in slots)
            tall = rows * (w / aspect + caption + gap) - gap
            pages.append(_placed(slots, w, aspect, width - bar, tall, gap, caption))
    return pages


def layout(cells: Sequence[ProofCell], aspect: float, width: float, height: float, gap: float, caption: float = 0) -> List[Rect]:
    """`cell_rects` for the other proofs. The ring takes the arrangement that gives the larger cells."""
    rects = cell_rects([c.slot for c in cells], aspect, width, height, gap, caption)
    if any(c.hue for c in cells):
        tall = cell_rects([_RING_TALL.get(c.hue, c.slot) for c in cells], aspect, width, height, gap, caption)
        if tall and (not rects or tall[0][2] > rects[0][2]):
            return tall
    return rects


def neighbor(rects: Sequence[Rect], index: int, dx: int, dy: int) -> int:
    """The nearest cell on one side of a cell, or the cell itself where that side has none. A cell off
    the line counts double, so a row is walked to its end before another row is entered."""
    centers = [(x + w / 2, y + h / 2) for x, y, w, h in rects]
    x0, y0 = centers[index]
    best, nearest = index, float("inf")
    for i, (x, y) in enumerate(centers):
        ahead, aside = (x - x0) * dx + (y - y0) * dy, abs((x - x0) * dy + (y - y0) * dx)
        if ahead > 0.5 and ahead + 2 * aside < nearest - 0.5:
            best, nearest = i, ahead + 2 * aside
    return best


def clamp_pan(zoom: float, px: float, py: float) -> Tuple[float, float]:
    """Keep the picture over its whole cell. Pan is in cell sizes."""
    limit = max(0.0, (zoom - 1.0) / 2)
    return min(max(px, -limit), limit), min(max(py, -limit), limit)


def source_window(zoom: float, px: float, py: float) -> Rect:
    """The part of the picture every cell shows, as fractions of it."""
    size = 1.0 / zoom
    return 0.5 - size / 2 - px * size, 0.5 - size / 2 - py * size, size, size
