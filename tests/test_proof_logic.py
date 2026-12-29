"""Proof view: what each cell prints, where it sits, and which part of the picture it shows."""

from dataclasses import replace

import pytest

from negpy.features.exposure.models import ExposureConfig
from negpy.features.exposure.placement import DENSITY_RANGE
from negpy.features.proof.logic import (
    MEDIUM,
    cell_rects,
    clamp_pan,
    layout,
    neighbor,
    paper_cells,
    pick_cells,
    ring_cells,
    source_window,
    tone_cells,
)

BASE = replace(ExposureConfig(), density=1.0, grade=115.0, wb_magenta=0.1, wb_yellow=-0.1)


def _by_hue(cells):
    return {c.hue: c for c in cells[1:]}


def test_ring_steps_two_filters_around_the_current_edit():
    cells = ring_cells(BASE, MEDIUM, 0)
    assert cells[0].exposure == BASE and cells[0].slot == (0, 0)
    moved = {h: (round(c.exposure.wb_magenta - 0.1, 6), round(c.exposure.wb_yellow + 0.1, 6)) for h, c in _by_hue(cells).items()}
    assert moved == {"Y": (0, 0.1), "R": (0.1, 0.1), "M": (0.1, 0), "B": (0, -0.1), "C": (-0.1, -0.1), "G": (-0.1, 0)}


@pytest.mark.parametrize("step, units", [(0, 0.05), (1, 0.1), (2, 0.25)])
def test_ring_step_sizes(step, units):
    yellow = _by_hue(ring_cells(ExposureConfig(), step, 0))["Y"]
    assert yellow.exposure.wb_yellow == pytest.approx(units)


@pytest.mark.parametrize("region, field", [(1, "shadow_yellow"), (2, "highlight_yellow")])
def test_ring_range_moves_only_its_own_filters(region, field):
    yellow = _by_hue(ring_cells(BASE, MEDIUM, region))["Y"]
    assert yellow.exposure == replace(BASE, **{field: 0.1})


@pytest.mark.parametrize("aspect", [1.5, 0.66])
def test_ring_opposite_colors_sit_opposite(aspect):
    cells = ring_cells(BASE, MEDIUM, 0)
    at = {c.hue: (x + w / 2 - 700, y + h / 2 - 450) for c, (x, y, w, h) in zip(cells, layout(cells, aspect, 1400, 900, 6))}
    for a, b in ("CR", "GM", "YB"):
        assert at[a] == pytest.approx((-at[b][0], -at[b][1]))


def test_a_cell_equal_to_the_center_is_left_out():
    at_end = replace(BASE, wb_yellow=1.0, wb_magenta=0.0)
    assert set(_by_hue(ring_cells(at_end, MEDIUM, 0))) == {"M", "B", "C", "G"}
    assert len(tone_cells(replace(BASE, density=DENSITY_RANGE[1]), MEDIUM)) == 6


def test_no_two_cells_print_the_same():
    corner = replace(BASE, wb_yellow=1.0)
    exposures = [c.exposure for c in ring_cells(corner, MEDIUM, 0)]
    assert len(set(exposures)) == len(exposures)


def test_tone_up_is_lighter_and_right_is_harder():
    at = {c.slot: c.exposure for c in tone_cells(BASE, MEDIUM)}
    assert len(at) == 9
    assert at[(0, -1)].density == pytest.approx(0.8) and at[(0, 1)].density == pytest.approx(1.2)
    assert at[(1, 0)].grade == 105.0 and at[(-1, 0)].grade == 125.0
    assert (at[(1, -1)].density, at[(1, -1)].grade) == (pytest.approx(0.8), 105.0)


def _papers(*counts):
    return [(f"g{g}", [(f"p{g}.{i}", f"P{g}.{i}") for i in range(count)]) for g, count in enumerate(counts)]


def test_a_paper_keeps_its_place_whichever_one_the_edit_is_on():
    def places(key, aspect):
        cells = paper_cells(replace(BASE, paper_profile=key), _papers(4, 7, 2))
        assert cells[0].exposure.paper_profile == key
        return {c.exposure.paper_profile: rect for c, rect in zip(cells, layout(cells, aspect, 1200, 700, 6, 24))}

    for aspect in (0.66, 1.5):
        assert places("p0.0", aspect) == places("p1.4", aspect)


def test_each_group_of_papers_has_its_own_rows_and_a_wide_photo_shorter_ones():
    rows = {}
    for aspect in (0.66, 1.5):
        cells = paper_cells(BASE, _papers(4, 7, 2))
        rects = layout(cells, aspect, 1200, 700, 6, 24)
        at = {}
        for cell, (_, y, *_) in zip(cells, rects):
            at.setdefault(round(y), []).append(cell.group)
        assert all(len(set(groups)) == 1 for groups in at.values())
        rows[aspect] = [len(at[y]) for y in sorted(at)]
        left = min(x for x, *_ in rects)
        assert all(rect[0] == pytest.approx(left) for cell, rect in zip(cells, rects) if not cell.slot[0])
    assert rows == {0.66: [4, 7, 2], 1.5: [4, 4, 3, 2]}


def test_a_paper_of_another_mode_leaves_the_first_one_marked():
    cells = paper_cells(replace(BASE, paper_profile="gone"), _papers(1, 2))
    assert cells[0].exposure.paper_profile == "p0.0"


def test_pick_puts_the_center_between_the_two():
    left, right = replace(BASE, density=1.3), replace(BASE, density=0.7)
    cells = pick_cells(BASE, left, right)
    assert [(c.label, c.slot, c.exposure) for c in cells] == [("Your edit", (0, 0), BASE), ("A", (-1, 0), left), ("B", (1, 0), right)]


@pytest.mark.parametrize("aspect", [1.5, 1.0, 0.66, 3.0])
@pytest.mark.parametrize("size", [(1400, 900), (600, 1200)])
@pytest.mark.parametrize("caption", [0, 24])
def test_cells_and_their_names_fill_the_area_without_overlap(aspect, size, caption):
    for cells in (ring_cells(BASE, MEDIUM, 0), tone_cells(BASE, MEDIUM)):
        rects = layout(cells, aspect, *size, 6, caption)
        assert all(w / h == pytest.approx(aspect) for _, _, w, h in rects)
        rects = [(x, y, w, h + caption) for x, y, w, h in rects]
        for i, (x, y, w, h) in enumerate(rects):
            assert x >= -1e-6 and y >= -1e-6 and x + w <= size[0] + 1e-6 and y + h <= size[1] + 1e-6
            for x2, y2, w2, h2 in rects[:i]:
                assert x + w <= x2 + 1e-6 or x2 + w2 <= x + 1e-6 or y + h <= y2 + 1e-6 or y2 + h2 <= y + 1e-6


def test_no_cells_without_room():
    assert cell_rects([(0, 0), (1, 0)], 1.5, 0, 500, 6) == []
    assert cell_rects([(0, 0), (1, 0)], 1.5, 5, 5, 6) == []


def test_ring_arrangement_follows_the_print():
    cells = ring_cells(BASE, MEDIUM, 0)
    columns = [len({round(x) for x, *_ in layout(cells, aspect, 1400, 900, 6)}) for aspect in (1.5, 0.66)]
    assert columns == [5, 5]
    rows = [len({round(y) for _, y, *_ in layout(cells, aspect, 1400, 900, 6)}) for aspect in (1.5, 0.66)]
    assert rows == [3, 3]
    wide, tall = (layout(cells, aspect, 1400, 900, 6)[1:] for aspect in (1.5, 0.66))
    assert max(abs(y + h / 2 - 450) / h for _, y, _, h in wide) > 0.9 > max(abs(y + h / 2 - 450) / h for _, y, _, h in tall)


def _reached(rects) -> set:
    seen, todo = {0}, [0]
    while todo:
        at = todo.pop()
        for step in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            to = neighbor(rects, at, *step)
            if to not in seen:
                seen.add(to)
                todo.append(to)
    return seen


@pytest.mark.parametrize("aspect", [1.5, 1.0, 0.66])
def test_the_arrow_keys_reach_every_version(aspect):
    pick = pick_cells(BASE, replace(BASE, density=1.3), replace(BASE, density=0.7))
    proofs = [ring_cells(BASE, MEDIUM, 0), tone_cells(BASE, MEDIUM), pick]
    proofs += [paper_cells(BASE, _papers(*counts)) for counts in ((1,), (4, 7, 2), (1, 9), (1, 1, 12), (3, 3, 3))]
    for cells in proofs:
        assert _reached(layout(cells, aspect, 1400, 900, 6)) == set(range(len(cells)))


def test_an_arrow_goes_straight_first_and_stops_at_the_edge():
    cells = tone_cells(BASE, MEDIUM)
    rects = layout(cells, 1.5, 1400, 900, 6)
    right = neighbor(rects, 0, 1, 0)
    assert cells[right].slot == (1, 0) and neighbor(rects, right, 1, 0) == right
    assert cells[neighbor(rects, right, 0, -1)].slot == (1, -1)


def test_the_ring_names_its_colors_in_full():
    assert [c.label for c in ring_cells(BASE, MEDIUM, 0)] == ["Your edit", "Yellow", "Magenta", "Green", "Blue", "Red", "Cyan"]


def test_view_shows_the_whole_print_at_fit_and_never_leaves_it():
    assert source_window(1.0, 0.0, 0.0) == (0, 0, 1, 1)
    assert clamp_pan(1.0, 0.3, 0.3) == (0, 0)
    px, py = clamp_pan(4.0, 9.0, -9.0)
    x, y, w, h = source_window(4.0, px, py)
    assert (x, y, w, h) == pytest.approx((0.0, 0.75, 0.25, 0.25))


@pytest.mark.parametrize("density", [DENSITY_RANGE[1] + 0.082, DENSITY_RANGE[0] - 0.2])
def test_an_offset_past_the_sliders_end_never_steps_back(density):
    """Under Auto Density the stored value is an offset, which can lie outside the slider's range."""
    for cell in tone_cells(replace(BASE, density=density), MEDIUM):
        assert (cell.exposure.density - density) * cell.slot[1] >= 0
