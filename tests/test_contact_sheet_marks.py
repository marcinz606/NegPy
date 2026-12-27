import numpy as np
import pytest

from negpy.services.export.contact_sheet import ContactSheetService, frame_windows, tile_rect
from negpy.services.export.contact_sheet_layout import MM_PER_INCH, plan_rows, plan_sheets
from negpy.services.export.contact_sheet_marks import (
    BOX,
    CIRCLE,
    CROSS,
    MARKS_KEY,
    MIN_CROP,
    SheetMark,
    _preview_coverage,
    load_marks,
    mark_seed,
    save_marks,
    turn_edges,
    valid_crop,
)
from negpy.services.export.contact_sheet_roll import SheetLook
from negpy.services.film_edge.geometry import SheetFormat, film_geometry

GEO = film_geometry(SheetFormat.FULL_FRAME, "6×6")
SCALE = 300 / MM_PER_INCH
GREY = np.full((200, 300, 3), 120, np.uint8)


class Repo:
    def __init__(self, store=None):
        self.data = {MARKS_KEY: store} if store is not None else {}

    def get_global_setting(self, key, default=None):
        return self.data.get(key, default)

    def save_global_setting(self, key, value):
        self.data[key] = value


def _render(marks, tile=GREY, turns=0, s=SCALE, rows=False):
    plan = plan_rows(120, 80, GEO, [1.5, 1.5]) if rows else plan_sheets(120, 80, GEO, 2)
    return plan, ContactSheetService.render_sheet(plan, 0, [tile, tile], [turns] * 2, s, SheetLook(), marks=marks)


def _red(image):
    r, g, b = (image[..., i].astype(int) for i in range(3))
    return (r > 150) & (g < 90) & (b < 90)


def _yellow(image):
    r, g, b = (image[..., i].astype(int) for i in range(3))
    return (r > 180) & (g > 150) & (b < 100)


def _bounds_mm(mask, s=SCALE):
    ys, xs = np.nonzero(mask)
    return np.array([np.percentile(xs, 2), np.percentile(ys, 2), np.percentile(xs, 98), np.percentile(ys, 98)]) / s


def test_an_unmarked_sheet_is_unchanged():
    _plan, plain = _render(())
    _plan, empty = _render((None, SheetMark()))
    assert np.array_equal(plain, empty)


@pytest.mark.parametrize("symbol,pencil,other", [(BOX, _yellow, _red), (CROSS, _red, _yellow)])
@pytest.mark.parametrize("rows", [False, True])
def test_a_symbol_marks_only_its_own_frame_in_its_color(symbol, pencil, other, rows):
    plan, image = _render((None, SheetMark(symbol, seed=3)), rows=rows)
    x, y, w, h = dict(frame_windows(plan, 0))[1]
    assert pencil(image).sum() > 1000 and not other(image).any()
    left, top, right, bottom = _bounds_mm(pencil(image))
    assert x - 2.5 < left < x + 0.2 * w and x + 0.8 * w < right < x + w + 2.5
    assert y - 2.5 < top < y + 0.25 * h and y + 0.75 * h < bottom < y + h + 2.5


@pytest.mark.parametrize("fmt", [SheetFormat.FULL_FRAME, SheetFormat.HALF_FRAME, SheetFormat.MEDIUM])
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("symbol", [BOX, CIRCLE])
def test_a_highlight_runs_outside_the_frame_and_leaves_the_picture_clear(symbol, fmt, seed):
    geo = film_geometry(fmt, "6×6")
    plan = plan_sheets(120, 120, geo, 1, False)
    tile = np.full((200, 300, 3), 120, np.uint8)
    image = ContactSheetService.render_sheet(plan, 0, [tile], [0], SCALE, SheetLook(), marks=(SheetMark(symbol, seed=seed),))
    x, y, w, h = dict(frame_windows(plan, 0))[0]
    x0, y0, x1, y1 = (round(v * SCALE) for v in (x, y, x + w, y + h))
    ink = _yellow(image)
    assert ink.sum() > 1000
    assert ink[y0:y1, x0:x1].sum() < 0.03 * ink.sum()


def test_a_mark_is_the_same_each_time_and_differs_between_frames():
    first, again, other = (_render((SheetMark(CROSS, seed=seed),))[1] for seed in (1, 1, 2))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_the_preview_and_the_export_agree_on_the_place():
    marks = (SheetMark(CROSS, seed=5),)
    small, large = _render(marks, s=5.0)[1], _render(marks)[1]
    assert _bounds_mm(_red(small), 5.0) == pytest.approx(_bounds_mm(_red(large)), abs=0.6)


def test_a_preview_draws_each_mark_once_at_any_scale_and_an_export_keeps_none():
    plan = plan_sheets(120, 80, GEO, 2)
    marks = (SheetMark(CIRCLE, (0.1, 0.1, 0.6, 0.6), seed=11), SheetMark(CROSS, seed=12))

    def render(draft):
        return ContactSheetService.render_sheet(plan, 0, [GREY, GREY], [0, 0], 8.0, SheetLook(), draft=draft, marks=marks)

    _preview_coverage.cache_clear()
    render(False)
    assert _preview_coverage.cache_info().currsize == 0
    first = render(True)
    assert np.array_equal(first, render(True))
    info = _preview_coverage.cache_info()
    assert (info.misses, info.hits) == (3, 3)


@pytest.mark.parametrize("k", range(4))
def test_turned_edges_follow_rot90_and_turn_back(k):
    image = np.zeros((100, 200), bool)
    image[10:40, 20:120] = True
    edges = (0.1, 0.1, 0.6, 0.4)
    ys, xs = np.nonzero(np.rot90(image, k))
    h, w = np.rot90(image, k).shape
    assert turn_edges(edges, k) == pytest.approx((xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h))
    assert turn_edges(turn_edges(edges, k), -k) == pytest.approx(edges)


@pytest.mark.parametrize(
    "shape,turns,rows", [((200, 300), 0, False), ((300, 200), 3, False), ((200, 200), 0, False), ((200, 300), 0, True)]
)
def test_crop_lines_land_on_the_picture(shape, turns, rows):
    crop = (0.2, 0.3, 0.7, 0.8)
    plan, image = _render((SheetMark(crop=crop, seed=1),), np.full((*shape, 3), 120, np.uint8), turns, rows=rows)
    x, y, w, h = tile_rect(shape, turns, dict(frame_windows(plan, 0))[0])
    x0, y0, x1, y1 = turn_edges(crop, turns)
    # The lines run past the corners, so the bounds sit a little outside the crop.
    assert _bounds_mm(_red(image)) == pytest.approx((x + x0 * w, y + y0 * h, x + x1 * w, y + y1 * h), abs=2.2)


def test_valid_crop_clamps_and_rejects():
    assert valid_crop([-0.5, 0.1, 0.5, 2]) == (0.0, 0.1, 0.5, 1.0)
    for bad in (None, "crop", [0, 0, 1], [0.5, 0, 0.51, 1], [0, 0, float("nan"), 1], [0, 0, True, 1]):
        assert valid_crop(bad) is None


def test_the_smallest_crop_survives_rounding():
    for i in range(1000):
        right = 0.3 + 0.0005 * i
        assert valid_crop([right - MIN_CROP, 0.2, right, 0.6]) is not None


def test_crop_lines_hold_only_while_the_print_does():
    repo = Repo()
    crop = (0.1, 0.1, 0.5, 0.5)
    save_marks(repo, {"a": SheetMark(BOX, crop), "b": SheetMark(crop=crop)}, {"a": "p1", "b": "p1"})
    assert load_marks(repo, {"a": "p1", "b": "p1"}) == {"a": SheetMark(BOX, crop), "b": SheetMark(crop=crop)}
    assert load_marks(repo, {"a": "p2", "b": "p2"}) == {"a": SheetMark(BOX)}


def test_a_save_keeps_other_frames_and_shares_a_fork():
    repo = Repo({"other": {"symbol": "box", "crop": None}, "gone": {"symbol": "box", "crop": None}})
    save_marks(repo, {"a#roll:7": SheetMark(CROSS, (0.1, 0.1, 0.5, 0.5)), "gone": None}, {"a#roll:7": "p", "gone": "p"})
    assert set(repo.data[MARKS_KEY]) == {"other", "a"}
    assert load_marks(repo, {"a": "p", "gone": "p"}) == {"a": SheetMark(CROSS, (0.1, 0.1, 0.5, 0.5))}
    assert load_marks(repo, {"a": "p"})["a"].seed == mark_seed("a#roll:7")


def test_a_damaged_entry_loads_as_no_mark():
    assert load_marks(Repo({"a": "box", "b": {"symbol": "blob", "crop": [1]}}), {"a": "p", "b": "p"}) == {}
    assert load_marks(Repo("broken"), {"a": "p"}) == {}
