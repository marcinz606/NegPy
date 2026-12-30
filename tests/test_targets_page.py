"""The targets page: what its sliders do to the targets and to its photos, and how it opens and closes."""

import gc
import itertools
import math
import sys
import time
from contextlib import nullcontext, suppress
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSize, QSizeF, Qt
from PyQt6.QtGui import (
    QContextMenuEvent,
    QFontMetricsF,
    QIcon,
    QImage,
    QMouseEvent,
    QNativeGestureEvent,
    QPainter,
    QPixmap,
    QPointingDevice,
    QWheelEvent,
)
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QLabel, QStyle

from negpy.desktop import controller
from negpy.desktop.controller import AppController
from negpy.desktop.session import DesktopSessionManager, ToolMode
from negpy.desktop.targets_page import MOST_PHOTOS, SamplePhoto, TargetsPage
from negpy.desktop.view.canvas import targets_view
from negpy.desktop.view.canvas.targets_view import photo_rects
from negpy.desktop.view.keyboard_shortcuts import _FOR_FRAMES_OR_SELECTION, _FOR_THE_SELECTION
from negpy.desktop.view.sidebar.targets import TargetsCard
from negpy.desktop.view.widgets.carried_photo import Carried
from negpy.desktop.view.widgets.command_palette import CommandPalette
from negpy.desktop.view.widgets.sub_tabs import PageScroll
from negpy.desktop.workers import target_samples
from negpy.desktop.workers.render import BatchOrientResult
from negpy.desktop.workers.target_samples import SampleFrame
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure import models as exposure_models
from negpy.features.exposure.models import DEFAULT_TARGETS, EXPOSURE_CONSTANTS, TUNABLE_TARGETS, apply_targets
from negpy.features.proof.logic import ProofKind
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.assets.thumbnails import asset_thumbnail_key
from negpy.services.rendering.preview_manager import PreviewManager

DENSITY, SHADOW_HOLD = "anchor_target_density", "shadow_hold_strength"
DISPLAY = ("Adobe RGB", None, None)


@pytest.fixture(autouse=True)
def _factory_targets():
    yield
    apply_targets(dict(DEFAULT_TARGETS))


def _live() -> dict:
    return {key: EXPOSURE_CONSTANTS[key] for key in TUNABLE_TARGETS}


def _picture(shade: int) -> QImage:
    image = QImage(6, 4, QImage.Format.Format_RGB888)
    image.fill(shade * 0x010101)
    return image


def _frame(file_hash, name="", auto=True):
    config = WorkspaceConfig()
    config = replace(config, exposure=replace(config.exposure, auto_exposure=auto, auto_normalize_contrast=auto))
    return SampleFrame(name, {"name": f"{file_hash}.tif", "hash": file_hash}, config, _picture(200))


class Prints(target_samples.QObject):
    """TargetSamples whose prints the test hands in."""

    printed = target_samples.pyqtSignal(int, int, list)
    failed = target_samples.pyqtSignal(int)

    def __init__(self, auto=(True, True)):
        super().__init__()
        self.frames = [_frame(name, name, on) for name, on in zip(("Bright scene", "Dark scene"), auto)]
        self.asked, self.targets, self.stopped = [], [], False
        self.added, self.dropped, self.resting = [], [], []

    def request(self, auto, display):
        self.asked.append((auto, display))
        self.targets.append(_live())
        return len(self.asked)

    def add(self, frame):
        self.added.append(frame)
        return len(self.frames) + len(self.added) - 1

    def drop(self, key):
        self.dropped.append(key)

    def rest(self, key):
        self.resting.append(key)

    def wake(self, key):
        self.resting.remove(key)

    def stop(self, wait=False):
        self.stopped = True

    def give(self, *shades):
        for i, shade in enumerate(shades):
            self.printed.emit(i, len(self.asked), [_picture(shade)])


@pytest.fixture
def prints(qapp):
    return Prints()


@pytest.fixture
def page(prints):
    page = TargetsPage(prints, DISPLAY)
    prints.give(10, 20)
    return page


def _notes(page):
    return [photo.unchanged for photo in page.photos]


# --- the page ---


def test_a_move_sets_the_live_targets_before_the_photos_print(page, prints):
    page.move(DENSITY, 0.9)
    assert _live()[DENSITY] == prints.targets[-1][DENSITY] == 0.9
    assert len(prints.asked) == 2


def test_the_same_value_again_prints_nothing(page, prints):
    page.move(DENSITY, 0.9)
    page.move(DENSITY, 0.9)
    assert len(prints.asked) == 2


def test_the_thumbnail_stands_in_until_the_first_print(prints):
    page = TargetsPage(prints, DISPLAY)
    assert [photo.levels[0] for photo in page.photos] == [_picture(200)] * 2
    prints.give(10)
    assert [photo.levels[0] for photo in page.photos] == [_picture(10), _picture(200)]


def test_a_photo_the_slider_leaves_alone_says_so(page, prints):
    page.move(SHADOW_HOLD, 0.9)
    prints.give(10, 60)
    assert _notes(page) == [True, False]
    page.move(SHADOW_HOLD, 1.0)
    prints.give(70, 20)
    assert _notes(page) == [False, True]


def test_a_slider_back_at_its_start_says_nothing(page, prints):
    page.move(SHADOW_HOLD, 0.9)
    prints.give(10, 20)
    page.move(SHADOW_HOLD, DEFAULT_TARGETS[SHADOW_HOLD])
    assert _notes(page) == [False, False]
    prints.give(10, 20)
    assert _notes(page) == [False, False]


def test_the_next_slider_is_compared_with_where_the_last_one_left_off(page, prints):
    page.move(DENSITY, 0.9)
    prints.give(30, 40)
    page.move(SHADOW_HOLD, 0.9)
    prints.give(30, 40)
    assert _notes(page) == [True, True]


def test_a_late_print_of_an_older_request_gives_no_verdict(page, prints):
    page.move(SHADOW_HOLD, 0.9)
    old = len(prints.asked)
    page.move(SHADOW_HOLD, 1.0)
    prints.printed.emit(0, old, [_picture(10)])
    assert _notes(page) == [False, False]


def test_a_slider_moved_before_the_photos_are_ready_claims_nothing(prints):
    page = TargetsPage(prints, DISPLAY)
    page.move(SHADOW_HOLD, 0.9)
    prints.give(200, 200)
    assert _notes(page) == [False, False]


def test_a_photo_behind_on_its_print_is_no_measure_for_the_next_slider(page, prints):
    page.move(DENSITY, 0.9)
    page.move(SHADOW_HOLD, 0.9)
    prints.give(10, 20)
    assert _notes(page) == [False, False]


def test_moving_a_slider_ends_without_auto(page, prints):
    moved = []
    page.moved.connect(lambda: moved.append(page.without_auto))
    page.set_without_auto(True)
    assert prints.asked[-1][0] is False
    prints.give(1, 2)
    count = len(prints.asked)
    page.move(DENSITY, 0.9)
    assert [auto for auto, _ in prints.asked[count:]] == [True]
    assert moved == [True, False]
    prints.give(1, 2)
    assert _notes(page) == [False, False]


def test_new_colors_print_again_and_claim_nothing(page, prints):
    page.move(SHADOW_HOLD, 0.9)
    prints.give(10, 20)
    page.set_display(("sRGB", None, None))
    assert prints.asked[-1] == (True, ("sRGB", None, None))
    prints.give(10, 20)
    assert _notes(page) == [False, False]
    count = len(prints.asked)
    page.set_display(("sRGB", None, None))
    assert len(prints.asked) == count


def test_undo_takes_back_one_drag_at_a_time_and_a_restore_as_one(page):
    for value in (0.8, 0.9):
        page.move(DENSITY, value)
    page.commit()
    page.move(SHADOW_HOLD, 0.9)
    page.commit()
    page.commit()  # a release that moved nothing is no step
    page.restore_defaults()
    assert page.at_defaults and _live() == DEFAULT_TARGETS
    page.undo()
    assert (_live()[DENSITY], _live()[SHADOW_HOLD]) == (0.9, 0.9)
    page.undo()
    assert (_live()[DENSITY], _live()[SHADOW_HOLD]) == (0.9, DEFAULT_TARGETS[SHADOW_HOLD])
    page.undo()
    assert _live() == DEFAULT_TARGETS and not page.changed
    page.undo()
    assert _live() == DEFAULT_TARGETS


def test_restore_defaults_prints_once_and_clears_the_notes(page, prints):
    page.move(SHADOW_HOLD, 0.9)
    prints.give(10, 20)
    count = len(prints.asked)
    page.restore_defaults()
    assert len(prints.asked) == count + 1 and _notes(page) == [False, False]
    prints.give(10, 20)
    assert _notes(page) == [False, False]


@pytest.mark.parametrize("keep", (True, False))
def test_closing_stops_the_prints_and_cancel_brings_the_targets_back(qapp, prints, keep):
    apply_targets(dict(DEFAULT_TARGETS, **{DENSITY: 0.6}))
    page = TargetsPage(prints, DISPLAY)
    page.move(DENSITY, 0.9)
    page.close(keep)
    assert prints.stopped
    assert _live()[DENSITY] == (0.9 if keep else 0.6)


# --- the card ---


@pytest.fixture
def card(page, qapp):
    card = TargetsCard(page)
    card.resize(420, card.sizeHint().height())
    card.show()
    qapp.processEvents()
    yield card
    card.deleteLater()


def test_every_target_has_a_slider_that_shows_its_value(prints):
    apply_targets(dict(DEFAULT_TARGETS, auto_grade_strength=0.55, shadow_hold_strength=0.0, **{DENSITY: 0.65}))
    card = TargetsCard(TargetsPage(prints, DISPLAY))
    assert set(card.sliders) == set(TUNABLE_TARGETS)
    assert card.sliders[DENSITY].value() == pytest.approx(0.65)
    assert card.sliders["auto_grade_strength"].value() == pytest.approx(55.0)
    assert card.sliders[SHADOW_HOLD].spin.text() == "Off"
    assert card.sliders["highlight_hold_density"].spin.text() != "Off"
    card.sliders[SHADOW_HOLD].setValue(0.4)
    assert card.sliders[SHADOW_HOLD].value() == pytest.approx(0.4)
    assert "%" not in card.sliders[SHADOW_HOLD].spin.text()  # as Highlight Hold


def test_a_percent_slider_moves_its_target_as_a_fraction(card, page):
    slider = card.sliders["auto_grade_strength"]
    slider.spin.setValue(60)
    slider._on_max_wait()
    assert page.values["auto_grade_strength"] == pytest.approx(0.6)  # while it moves
    slider.spin.setValue(70)
    slider.slider.sliderReleased.emit()
    assert page.values["auto_grade_strength"] == pytest.approx(0.7)


@pytest.mark.parametrize("key", DEFAULT_TARGETS)
def test_a_double_click_goes_to_the_factory_value_not_the_opened_one(prints, key):
    default, (low, high) = DEFAULT_TARGETS[key], TUNABLE_TARGETS[key]
    apply_targets({**DEFAULT_TARGETS, key: high if default < (low + high) / 2 else low})
    page = TargetsPage(prints, DISPLAY)
    TargetsCard(page).sliders[key].mouseDoubleClickEvent(None)
    assert page.values[key] == pytest.approx(default)


def test_a_quick_release_keeps_the_value_the_slider_stopped_at(card, page, prints):
    """The last step of a drag can come with the release, which sends no change of its own."""
    slider = card.sliders[DENSITY]
    slider.spin.setValue(0.8)
    slider._on_max_wait()
    slider.spin.setValue(0.95)
    slider.slider.sliderReleased.emit()
    assert page.values[DENSITY] == pytest.approx(0.95)
    # A pause before the release sends the value first, and the release repeats it.
    slider.spin.setValue(1.0)
    slider._on_trailing()
    count = len(prints.asked)
    slider.slider.sliderReleased.emit()
    assert len(prints.asked) == count
    page.undo()
    assert slider.value() == pytest.approx(0.95)


def test_the_sliders_follow_undo_and_restore(card, page):
    card.sliders["auto_grade_strength"].spin.setValue(70)
    card.sliders["auto_grade_strength"].slider.sliderReleased.emit()
    page.restore_defaults()
    assert card.sliders["auto_grade_strength"].value() == pytest.approx(DEFAULT_TARGETS["auto_grade_strength"] * 100)
    page.undo()
    assert card.sliders["auto_grade_strength"].value() == pytest.approx(70)


def test_each_end_of_a_slider_is_named_under_that_end_of_its_line(card):
    from negpy.desktop.view.widgets.sliders import PillSlider

    rows = [layout for layout in card.layout().children() if layout.count() == 2]
    assert len(rows) == len(TUNABLE_TARGETS)
    for row in rows:
        slider, words = row.itemAt(0).widget(), row.itemAt(1).widget()
        low, high = words.findChildren(QLabel)
        assert low.text() and high.text()
        line = slider.slider
        assert low.mapTo(card, low.rect().topLeft()).x() == line.mapTo(card, line.rect().topLeft()).x() + PillSlider.END_WIDTH
        assert high.mapTo(card, high.rect().topRight()).x() == line.mapTo(card, line.rect().topRight()).x() - PillSlider.END_WIDTH
    assert card.sliders[DENSITY].slider.accessibleDescription() == "Brighter, Darker"


@pytest.mark.parametrize("auto, words", [((False, True), "all your rolls"), ((False, False), "Auto Grade are off")])
def test_the_card_says_what_the_targets_reach(qapp, auto, words):
    card = TargetsCard(TargetsPage(Prints(auto), DISPLAY))
    assert words in " ".join(label.text() for label in card.findChildren(QLabel))


# --- where the photos lie ---


@pytest.mark.parametrize(
    "size, rows",
    [((1600, 1000), [(0, 1), (2, 3)]), ((2400, 500), [(0, 1, 2, 3)]), ((400, 1600), [(0,), (1,), (2,), (3,)])],
)
def test_the_photos_take_the_shape_of_the_canvas(size, rows):
    rects = photo_rects([QSizeF(3, 2)] * 4, *size, 12, 24)
    lines = sorted({rect.bottom() for rect in rects})
    assert [tuple(i for i, rect in enumerate(rects) if rect.bottom() == line) for line in lines] == rows


@pytest.mark.parametrize("count", (0, 1, 2, 3, 4))
def test_no_photo_or_caption_is_cut_off_or_covered(count):
    shapes = [QSizeF(3, 2), QSizeF(2, 3), QSizeF(1, 1), QSizeF(12, 5)][:count]
    rects = photo_rects(shapes, 900, 700, 12, 24)
    assert len(rects) == count
    reach = [rect.adjusted(0, 0, 0, 24) for rect in rects]
    assert all(QRectF(0, 0, 900.001, 700.001).contains(rect) for rect in reach)
    assert not any(a.intersects(b) for i, a in enumerate(reach) for b in reach[:i])
    for rect, shape in zip(rects, shapes):
        assert rect.width() / rect.height() == pytest.approx(shape.width() / shape.height())
    if rects:
        whole = rects[0].united(rects[-1])
        for rect in reach:
            whole = whole.united(rect)
        assert (whole.center().x(), whole.center().y()) == pytest.approx((450, 350))


def _in_rows(shapes, width, height):
    """How many photos each row has."""
    bottoms = [round(rect.bottom()) for rect in photo_rects(shapes, width, height, 12, 24)]
    return [bottoms.count(bottom) for bottom in sorted(set(bottoms))]


@pytest.mark.parametrize(("width", "height"), [(1976, 1090), (1976, 800), (980, 630), (1200, 1200)])
def test_four_photos_are_two_by_two(width, height):
    """Three and one have the same size as two and two when the height sets it."""
    upright, wide = QSizeF(4, 5), QSizeF(5, 4)
    assert _in_rows([upright, wide, wide, wide], width, height) == [2, 2]
    assert _in_rows([wide] * 4, width, height) == [2, 2]


def test_a_low_page_has_its_four_photos_in_a_line():
    assert _in_rows([QSizeF(3, 2)] * 4, 1976, 400) == [4]


@pytest.mark.parametrize("count", range(1, 9))
def test_no_row_could_give_its_place_to_a_hole(count):
    """With one column less the photos would need another row."""
    for width, height in ((1976, 1090), (1976, 500), (980, 630), (700, 1300)):
        rows = _in_rows([QSizeF(3, 2)] * count, width, height)
        assert sum(rows) == count and max(rows) == math.ceil(count / len(rows))


# --- which photos ---


def _order(page):
    return [photo.file_hash for photo in page.photos]


def test_a_closed_page_changes_and_prints_nothing(page, prints):
    page.close(keep=False)
    asked = len(prints.asked)
    page.move(DENSITY, 0.9)
    page.undo()
    page.set_without_auto(True)
    page.set_display(("other",))
    assert _live() == DEFAULT_TARGETS and len(prints.asked) == asked


def test_photos_that_left_the_roll_leave_the_page(page, prints):
    seen = []
    page.arranged.connect(lambda: seen.append(_order(page)))
    page.add(_frame("c", "c"), 2)
    page.remove(1)
    seen.clear()
    page.drop_gone({"Bright scene", "Dark scene", "c"}, None)
    assert not seen and not prints.dropped
    page.drop_gone({"Bright scene", "c"}, None)  # the one taken off
    assert not seen and prints.dropped == [1] and _order(page) == ["Bright scene", "c"]
    page.drop_gone({"c"}, None)
    assert seen == [["c"]] and prints.dropped == [1, 0]
    assert not page.rearranged  # none of the first ones is left to go back to
    page.reset_layout()
    assert _order(page) == ["c"]
    page.drop_gone({"d"}, _frame("d", "d"))
    assert _order(page) == ["d"] and prints.dropped == [1, 0, 2]
    page.add(_frame("e", "e"), 0)
    page.reset_layout()
    assert _order(page) == ["d"]


def test_an_added_photo_goes_where_it_is_put_and_takes_nothing_away(page, prints):
    page.add(_frame("c"), 1)
    page.add(_frame("d"), 3)
    assert _order(page) == ["Bright scene", "c", "Dark scene", "d"] and not prints.dropped
    assert [photo.name for photo in page.photos] == ["Bright scene", "", "Dark scene", ""]
    assert page.photos[1].levels == [_picture(200)]  # its thumbnail, until it has a print


def test_a_print_finds_its_photo_wherever_it_is_now(page, prints):
    page.add(_frame("c"), 0)
    prints.printed.emit(2, 1, [_picture(30)])
    prints.printed.emit(1, 1, [_picture(40)])
    assert [photo.levels[0] for photo in page.photos] == [_picture(shade) for shade in (30, 10, 40)]
    page.remove(1)
    prints.printed.emit(0, 1, [_picture(99)])  # it was under way when the photo went
    assert [photo.levels[0] for photo in page.photos] == [_picture(30), _picture(40)]


def test_a_photo_that_comes_back_has_its_name_again(page, prints):
    page.remove(1)
    prints.failed.emit(1)  # nothing of it is kept
    page.add(_frame("Dark scene", name=""), 0)
    assert [photo.name for photo in page.photos] == ["Dark scene", "Bright scene"]


def test_a_photo_taken_off_comes_back_with_its_print(page, prints):
    dark, print_ = page.photos[1], page.photos[1].levels
    page.remove(1)
    assert prints.resting == [1] and not prints.dropped
    page.add(_frame("Dark scene", name=""), 1)
    assert page.photos[1] is dark and dark.levels is print_ and dark.name == "Dark scene"
    assert not prints.added and not prints.resting


def test_the_print_under_way_when_it_went_is_the_one_it_comes_back_with(page, prints):
    """The worker counts it as printed, so no other one would follow."""
    page.move(DENSITY, 0.9)
    page.remove(1)
    changed = MagicMock()
    page.photo_changed.connect(changed)
    prints.printed.emit(1, 2, [_picture(70)])
    assert not changed.called
    page.add(_frame("Dark scene", name=""), 1)
    assert page.photos[1].levels == [_picture(70)] and page.photos[1].request == 2 and not page.photos[1].unchanged


def test_a_photo_edited_since_it_went_is_read_again(page, prints):
    page.remove(1)
    frame = _frame("Dark scene", name="")
    page.add(frame._replace(config=replace(frame.config, exposure=replace(frame.config.exposure, density=1.7))), 1)
    assert prints.dropped == [1] and len(prints.added) == 1 and page.photos[1].levels == [_picture(200)]


def test_a_photo_off_the_page_that_fails_goes_without_a_word(page, prints):
    unreadable = MagicMock()
    page.unreadable.connect(unreadable)
    page.remove(1)
    prints.failed.emit(1)
    assert not unreadable.called and _order(page) == ["Bright scene"]
    page.add(_frame("Dark scene", name=""), 1)
    assert len(prints.added) == 1


def test_only_the_last_few_photos_taken_off_are_kept(page, prints):
    for name in "cdef":
        page.add(_frame(name), len(page.photos))
    for _ in range(5):
        page.remove(0)
    assert prints.dropped == [0] and prints.resting == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("off", itertools.permutations(range(4), 3))
def test_photos_go_back_to_their_places(page, prints, off):
    """In whatever order they went, and come back."""
    for name in "cd":
        page.add(_frame(name), len(page.photos))
    there = _order(page)
    for back in itertools.permutations(off):
        for i in off:
            page.remove(page.index_of(there[i]))
        for i in back:
            page.add(_frame(there[i], name=""), page.place_for(there[i]))
        assert _order(page) == there
    assert page.place_for("new") == 4


def test_reset_layout_brings_back_the_photos_it_opened_with(page, prints):
    assert not page.rearranged
    page.move(DENSITY, 0.9)
    bright, dark = page.photos
    page.add(_frame("c"), 0)
    page.remove(1)
    assert page.rearranged and _order(page) == ["c", "Dark scene"]
    page.reset_layout()
    assert not page.rearranged and _order(page) == ["Bright scene", "Dark scene"]
    assert page.photos[0] is bright and page.photos[1] is dark and bright.name == "Bright scene"
    assert len(prints.added) == 1 and prints.resting == [2] and not prints.dropped
    assert page.values[DENSITY] == 0.9  # the targets stay
    prints.printed.emit(page.photos[0].key, len(prints.asked), [_picture(33)])
    assert page.photos[0].levels == [_picture(33)]


def test_reset_layout_leaves_out_a_photo_that_cannot_be_read(page, prints):
    prints.failed.emit(0)
    assert not page.rearranged and _order(page) == ["Dark scene"]
    page.add(_frame("c"), 0)
    page.reset_layout()
    assert _order(page) == ["Dark scene"] and len(prints.added) == 1


def test_the_last_photo_stays(page, prints):
    page.remove(0)
    page.remove(0)
    assert _order(page) == ["Dark scene"] and prints.resting == [0]


def test_with_a_new_photo_the_next_move_is_compared_for_all(page, prints):
    page.move(SHADOW_HOLD, 0.9)
    prints.give(10, 60)
    assert _notes(page) == [True, False]
    page.add(_frame("c"), 2)
    assert _notes(page) == [False] * 3
    prints.give(10, 60, 80)
    assert _notes(page) == [False] * 3  # none of them has moved yet
    page.move(SHADOW_HOLD, 1.0)
    prints.give(10, 60, 80)
    assert _notes(page) == [True] * 3


def test_the_card_and_the_bar_follow_photos_that_auto_does_not_print(qapp, prints):
    page = TargetsPage(Prints((False, False)), DISPLAY)
    card = TargetsCard(page)
    assert not page.moves_photos and "off" in card._reach_hint.text()
    page.add(_frame("c"), 0)
    assert page.moves_photos and "all your rolls" in card._reach_hint.text()
    page.drop_gone((), None)
    assert not page.photos and "all your rolls" in card._reach_hint.text()  # "these photos" would name none


def test_redo_brings_back_what_undo_took(page):
    assert not page.can_undo and not page.can_redo
    page.move(DENSITY, 0.9)
    assert page.can_undo  # also while the slider is held
    page.commit()
    page.move(DENSITY, 1.0)
    page.commit()
    page.undo()
    page.undo()
    assert _live()[DENSITY] == DEFAULT_TARGETS[DENSITY] and not page.can_undo and page.can_redo
    page.redo()
    assert _live()[DENSITY] == 0.9 and page.can_undo and page.can_redo
    page.redo()
    page.redo()
    assert _live()[DENSITY] == 1.0 and not page.can_redo
    page.undo()
    page.move(SHADOW_HOLD, 0.7)
    assert not page.can_redo
    page.commit()
    page.redo()
    assert (_live()[DENSITY], _live()[SHADOW_HOLD]) == (0.9, 0.7)
    page.undo()
    page.restore_defaults()
    assert not page.can_redo and _live() == {key: pytest.approx(value) for key, value in DEFAULT_TARGETS.items()}
    page.undo()
    assert _live()[DENSITY] == 0.9


def _edited(file_hash, density=1.4):
    frame = _frame(file_hash, auto=False)
    return frame._replace(config=replace(frame.config, exposure=replace(frame.config.exposure, density=density)), shape=QSizeF(9, 3))


def test_a_photo_follows_the_cut_of_its_half(prints, page):
    """Auto-Detect All Splits can end while the page is open, and changes no edit."""
    prints.give(10, 20)

    def half(split):
        frame = _frame("Bright scene")
        return frame._replace(info={**frame.info, "half": 1, "split_x": split})

    page.follow(half(0.5))
    assert prints.dropped == [0]
    page.follow(half(0.5))
    page.remove(0)
    page.add(half(0.5), 0)
    assert prints.dropped == [0]
    page.remove(0)
    page.add(half(0.48), 0)
    assert prints.dropped == [0, 2] and page.photos[0].cut[1] == 0.48


def test_a_photo_follows_its_edits(prints, page):
    prints.give(10, 20)
    first, moves = page.photos[0], []
    page.arranged.connect(lambda: moves.append(1))
    page.follow(prints.frames[0])
    assert not moves and not prints.dropped  # the same edits
    page.follow(_edited("Bright scene"))
    assert prints.dropped == [0] and page.photos[0] is first and moves
    assert first.request == 0  # its picture is of before the edit
    assert first.levels == [_picture(10)] and not first.auto and first.config.exposure.density == 1.4  # its picture stays until then
    prints.printed.emit(first.key, len(prints.asked), [_picture(70)])
    assert first.levels == [_picture(70)]
    page.remove(0)
    page.follow(_edited("Bright scene", 1.6))
    page.reset_layout()
    assert page.photos[0].config.exposure.density == 1.6 and page.photos[0].name == "Bright scene"


# --- opening and closing ---


@pytest.fixture
def ctl(qapp, tmp_path):
    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    session = DesktopSessionManager(repo)
    session.state.uploaded_files = [{"name": n, "path": str(tmp_path / n), "hash": f"h{n[0]}"} for n in ("a.tif", "b.tif")]
    session.select_file(0)
    with patch("negpy.desktop.controller.RenderWorker") as worker, patch("negpy.desktop.controller.PreviewManager") as pm:
        worker.return_value = MagicMock()
        pm.return_value = MagicMock(spec=PreviewManager)
        pm.return_value.load_linear_preview.return_value = (None, (0, 0), {})
        c = AppController(session)
    c.state.preview_raw = np.zeros((8, 8, 3), np.float32)
    c.renders, c.kept, c.prints = [], [], []
    c.render_requested.connect(c.renders.append)
    c.targets_kept.connect(lambda: c.kept.append(1))

    def samples():
        c.prints.append(Prints())
        return c.prints[-1]

    c.target_samples = samples
    yield c
    for thread in vars(c).values():
        if isinstance(thread, target_samples.QThread) and thread.isRunning():
            thread.quit()
            thread.wait()
    repo.close()
    gc.collect()


def _saved(ctl):
    return ctl.session.repo.get_global_setting("exposure_targets")


def _open(ctl):
    ctl.open_targets_page()
    ctl.prints[-1].give(10, 20)
    return ctl.state.targets_page


def test_keep_saves_the_targets_and_prints_the_photo_with_them(ctl):
    page = _open(ctl)
    page.move(DENSITY, 0.9)
    assert _saved(ctl) is None and not ctl.renders
    ctl.keep_proof()
    assert ctl.state.targets_page is None and ctl.prints[-1].stopped
    assert _saved(ctl)[DENSITY] == _live()[DENSITY] == 0.9
    assert ctl.kept == [1] and len(ctl.renders) == 1


def test_cancel_leaves_everything_as_it_was(ctl):
    page = _open(ctl)
    page.move(DENSITY, 0.9)
    ctl.cancel_proof()
    assert ctl.state.targets_page is None
    assert _saved(ctl) is None and _live() == DEFAULT_TARGETS and not ctl.kept


def test_keep_without_a_change_saves_nothing(ctl):
    page = _open(ctl)
    page.move(DENSITY, 0.9)
    page.undo()
    ctl.keep_proof()
    assert _saved(ctl) is None and not ctl.kept


def test_a_second_open_keeps_the_first_page(ctl):
    page = _open(ctl)
    page.move(DENSITY, 0.9)
    ctl.open_targets_page()
    assert ctl.state.targets_page is page and page.opened_at == DEFAULT_TARGETS


@pytest.mark.parametrize(
    "leave",
    [
        lambda ctl: ctl.session.select_file(1),
        lambda ctl: ctl.toggle_proof(ProofKind.TONE),
        lambda ctl: ctl._flush_export_ui(),
        lambda ctl: ctl.request_render(),
        lambda ctl: ctl.session.end_frame_previews(),
    ],
    ids=["another photo", "the test strip", "an export", "an edit", "a sync"],
)
def test_leaving_the_page_keeps_the_targets(ctl, leave):
    _open(ctl).move(DENSITY, 0.9)
    leave(ctl)
    assert ctl.state.targets_page is None
    assert _saved(ctl)[DENSITY] == _live()[DENSITY] == 0.9 and ctl.kept == [1]


def test_the_page_takes_over_from_a_tool_the_test_strip_and_the_comparison(ctl):
    ctl.toggle_proof(ProofKind.TONE)
    _open(ctl)
    assert ctl.state.proof is None and ctl.state.targets_page is not None
    ctl.cancel_proof()
    ctl.set_active_tool(ToolMode.CROP_MANUAL)
    _open(ctl)
    assert ctl.state.active_tool == ToolMode.NONE
    ctl.cancel_proof()
    ctl.state.compare_mode = True
    _open(ctl)
    assert not ctl.state.compare_mode


def test_undo_goes_to_the_page_while_it_is_open(ctl):
    page = _open(ctl)
    page.move(DENSITY, 0.9)
    page.commit()
    index = ctl.state.undo_index
    ctl.undo()
    assert _live() == DEFAULT_TARGETS and ctl.state.undo_index == index


@pytest.mark.parametrize("batch, opens", [("export", False), ("contact_sheet", False), ("normalization", True)])
def test_the_page_waits_for_a_batch_that_prints(ctl, batch, opens):
    """A slider would change the files still to come."""
    ctl._active_batch, ctl._active_batch_title = batch, "It"
    ctl.open_targets_page()
    assert (ctl.state.targets_page is not None) is opens


@pytest.mark.parametrize("average_peek", (False, True))
def test_a_photo_that_finishes_loading_leaves_the_page_open(ctl, average_peek):
    ctl.state.average_peek = average_peek  # Print on Average, which this photo has no average for
    _open(ctl)
    path = ctl._requested_file_path = ctl.state.current_file_path
    ctl._on_preview_loaded(path, np.zeros((8, 8, 3), np.float32), (8, 8), "", None, "")
    assert ctl.state.targets_page is not None and len(ctl.renders) == 1


def _saved_edit(ctl, i, density):
    asset = ctl.state.uploaded_files[i]
    config = ctl.session.config_for_asset(asset)
    ctl.session.repo.save_file_settings(
        asset["hash"], replace(config, exposure=replace(config.exposure, density=density)), file_path=asset["path"]
    )
    return asset["hash"]


def _page_of_the_roll(ctl):
    def samples():
        made = Prints()
        made.frames = [ctl._sample_frame("", asset, _picture(200)) for asset in ctl.state.uploaded_files]
        ctl.prints.append(made)
        return made

    ctl.target_samples = samples
    return _open(ctl)


def test_edits_of_a_batch_reach_the_page(ctl):
    page = _page_of_the_roll(ctl)
    ctl.session.frames_edited_offscreen.emit([_saved_edit(ctl, 1, 1.4)])
    assert ctl.state.targets_page is page and [photo.config.exposure.density for photo in page.photos][1] == 1.4
    assert ctl.prints[-1].dropped == [1]


@pytest.mark.parametrize(
    "end",
    [
        lambda ctl: ctl._apply_monitor_profile(),
        lambda ctl: ctl.set_proof_field("proof_paper_white", not ctl.state.proof_paper_white),
        lambda ctl: ctl.set_soft_proof(not ctl.state.soft_proof_enabled),
        lambda ctl: ctl._render_unasked(),
    ],
    ids=["another screen", "proof", "soft proof", "batch"],
)
def test_what_nobody_did_to_the_photo_leaves_the_page_open(ctl, end):
    """Closing it would save targets that were not decided on."""
    page = _open(ctl)
    page.move(DENSITY, 0.9)
    end(ctl)
    assert ctl.state.targets_page is page and _saved(ctl) is None and len(ctl.renders) == 1
    ctl.cancel_proof()
    assert _live()[DENSITY] == DEFAULT_TARGETS[DENSITY]


def test_a_roll_average_that_reaches_the_open_photo_leaves_the_page_open(ctl):
    page, process = _open(ctl), ctl.state.config.process
    ctl.session.update_config(
        replace(ctl.state.config, process=replace(process, use_luma_average=True, baseline_source=f"roll:{ctl.state.active_roll_id}")),
        persist=True,
    )
    assert ctl.state.targets_page is None  # that was an edit
    page = _open(ctl)
    page.move(DENSITY, 0.9)
    with ctl._unasked():
        moved = ctl._refresh_riding_frames(None, (0.1, 0.1, 0.1), (0.9, 0.9, 0.9), None)
    assert moved >= 1 and ctl.state.targets_page is page and _saved(ctl) is None
    with ctl._unasked():
        ctl.session.persist_active_batch_config(replace(ctl.state.config, geometry=replace(ctl.state.config.geometry, rotation=1)))
    assert ctl.state.targets_page is page
    ctl.session.history_changed.emit()
    assert ctl.state.targets_page is None


def test_a_roll_analysis_that_ends_leaves_the_page_open(ctl):
    page = _page_of_the_roll(ctl)
    page.move(DENSITY, 0.9)
    ctl._on_normalization_finished((-1.0, -1.1, -1.2), (-0.2, -0.3, -0.4), [])
    assert ctl.state.targets_page is page and _saved(ctl) is None
    assert ctl.state.config.process.locked_floors == (-1.0, -1.1, -1.2)
    assert all(photo.config.process.locked_floors == (-1.0, -1.1, -1.2) for photo in page.photos)  # they print with it


@pytest.mark.parametrize("asked", (False, True))
def test_a_merge_that_ends_opens_its_photo_under_the_page(ctl, asked):
    page = _open(ctl)
    page.move(DENSITY, 0.9)
    merged = {"name": "ab.tif", "path": "/ab.tif", "hash": "hab"}
    with nullcontext() if asked else ctl._unasked():
        ctl.session.apply_composite([0, 1], merged)
    assert ctl.state.current_file_hash == "hab"
    if asked:
        assert ctl.state.targets_page is None and _saved(ctl)[DENSITY] == 0.9
        return
    assert ctl.state.targets_page is page and _saved(ctl) is None
    assert _order(page) == ["hab"]  # its two parts were the photos
    page.reset_layout()
    assert _order(page) == ["hab"]
    ctl.cancel_proof()
    assert _live()[DENSITY] == DEFAULT_TARGETS[DENSITY]


@pytest.mark.parametrize(
    "handler",
    [
        "_on_background_baseline",
        "_on_batch_autocrop_finished",
        "_on_batch_orient_finished",
        "_on_capture_finished",
        "_on_capture_flat",
        "_on_fade_roll_finished",
        "_on_frame_merge_finished",
        "_on_hdr_solved",
        "_on_normalization_finished",
        "_on_scan_finished",
        "_on_scan_frame_done",
        "_on_splits_detected",
        "_on_stitch_registered",
        "_on_triplet_placed",
        "_reload_if_open",
        "_turn_new_frames",
    ],
)
def test_the_end_of_background_work_is_nobodys_wish(handler):
    seen = []

    class App:
        _unasked = lambda self: seen.append("unasked") or nullcontext()  # noqa: E731

    with suppress(AttributeError, TypeError):
        getattr(AppController, handler)(App())
    assert seen == ["unasked"]


def test_a_landed_scan_is_nobodys_wish_until_it_is_in_the_strip(ctl):
    """As are files that were asked for before the page opened: they can land under it."""
    asked, opened = [], []
    with patch.object(ctl, "_start_asset_discovery", side_effect=asked.append):
        ctl.request_asset_discovery(["/a"])
        _open(ctl)
        ctl.request_asset_discovery(["/a"])
        ctl.request_asset_discovery(["/a"], hot_folder=True)
        ctl._on_scan_finished("/scan/a.tif")
    assert [request.by_itself for request in asked] == [True, False, True, True]
    with (
        patch.object(ctl, "_begin_batch", return_value=1),
        patch.object(ctl, "_on_discovery_finished", side_effect=lambda _assets: opened.append(ctl._nobody_asked)),
    ):
        for request in asked[:2]:
            ctl._start_asset_discovery(request)
            ctl._on_discovered([])
            ctl._discovery_running = False
    assert opened == [True, False]


def test_a_print_that_background_work_asks_for_later_leaves_the_page_open(ctl):
    page = _open(ctl)
    with ctl._unasked():
        ctl._render_debounce.start()
    assert not ctl._render_debounce.isActive() and len(ctl.renders) == 1
    assert ctl.state.targets_page is page
    with suppress(ValueError), ctl._unasked():
        raise ValueError
    ctl.request_render()  # an edit
    assert ctl.state.targets_page is None


def test_a_photo_left_through_the_page_gets_the_thumbnail_of_its_last_print(ctl):
    """The one it has was made before the page opened, with the same edit."""
    ctl._thumb_config, filed = ctl.state.config, []
    ctl.thumbnail_update_requested.connect(lambda task: filed.append((task.file_hash, task.persist)))
    _open(ctl).move(DENSITY, 0.9)
    ctl._render_unasked()
    assert ctl.renders[-1].wants_thumbnail
    ctl.state.last_metrics.update(
        base_positive=np.zeros((4, 4, 3), np.float32),
        source_hash="ha",
        render_identity=("ha", ctl.state.config),
        targets_revision=exposure_models.TARGETS_REVISION,
    )
    key = asset_thumbnail_key(ctl.state.uploaded_files[0])
    ctl.session.select_file(1)
    assert ctl.state.targets_page is None and _saved(ctl)[DENSITY] == 0.9 and filed == [(key, True)]


def test_a_remembered_print_has_the_targets_of_now(ctl):
    """Until its real print lands, the only word on them is this one."""
    ctl.load_file(ctl.state.uploaded_files[1]["path"])
    assert ctl.state.last_metrics["targets_revision"] == exposure_models.TARGETS_REVISION


def test_no_thumbnail_is_made_with_targets_that_may_not_stay(ctl):
    asked = []
    ctl.thumbnail_render_requested.connect(lambda task: asked.append([frame.file_info["hash"] for frame in task.frames]))
    ctl.refresh_thumbnails_for(["hb"])
    assert asked == [["hb"]]
    with patch.object(ctl.thumbnail_render_worker, "cancel") as cancel:
        _open(ctl).move(DENSITY, 0.9)
    assert cancel.called
    ctl._on_thumbnail_render_cancelled()
    ctl.refresh_thumbnails_for(["hb"])
    assert asked == [["hb"]]
    ctl.cancel_proof()
    assert asked == [["hb"]] * 2


def test_the_first_thumbnails_go_on_under_the_page(ctl):
    """They read no target, and the page's photos are chosen by them."""
    first = []
    ctl.thumbnail_requested.connect(first.append)
    ctl.generate_missing_thumbnails()
    _open(ctl)
    assert not ctl._thumbnails_paused_for_foreground
    ctl._pause_background_thumbnails()  # as each print of the open photo does
    ctl._continue_background_work()
    assert len(first) == 2


def test_a_print_that_lands_under_the_page_gives_no_thumbnail(ctl):
    def land():
        ctl._thumb_config = None
        with patch.object(ctl, "_update_thumbnail_from_state") as made:
            ctl._on_render_finished(None, {"base_positive": np.zeros((4, 4, 3), np.float32), "source_hash": ctl.state.current_file_hash})
        return made.called

    assert land()
    _open(ctl)
    assert not land()


def test_a_photo_on_which_targets_were_kept_gets_a_new_thumbnail_when_left(ctl):
    """Whatever was shown last: a peek is no thumbnail, and nothing would mark the old one."""
    asked = []
    with patch.object(ctl, "refresh_thumbnails_for", side_effect=lambda hashes: asked.extend(hashes)):
        _open(ctl).move(DENSITY, 0.9)
        ctl.keep_proof()
        ctl.state.last_metrics.update(render_identity=None, source_hash="ha", targets_revision=exposure_models.TARGETS_REVISION)
        ctl.session.select_file(1)
        QTest.qWait(1)
        assert asked == ["ha"]
        for index in (0, 1):  # back to it, and away once more
            ctl.session.select_file(index)
        QTest.qWait(1)
        assert asked == ["ha"]


def test_a_print_that_is_filed_needs_no_other_thumbnail(ctl):
    """One from the background has no print border."""
    asked, filed = [], []
    ctl.thumbnail_update_requested.connect(lambda task: filed.append(task.persist))
    with patch.object(ctl, "refresh_thumbnails_for", side_effect=lambda hashes: asked.extend(hashes)):
        _open(ctl).move(DENSITY, 0.9)
        ctl.keep_proof()
        ctl.state.last_metrics.update(
            base_positive=np.zeros((4, 4, 3), np.float32),
            source_hash="ha",
            render_identity=("ha", ctl.state.config),
            targets_revision=exposure_models.TARGETS_REVISION,
        )
        ctl.session.select_file(1)
        QTest.qWait(1)
    assert filed == [True] and asked == []


def test_an_old_print_that_lands_after_the_page_is_no_thumbnail(ctl):
    _open(ctl).move(DENSITY, 0.9)
    old = exposure_models.TARGETS_REVISION
    ctl.state.targets_page.move(DENSITY, 1.0)
    ctl.keep_proof()
    ctl._thumb_config = None
    metrics = {"source_hash": "ha", "base_positive": np.zeros((4, 4, 3), np.float32), "render_identity": ("ha", ctl.state.config)}
    ctl._on_render_finished(metrics["base_positive"], {**metrics, "targets_revision": old})
    assert ctl._thumb_config is None
    ctl._on_render_finished(metrics["base_positive"], {**metrics, "targets_revision": exposure_models.TARGETS_REVISION})
    assert ctl._thumb_config is ctl.state.config


def test_a_page_that_changed_nothing_is_no_reason_for_a_new_print(ctl):
    """The thumbnail of a diptych has no other way than the print it is left with."""
    revision, filed = exposure_models.TARGETS_REVISION, []
    ctl.thumbnail_update_requested.connect(lambda task: filed.append(task.persist))
    ctl.state.last_metrics.update(
        base_positive=np.zeros((4, 4, 3), np.float32),
        source_hash="ha",
        render_identity=("ha", ctl.state.config),
        targets_revision=revision,
    )
    _open(ctl)
    ctl._update_thumbnail_from_state()  # as when a landed scan takes the canvas
    ctl.cancel_proof()
    ctl._update_thumbnail_from_state()
    assert filed == [True, True] and exposure_models.TARGETS_REVISION == revision


def test_a_photo_left_with_tried_targets_is_not_filed_with_them(ctl):
    """Its canvas picture has them, so its thumbnail is made anew: once the page is closed."""
    page, again = _open(ctl), []
    page.move(DENSITY, 0.9)
    tried = exposure_models.TARGETS_REVISION
    ctl.state.last_metrics.update(
        base_positive=np.zeros((4, 4, 3), np.float32),
        source_hash=ctl.state.current_file_hash,
        render_identity=(ctl.state.current_file_hash, ctl.state.config),
        targets_revision=tried,
    )
    with patch.object(ctl, "refresh_thumbnails_for", side_effect=again.append), patch.object(ctl, "thumbnail_update_requested") as filed:

        def leave():
            ctl._thumb_config = None
            ctl._update_thumbnail_from_state()
            QTest.qWait(1)
            told, filed_now = list(again), filed.emit.called
            again.clear()
            filed.emit.reset_mock()
            return told, filed_now

        assert leave() == ([[ctl.state.current_file_hash]], False)
        ctl.cancel_proof()
        again.clear()
        assert leave() == ([[ctl.state.current_file_hash]], False)  # its last print is still the page's
        ctl.state.last_metrics["targets_revision"] = exposure_models.TARGETS_REVISION
        assert leave() == ([], True)


def test_photos_that_auto_orient_turns_turn_on_the_page(ctl):
    page = _page_of_the_roll(ctl)
    asset = ctl.state.uploaded_files[1]
    _saved_edit(ctl, 1, 1.0)
    with ctl._unasked():
        ctl._write_orient_results([BatchOrientResult(asset, 1, (0, False, False))])
    assert ctl.state.targets_page is page and page.photos[1].config.geometry.rotation == 1 and ctl.prints[-1].dropped == [1]


@pytest.mark.parametrize("close", ("keep_proof", "cancel_proof"))
def test_the_open_photo_gets_a_new_print_and_thumbnail(ctl, close):
    """One that landed meanwhile may have the targets of that moment."""
    ctl._thumb_config = ctl.state.config
    _open(ctl).move(DENSITY, 0.9)
    getattr(ctl, close)()
    assert ctl._thumb_config is None and len(ctl.renders) == 1 and ctl.renders[0].wants_thumbnail


def test_a_print_says_which_targets_it_was_made_with(qapp):
    """They can change while it is made."""
    from negpy.desktop.workers.render import RenderTask, RenderWorker

    def print_then_move(*_, **__):
        apply_targets(dict(DEFAULT_TARGETS, **{DENSITY: 0.9}))
        return np.zeros((4, 4, 3), np.float32), {}

    worker, made, started = RenderWorker(), [], exposure_models.TARGETS_REVISION
    worker._processor = MagicMock(run_pipeline=print_then_move)
    worker.finished.connect(lambda _result, metrics: made.append(metrics.get("targets_revision")))
    worker.process(RenderTask(np.zeros((4, 4, 3), np.float32), WorkspaceConfig(), "ha", 4, gpu_enabled=False))
    assert made == [started] and exposure_models.TARGETS_REVISION != started


def test_a_print_with_other_targets_is_not_shown_again(ctl):
    before, baseline = ctl._render_memo_key(), ctl._compare_before_key()
    _open(ctl).move(DENSITY, 0.9)
    assert ctl._render_memo_key() != before and ctl._compare_before_key() != baseline


def _wait_for(done, seconds=5.0):
    end = time.monotonic() + seconds
    while not done() and time.monotonic() < end:
        QTest.qWait(10)
    assert done()


def test_the_open_photo_prints_under_the_page_once_the_slider_rests(ctl, qapp):
    """Its sliders, their keys, Bake on Export and the Analysis panel read that print."""
    page = _open(ctl)
    for value in (0.8, 0.85, 0.9):
        page.move(DENSITY, value)
        qapp.processEvents()
    assert not ctl.renders
    _wait_for(lambda: bool(ctl.renders))
    assert ctl.state.targets_page is page and len(ctl.renders) == 1
    assert ctl.renders[0].wants_thumbnail  # for when the page closes without another print
    ctl.state.hq_preview, ctl._is_rendering = True, False
    with patch.object(controller.QGuiApplication, "mouseButtons", return_value=Qt.MouseButton.LeftButton):
        page.move(DENSITY, 0.85)
        QTest.qWait(220)
        assert len(ctl.renders) == 1  # it would slow the drag
        page.commit()
        _wait_for(lambda: len(ctl.renders) == 2)
    ctl._is_rendering = False
    page.move(DENSITY, 0.87)  # with the wheel or a key, which no release follows
    _wait_for(lambda: len(ctl.renders) == 3)
    page.move(DENSITY, 0.8)
    ctl.cancel_proof()
    ctl._is_rendering, seen = False, len(ctl.renders)
    QTest.qWait(220)
    assert len(ctl.renders) == seen


def test_a_roll_of_diptychs_has_no_photo_for_the_page(ctl):
    said = []
    ctl.status_message_requested.connect(lambda text, *_: said.append(text))
    pair = ("a", "b")
    with (
        patch.object(ctl, "diptych_pair", lambda asset: pair),
        patch.object(ctl, "active_diptych", lambda: pair),
        patch.object(ctl, "_thumbnail_picture", lambda asset: None),
    ):
        ctl.target_samples = lambda: AppController.target_samples(ctl)
        ctl.open_targets_page()
    assert ctl.state.targets_page is None and "diptych" in said[0]


def test_undo_and_redo_are_the_pages(ctl):
    page = _open(ctl)
    ctl.state.undo_index, ctl.state.max_history_index = 1, 2
    assert not ctl.state.can_undo and not ctl.state.can_redo
    page.move(DENSITY, 0.9)
    ctl.undo()
    assert ctl.state.can_redo and _live()[DENSITY] == DEFAULT_TARGETS[DENSITY]
    ctl.redo()
    assert ctl.state.targets_page is page and _live()[DENSITY] == 0.9 and ctl.state.undo_index == 1
    ctl.keep_proof()
    assert ctl.state.can_undo and ctl.state.can_redo


def test_flat_scan_and_an_empty_window_open_no_page(ctl):
    ctl.state.flat_peek = True
    ctl.open_targets_page()
    assert ctl.state.targets_page is None and not ctl.prints
    ctl.state.flat_peek = False
    ctl.target_samples = lambda: None
    said = []
    ctl.status_message_requested.connect(lambda text, *_: said.append(text))
    ctl.open_targets_page()
    assert ctl.state.targets_page is None and said == ["Open a frame to set the targets."]


def test_new_display_colors_reach_the_photos(ctl):
    _open(ctl)
    ctl.state.monitor_icc_bytes = b"profile"
    ctl.repaint_display()
    assert ctl.prints[-1].asked[-1] == (True, ctl.display_transform_params())
    assert len(ctl.prints[-1].asked) == 2


def _roll(ctl, *names):
    ctl.state.uploaded_files = [{"name": f"{name}.tif", "path": f"/{name}.tif", "hash": name} for name in names]


def test_a_click_in_the_strip_adds_and_removes(ctl):
    _roll(ctl, "Bright scene", "Dark scene", "c")
    page = _open(ctl)
    ctl.toggle_on_targets_page("c")
    assert _order(page) == ["Bright scene", "Dark scene", "c"]
    added = ctl.prints[-1].added[0]
    assert added.info is ctl.state.uploaded_files[2] and added.config == ctl.session.config_for_asset(added.info)
    ctl.toggle_on_targets_page("Bright scene")
    assert _order(page) == ["Dark scene", "c"]
    ctl.toggle_on_targets_page("not in the roll")
    assert _order(page) == ["Dark scene", "c"]


def test_a_photo_is_on_the_page_only_once(ctl):
    _roll(ctl, "Bright scene", "Dark scene")
    page = _open(ctl)
    ctl.add_to_targets_page("Dark scene", 0)
    assert _order(page) == ["Bright scene", "Dark scene"] and not ctl.prints[-1].added


def test_a_full_page_takes_no_more(ctl):
    names = [str(n) for n in range(MOST_PHOTOS)]
    _roll(ctl, "Bright scene", "Dark scene", *names)
    page = _open(ctl)
    with patch.object(ctl, "set_status") as status:
        for name in names[:-2]:
            ctl.toggle_on_targets_page(name)
        assert page.full and len(page.photos) == MOST_PHOTOS and not status.called
        ctl.toggle_on_targets_page(names[-1])
        assert len(page.photos) == MOST_PHOTOS and status.called


def test_two_halves_joined_have_no_print_of_their_own(ctl, monkeypatch):
    _roll(ctl, "Bright scene", "both")
    page = _open(ctl)
    monkeypatch.setattr(ctl, "diptych_pair", lambda info: ("left", "right") if info["hash"] == "both" else None)
    with patch.object(ctl, "set_status") as status:
        ctl.toggle_on_targets_page("both")
    assert len(page.photos) == 2 and status.called


# --- in the window ---


@pytest.fixture(scope="module")
def shared_window(qapp, tmp_path_factory):
    from conftest import shut_window

    from negpy.desktop.view.canvas import widget
    from negpy.desktop.view.main_window import MainWindow

    folder = tmp_path_factory.mktemp("window")
    repo = StorageRepository(str(folder / "edits.db"), str(folder / "settings.db"))
    repo.initialize()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MainWindow, "_maybe_restore_session", lambda self: None)
        mp.setattr(widget, "GPUDevice", SimpleNamespace(get=lambda: SimpleNamespace(is_available=False)))
        controller = AppController(DesktopSessionManager(repo))
        window = MainWindow(controller)
        window.resize(1500, 1000)
        window.show()
        qapp.processEvents()
        yield window
    shut_window(window, controller)


@pytest.fixture
def win(shared_window, qapp, monkeypatch):
    window, ctl = shared_window, shared_window.controller
    monkeypatch.setattr(ctl, "target_samples", Prints)
    window.warned = []
    monkeypatch.setattr("negpy.desktop.view.main_window.warn_targets_affect_unbaked", lambda *_: window.warned.append(1))
    window.right_panel.show_tab_by_key("color")
    before = ctl.state.uploaded_files
    _roll(ctl, "Bright scene", "Dark scene")
    ctl.session.asset_model.refresh()
    ctl.open_targets_page()
    ctl.state.targets_page._samples.give(10, 20)
    qapp.processEvents()
    yield window
    ctl.cancel_proof()
    ctl.state.uploaded_files = before
    ctl.session.asset_model.refresh()
    ctl.session.repo.save_global_setting("exposure_targets", None)
    qapp.processEvents()


def _shown_tab(win):
    panel = win.right_panel
    return panel._group_keys[panel._active_group], panel._tab_keys[panel._active_index]


def _card(win):
    return win.controls_panel.targets_card.findChild(TargetsCard)


def test_the_page_has_the_canvas_its_card_and_its_bar(win):
    view, cards = win.canvas.targets_view, win.controls_panel
    assert view.isVisible() and view.size() == win.canvas.overlay.size() and view.hasFocus()
    assert _shown_tab(win) == ("frame", "tone")
    assert cards.targets_card.isVisible() and not cards.tone_section.isVisible()
    assert win.toolbar._targets_row.isVisible() and not win.toolbar._view_row.isVisible()
    assert win.canvas.navigator.isHidden()


def test_closing_brings_the_tab_and_its_cards_back(win, qapp):
    win.controller.cancel_proof()
    cards = win.controls_panel
    assert not win.canvas.targets_view.isVisible() and cards.targets_card is None
    assert _shown_tab(win) == ("frame", "color")
    win.right_panel.show_tab_by_key("tone")
    qapp.processEvents()
    assert cards.tone_section.isVisible()
    assert win.toolbar._view_row.isVisible() and not win.toolbar._targets_row.isVisible()


@pytest.mark.parametrize("key", ("library", "roll", "metadata", "export", "scan", "basic", "geometry", "color", "finish", "history"))
def test_another_tab_closes_the_page_and_keeps_the_targets(win, qapp, key):
    """Its sliders are on the Exposure tab only."""
    panel, repo = win.right_panel, win.controller.session.repo
    win.state.targets_page.move(DENSITY, 0.9)
    with patch.object(win.controller, "set_status") as status:
        keys, buttons = (panel._group_keys, panel._group_buttons) if key in panel._group_keys else (panel._tab_keys, panel._tab_buttons)
        buttons[keys.index(key)].click()
    qapp.processEvents()
    assert win.state.targets_page is None and not win.canvas.targets_view.isVisible()
    assert _shown_tab(win)[0 if key in panel._group_keys else 1] == key
    assert _live()[DENSITY] == repo.get_global_setting("exposure_targets")[DENSITY] == 0.9
    assert status.call_count == 1 and "kept" in status.call_args.args[0]


def test_a_tab_says_nothing_of_targets_that_did_not_change(win):
    with patch.object(win.controller, "set_status") as status:
        win.right_panel.show_tab_by_key("finish")
    assert win.state.targets_page is None and not status.called


def test_the_tab_of_the_page_leaves_it_open(win):
    panel, page = win.right_panel, win.state.targets_page
    panel._group_buttons[panel._group_keys.index("frame")].click()
    panel._tab_buttons[panel._tab_keys.index("tone")].click()
    panel.show_tab_by_key("tone")
    assert win.state.targets_page is page and win.canvas.targets_view.isVisible()


@pytest.mark.parametrize("before", ("library", "scan", "geometry", "tone"))
def test_the_page_opens_from_every_tab_and_goes_back_there(win, qapp, before):
    win.controller.cancel_proof()
    win.right_panel.show_tab_by_key(before)
    there = _shown_tab(win)
    win.controller.open_targets_page()
    assert win.state.targets_page is not None and _shown_tab(win) == ("frame", "tone")
    win.controller.cancel_proof()
    assert _shown_tab(win) == there


def test_enter_on_the_sliders_keeps_the_targets(win, qapp):
    slider = _card(win).sliders[DENSITY]
    win.state.targets_page.move(DENSITY, 0.9)
    slider.slider.setFocus()
    QTest.keyClick(slider.slider, Qt.Key.Key_Return)
    qapp.processEvents()
    assert win.state.targets_page is None and _live()[DENSITY] == 0.9


def test_enter_in_a_number_box_only_ends_the_typing(win, qapp):
    box = _card(win).sliders[DENSITY].spin
    box.setFocus()
    box.selectAll()
    QTest.keyClicks(box, "0.95")
    QTest.keyClick(box, Qt.Key.Key_Return)
    qapp.processEvents()
    assert win.state.targets_page is not None and _live()[DENSITY] == 0.95
    QTest.keyClick(_card(win), Qt.Key.Key_Enter)
    qapp.processEvents()
    assert win.state.targets_page is None and _live()[DENSITY] == 0.95


def test_find_uncovers_a_control_of_the_same_tab(win, qapp):
    grade = win.controls_panel.tone_sidebar.grade_slider
    win.right_panel.reveal_widget(_card(win).sliders[DENSITY])
    assert win.state.targets_page is not None
    win.state.targets_page.move(DENSITY, 0.9)
    win.right_panel.reveal_widget(grade)
    qapp.processEvents()
    assert win.state.targets_page is None and grade.isVisible() and _shown_tab(win) == ("frame", "tone") and _live()[DENSITY] == 0.9


def test_after_the_filter_the_photos_have_the_focus(win):
    from negpy.desktop.view.keyboard_shortcuts import _leave_typing

    box = win.file_browser.search_input
    with (
        patch.object(QApplication, "focusWidget", staticmethod(lambda: box)),
        patch.object(win.canvas.targets_view, "setFocus") as photos,
        patch.object(win.canvas.overlay, "setFocus") as canvas,
    ):
        _leave_typing(win)
    assert photos.called and not canvas.called


@pytest.mark.parametrize(
    "key",
    sorted(
        {
            *_FOR_THE_SELECTION,
            *_FOR_FRAMES_OR_SELECTION,
            "assign_capture_times",
            "apply_tab",
            "auto_orient",
            "copy",
            "estimate_fade_roll",
            "flip_h",
            "paste",
            "reanalyze_frame",
            "rotate_cw",
            "assign_sequential_frame",
            "hdr_merge",
            "merge_selected",
            "move_to_trash",
            "remove_from_roll",
            "sync_bounds",
            "toggle_keep",
            "toggle_reject",
            "triplet_merge",
            "update_thumbnails_selection",
        }
    ),
)
def test_the_hidden_selection_is_left_alone(win, strip, monkeypatch, key):
    """The strip marks the photos of the page, so nothing shows which frames are selected."""
    monkeypatch.setattr(QDialog, "exec", lambda _: 0)  # a question would wait for an answer
    ctl, before = win.controller, [dict(asset) for asset in win.state.uploaded_files]
    win.state.selected_indices = [1, 2]
    run = win.shortcut_manager.action_for(key)
    with patch.object(ctl, "set_status") as status, patch("negpy.desktop.view.keyboard_shortcuts.move_selected_to_trash") as trash:
        run()
        assert "Close the targets page" in status.call_args.args[0] and not trash.called
        assert win.state.uploaded_files == before and win.state.targets_page is not None
        if key == "toggle_keep":
            ctl.cancel_proof()
            run()
            assert [bool(asset.get("keeper")) for asset in win.state.uploaded_files] == [False, True, True, False, False]
    win.state.selected_indices = []


@pytest.mark.parametrize("others", (True, False), ids=["others selected", "the open photo alone"])
def test_the_menu_edits_only_a_selection_that_is_shown(win, strip, others):
    bar, module = win.toolbar, "negpy.desktop.view.canvas.toolbar."
    win.state.selected_indices = [0, 1] if others else [0]
    win.controller.session.copy_settings()
    actions = (
        bar._action_copy,
        bar._action_copy_bounds,
        bar._action_paste,
        bar._action_sync_bounds,
        bar._ov_rot_l_action,
        bar._ov_rot_r_action,
        bar._ov_flip_h_action,
        bar._ov_flip_v_action,
    )
    with (
        patch.object(win.controller, "set_status") as status,
        patch.object(win.controller.session, "copy_settings") as copy,
        patch.object(win.controller.session, "copy_settings_with_bounds") as copy_bounds,
        patch(module + "open_paste_dialog") as paste,
        patch(module + "open_sync_bounds_dialog") as sync,
        patch.object(bar, "rotate") as rotate,
        patch.object(bar, "flip") as flip,
    ):
        for action in actions:
            action.trigger()
    done = [mock.call_count for mock in (copy, copy_bounds, paste, sync, rotate, flip)]
    assert done == ([0] * 6 if others else [1, 1, 1, 1, 2, 2])
    assert [call.args[0] for call in status.call_args_list] == (["Close the targets page first"] * 8 if others else [])
    win.state.selected_indices = []


def test_a_print_with_tried_targets_is_no_reference(win):
    with patch.object(win.controller, "set_status") as status, patch.object(win, "_reference_snapshot") as snapshot:
        win.toggle_reference()
    assert "Close the targets page" in status.call_args.args[0] and not snapshot.called and not win.reference_pane.isVisible()


def test_the_menus_undo_a_target(win):
    bar, page = win.toolbar, win.state.targets_page
    assert not bar._ov_undo_action.isEnabled()
    page.move(DENSITY, 0.9)
    assert bar._ov_undo_action.isEnabled()
    bar._ov_undo_action.trigger()
    assert _live()[DENSITY] == DEFAULT_TARGETS[DENSITY] and not bar._ov_undo_action.isEnabled()
    bar._ov_redo_action.trigger()
    assert _live()[DENSITY] == 0.9 and win.state.targets_page is page
    bar.btn_undo.click()
    assert _live()[DENSITY] == DEFAULT_TARGETS[DENSITY]
    bar.btn_redo.click()
    assert _live()[DENSITY] == 0.9 and win.state.targets_page is page
    win.controller.keep_proof()
    assert not bar._ov_undo_action.isEnabled()


def test_the_light_table_makes_way_for_the_page(win, strip):
    win.controller.cancel_proof()
    win.set_light_table(True)
    assert win.light_table_active()
    win.controller.open_targets_page()
    assert not win.light_table_active()
    win.controller.scenes_detected.emit()  # they are reviewed there, but nobody asked for it just now
    assert win.state.targets_page is not None and not win.light_table_active()
    win.controller.cancel_proof()
    win.controller.scenes_detected.emit()
    assert win.light_table_active()
    win.set_light_table(False)


@pytest.mark.parametrize("tool, tab", ((ToolMode.DUST_PICK, "finish"), (ToolMode.LOCAL_DRAW, "tone")))
def test_a_tool_that_waits_for_its_tab_waits_on(win, tool, tab):
    panel = win.right_panel
    win.controller.cancel_proof()
    panel.show_tab_by_key("color")
    panel._suspended_tool = tool
    win.controller.open_targets_page()
    panel.show_tab_by_key("tone")
    assert win.state.targets_page is not None and panel._suspended_tool == tool
    win.controller.cancel_proof()
    panel.show_tab_by_key(tab)
    assert win.state.active_tool == tool
    win.controller.set_active_tool(ToolMode.NONE)


def test_nothing_of_the_hidden_photo_is_on_the_page(win, qapp):
    plate, hud = win.canvas.analysis_plate, win.canvas.hud
    plate._charts = QLabel()
    plate.set_blocked(True)
    plate.set_blocked(False)
    assert plate.isHidden()
    win.state.current_file_path = "/a.tif"
    with patch.object(hud, "set_zoom_note") as note:
        win._on_zoom_info_changed(1.5)
    win.state.current_file_path = None
    assert not note.called
    win.controller.cancel_proof()
    plate._charts = QLabel()  # the tab that came back took them
    plate._sync()
    assert not plate.isHidden()
    plate._charts = None
    plate._sync()


def test_the_x_does_not_stay_over_another_photo(win, qapp):
    view = win.canvas.targets_view
    view._hover(0)
    assert view._hovered == 0
    view.resize(view.width() - 80, view.height())
    qapp.processEvents()
    assert view._hovered == -1


def test_a_colon_in_a_file_name_is_no_heading(win):
    from negpy.desktop.view.widgets.tooltip import _tip_at

    view, photo = win.canvas.targets_view, win.state.targets_page.photos[0]
    photo.file_name = "Beach: evening.tif"
    tip, _part = _tip_at(view, _still(win)[0].center().toPoint())
    assert not tip.name and "Beach: evening.tif" in tip.body


def test_enter_keeps_the_value_of_a_slider_that_still_moves(win, qapp):
    slider = _card(win).sliders[DENSITY]
    slider.slider.setSliderDown(True)
    slider.slider.setValue(slider._to_int(0.9))
    QTest.keyClick(win.canvas.targets_view, Qt.Key.Key_Return)
    qapp.processEvents()
    assert win.state.targets_page is None
    assert win.controller.session.repo.get_global_setting("exposure_targets")[DENSITY] == pytest.approx(0.9)
    assert win.warned == [1]


def test_esc_cancels(win):
    win.state.targets_page.move(DENSITY, 0.9)
    win.shortcut_manager.action_for("cancel_tool")()
    assert win.state.targets_page is None and _live() == DEFAULT_TARGETS


def test_the_bar_drives_the_page(win):
    bar, page = win.toolbar, win.state.targets_page
    assert not bar.btn_targets_restore.isEnabled()
    page.move(DENSITY, 0.9)
    assert bar.btn_targets_restore.isEnabled()
    bar.btn_targets_without_auto.click()
    assert page.without_auto
    page.move(DENSITY, 1.0)
    assert not bar.btn_targets_without_auto.isChecked()
    bar.btn_targets_restore.click()
    assert page.at_defaults and not bar.btn_targets_restore.isEnabled()
    assert not bar.btn_targets_layout.isEnabled()
    page.remove(0)
    assert bar.btn_targets_layout.isEnabled()
    bar.btn_targets_layout.click()
    assert _order(page) == ["Bright scene", "Dark scene"] and not bar.btn_targets_layout.isEnabled()
    bar.btn_targets_cancel.click()
    assert win.state.targets_page is None


def test_a_narrow_bar_keeps_the_exits(win):
    bar = win.toolbar
    fold = [bar._targets_label, bar.btn_targets_layout, bar.btn_targets_without_auto, bar.btn_targets_restore]
    left, width = [], bar._bar_width()
    try:
        while width > 1:
            bar.set_available_width(width - 1)
            shown = [button for button in fold if not button.isHidden()]
            assert shown == fold[len(fold) - len(shown) :]
            left.append(len(shown))
            width = bar._bar_width() if shown else 1
        assert left == [3, 2, 1, 0]
        row = bar._targets_row.layout()
        assert [w for i in range(row.count()) if not (w := row.itemAt(i).widget()).isHidden()] == [
            bar.btn_targets_cancel,
            bar.btn_targets_keep,
        ]
    finally:
        bar.set_available_width(bar.width())
    assert not any(button.isHidden() for button in fold)


@pytest.mark.parametrize("typed, read", (("0.3", 0.4), ("0.95", 0.95)))
@pytest.mark.parametrize("keep", (False, True))
def test_a_number_still_being_typed_goes_the_way_of_the_page(win, qapp, typed, read, keep):
    """The box reads one below its lowest value only once it loses the focus, which is when the card goes."""
    page, box = win.state.targets_page, _card(win).sliders[DENSITY].spin
    page.move("auto_grade_target", 1.05)
    page.commit()
    win.activateWindow()
    box.setFocus()
    qapp.processEvents()
    assert QApplication.focusWidget() is box
    box.selectAll()
    QTest.keyClicks(box, typed)
    (win.controller.keep_proof if keep else win.controller.cancel_proof)()
    qapp.processEvents()
    if keep:
        assert (_live()[DENSITY], _live()["auto_grade_target"]) == (read, 1.05) and _saved(win.controller) == _live()
    else:
        assert _live() == DEFAULT_TARGETS and _saved(win.controller) is None


@pytest.mark.parametrize("back", ("restore_defaults", "undo", "redo"))
@pytest.mark.parametrize("how", ("typed", "held"))
def test_what_undo_takes_back_does_not_come_again(win, qapp, how, back):
    """The number in a box with the focus, and the slider under the button, are still to come when the bar is pressed."""
    page, slider = win.state.targets_page, _card(win).sliders[DENSITY]
    page.move(DENSITY, 0.8)
    page.commit()
    page.undo()
    win.activateWindow()
    if how == "typed":
        slider.spin.setFocus()
        qapp.processEvents()
        slider.spin.selectAll()
        QTest.keyClicks(slider.spin, "0.95")
    else:
        slider.slider.setSliderDown(True)
        slider.slider.setValue(slider._to_int(0.95))
    getattr(page, back)()
    want = 0.95 if back == "redo" else DEFAULT_TARGETS[DENSITY]  # a new value leaves nothing to redo
    assert _live()[DENSITY] == slider.value() == pytest.approx(want) and not slider.slider.isSliderDown()
    if how == "held":
        slider.slider.setSliderDown(False)
    else:
        assert QApplication.focusWidget() is _card(win)  # Enter still keeps
    win.controller.keep_proof()
    qapp.processEvents()
    assert _live()[DENSITY] == pytest.approx(want)


def test_find_lets_go_of_the_sliders_that_go_with_the_page(win, qapp):
    """One of its rows can edit the photo, which closes the page and leaves Find open."""
    palette = CommandPalette(win)
    palette.show()
    palette.query.setText("density")

    def rows():
        items = [palette.results.item(i) for i in range(palette.results.count())]
        return {item.data(Qt.ItemDataRole.UserRole).name: item for item in items}

    gone, stays = rows()["Print Density Target"], rows()["Print Density"]
    assert palette.results.itemWidget(gone).isEnabled()
    win.controller.keep_proof()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not palette.results.itemWidget(gone).isEnabled() and palette.results.itemWidget(stays).isEnabled()
    palette._activate(gone)
    assert palette.isVisible()
    palette.query.setText("print density")
    assert "Print Density" in rows() and "Print Density Target" not in rows()
    palette.close()
    win.activateWindow()
    qapp.processEvents()


def test_the_card_fits_the_narrowest_panel(win, qapp):
    """The words under a slider are the first to go."""
    panel, card = win.right_panel, _card(win)
    page = card
    while not isinstance(page, PageScroll):
        page = page.parentWidget()
    assert page.least_width() <= panel.minimumSizeHint().width()
    words = card.layout().itemAt(0).layout().itemAt(1).widget()
    slider, shown = card.sliders[DENSITY], []
    height = words.sizeHint().height()
    for width in (520, 260, 520):
        slider.setFixedWidth(width)
        slider.layout().activate()
        qapp.processEvents()
        shown.append([label.isHidden() for label in words.findChildren(QLabel)])
        assert words.sizeHint().height() == height
    assert shown == [[False] * 2, [True] * 2, [False] * 2]


def test_the_zoom_map_is_not_over_the_page(win):
    canvas = win.canvas
    win.controller.cancel_proof()
    with patch.object(canvas, "display_size", return_value=(600, 400)):
        canvas.overlay._view_rect = QRectF(-2000, -2000, 6000, 4000)
        canvas._sync_navigator()
        assert not canvas.navigator.isHidden()
        win.controller.open_targets_page()
        assert canvas.navigator.isHidden()
        win.controller.cancel_proof()
        assert not canvas.navigator.isHidden()
    canvas._sync_navigator()


def test_the_canvas_under_the_page_keeps_its_zoom(win):
    canvas = win.canvas
    zoom = canvas.zoom_level
    canvas.set_zoom(3.0)
    canvas.zoom_to_percent(200)
    assert canvas.zoom_level == zoom


@pytest.mark.parametrize("kind", ("press", "double click", "wheel", "menu"))
def test_the_photo_under_the_page_gets_no_mouse(win, qapp, kind):
    view, got = win.canvas.targets_view, []
    pos, button, none = QPointF(view.rect().center()), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    event = {
        "press": lambda: QMouseEvent(QEvent.Type.MouseButtonPress, pos, view.mapToGlobal(pos), button, button, none),
        "double click": lambda: QMouseEvent(QEvent.Type.MouseButtonDblClick, pos, view.mapToGlobal(pos), button, button, none),
        "wheel": lambda: QWheelEvent(
            pos, view.mapToGlobal(pos), QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton, none, Qt.ScrollPhase.NoScrollPhase, False
        ),
        "menu": lambda: QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pos.toPoint(), view.mapToGlobal(pos.toPoint())),
    }[kind]()

    class Watch(QObject):
        def eventFilter(self, _overlay, seen):  # noqa: N802
            got.append(seen.type() == event.type())
            return False

    watch, zoom = Watch(), win.canvas.zoom_level
    for under in (win.canvas.overlay, win.canvas):
        under.installEventFilter(watch)
    qapp.sendEvent(view, event)
    for under in (win.canvas.overlay, win.canvas):
        under.removeEventFilter(watch)
    assert not any(got) and win.canvas.zoom_level == zoom and event.isAccepted()


def test_a_pinch_on_the_page_leaves_the_zoom_of_the_photo_under_it(win, qapp):
    canvas, kinds = win.canvas, Qt.NativeGestureType
    device, zoom = QPointingDevice.primaryPointingDevice(), canvas.zoom_level

    def pinch(over):
        pos = QPointF(over.rect().center())
        for kind in (kinds.BeginNativeGesture, *[kinds.ZoomNativeGesture] * 3, kinds.EndNativeGesture):
            amount = 0.3 if kind == kinds.ZoomNativeGesture else 0.0
            qapp.sendEvent(over, QNativeGestureEvent(kind, device, 2, pos, pos, over.mapToGlobal(pos), amount, QPointF()))
        return canvas.zoom_level

    assert pinch(canvas.targets_view) == zoom
    win.controller.cancel_proof()
    if sys.platform == "darwin":  # where a trackpad sends these
        assert pinch(canvas.overlay) > zoom
    canvas.set_zoom(zoom)


def test_the_info_line_names_no_photo_while_the_page_is_open(win, monkeypatch):
    line = win.canvas.hud.lbl_left
    monkeypatch.setattr(win.state, "current_file_path", "/scans/frame-01.tif")
    win._refresh_image_info()
    assert not line.text()
    win.controller.cancel_proof()
    assert "frame-01.tif" in line.text()


def test_the_page_paints_and_a_note_moves_nothing(win, qapp):
    view, page = win.canvas.targets_view, win.state.targets_page
    with patch("sys.excepthook") as hook:  # Qt aborts on an unhandled paint error
        before = view.grab().toImage()
        places = view._rects()
        page.move(SHADOW_HOLD, 0.9)
        page._samples.give(10, 60)
        after = view.grab().toImage()
        hook.assert_not_called()
    assert _notes(page) == [True, False] and view._rects() == places
    ratio = before.devicePixelRatio()
    centers = [(rect.center() * ratio).toPoint() for rect in places]
    assert before.pixelColor(centers[0]) == after.pixelColor(centers[0])
    assert after.pixelColor(centers[1]).red() == pytest.approx(60, abs=1)
    caption = QPointF(places[0].center().x(), places[0].bottom()).toPoint()
    strip = [
        image.copy(int((caption.x() - 80) * ratio), int(caption.y() * ratio) + 2, int(160 * ratio), int(22 * ratio))
        for image in (before, after)
    ]
    assert strip[0] != strip[1]


def test_a_photo_that_failed_leaves_its_place_to_the_rest(win):
    view, page = win.canvas.targets_view, win.state.targets_page
    gap = 2 * targets_view._GAP_PX
    alone = photo_rects([QSizeF(6, 4)], view.width() - gap, view.height() - gap, 12, 24)[0]
    with patch.object(win.controller, "set_status") as status:
        page._samples.failed.emit(0)
    (rect,) = view._places()
    assert [photo.file_hash for photo in page.photos] == ["Dark scene"] and rect.size() == alone.size()
    assert "Bright scene.tif" in status.call_args.args[0]


def test_a_photos_tooltip_is_its_file(win):
    view = win.canvas.targets_view
    for photo, rect in zip(win.state.targets_page.photos, view._rects()):
        assert view.tip_at(rect.center().toPoint())[0] == photo.file_name
    assert view.tip_at(view.rect().topLeft()) is None


# --- photos from the Film Strip ---


@pytest.fixture
def strip(win, qapp):
    """The Film Strip with the page's two photos and three more, the first one open."""
    session = win.controller.session
    names = ("Bright scene", "Dark scene", "c", "d", "e")
    before = session.state.uploaded_files, session.state.selected_file_idx
    _roll(win.controller, *names)
    session.state.selected_file_idx = 0
    session.asset_model.refresh()
    qapp.processEvents()
    yield win.file_browser.list_view
    session.state.uploaded_files, session.state.selected_file_idx = before
    session.asset_model.refresh()


def _row(strip, file_hash):
    model = strip.model()
    return next(row for row in range(model.rowCount()) if model.index(row, 0).data(Qt.ItemDataRole.UserRole)["hash"] == file_hash)


def _cell(strip, file_hash):
    index = strip.model().index(_row(strip, file_hash), 0)
    strip.scrollTo(index)
    return strip.visualRect(index).center()


def _still(win):
    """The photos in their places, without the glide."""
    view = win.canvas.targets_view
    view._glide.setCurrentTime(view._glide.duration())
    return view._places()


def _move_event(widget, pos, buttons):
    pos = QPointF(pos)
    return QMouseEvent(
        QEvent.Type.MouseMove, pos, widget.mapToGlobal(pos), Qt.MouseButton.NoButton, buttons, Qt.KeyboardModifier.NoModifier
    )


def _carry(view, file_hash, pos, drop=False, shape=QSizeF(6, 4)):
    """A photo from the strip is over this point of the page. Returns the place kept for it."""
    photo, pointer = Carried(file_hash, shape), view.mapToGlobal(pos).toPoint()
    view.carry(photo, pointer)
    gap = view._gap
    if drop:
        view.let_go(photo, pointer, QRect(pointer - QPoint(30, 20), QSize(60, 40)))
        view.carry_ended()
    return None if gap is None else gap.at


def _second_place(view):
    """A point in the top right part of the page, where the second of three photos goes."""
    return QPointF(view.width() * 0.75, view.height() * 0.25)


def test_clicks_in_the_strip_choose_the_photos_and_open_none(win, strip, qapp):
    page = win.state.targets_page
    with patch.object(win.controller.session, "select_file") as opened:
        QTest.mouseClick(strip.viewport(), Qt.MouseButton.LeftButton, pos=_cell(strip, "c"))
        assert _order(page) == ["Bright scene", "Dark scene", "c"]
        assert strip._marked_rows() == {_row(strip, name) for name in _order(page)}
        for n in range(1, 8):
            # Quick clicks as Qt has them: every second press is a double click.
            (QTest.mousePress if n % 2 else QTest.mouseDClick)(
                strip.viewport(), Qt.MouseButton.LeftButton, pos=_cell(strip, "Bright scene")
            )
            QTest.mouseRelease(strip.viewport(), Qt.MouseButton.LeftButton, pos=_cell(strip, "Bright scene"))
            assert _order(page) == ["Bright scene", "Dark scene", "c"][n % 2 :]  # each counts, and it has its old place
            assert strip._marked_rows() == {_row(strip, name) for name in _order(page)}
        QTest.mouseClick(strip.viewport(), Qt.MouseButton.RightButton, pos=_cell(strip, "d"))
        with patch.object(type(win.file_browser), "build_frame_menu") as menu:
            win.file_browser._show_context_menu(_cell(strip, "d"))
        assert not menu.called and not opened.called
        assert win.state.targets_page is page and win.canvas.targets_view.hasFocus()  # Enter still keeps
        win.controller.cancel_proof()
        QTest.mouseClick(strip.viewport(), Qt.MouseButton.LeftButton, pos=_cell(strip, "d"))
        qapp.processEvents()
        assert opened.called


@pytest.fixture
def held(win, strip, qapp):
    """Photo c, lifted from the strip and held over the page. Moves with `held(pos)`, a point of the page."""
    source, view, at = strip.viewport(), win.canvas.targets_view, _cell(strip, "c")

    def hold(pos):
        qapp.sendEvent(source, _move_event(source, source.mapFromGlobal(view.mapToGlobal(pos).toPoint()), Qt.MouseButton.LeftButton))

    hold.release = lambda pos: QTest.mouseRelease(
        source, Qt.MouseButton.LeftButton, pos=source.mapFromGlobal(view.mapToGlobal(pos).toPoint())
    )
    QTest.mousePress(source, Qt.MouseButton.LeftButton, pos=at)
    qapp.sendEvent(source, _move_event(source, at - QPoint(0, 2), Qt.MouseButton.LeftButton))
    assert not strip.carried.active and QApplication.overrideCursor() is None  # a shaky click is no drag
    hold(_still(win)[0].center())
    yield hold
    strip.carried.call_off()
    assert QApplication.overrideCursor() is None


def test_the_pointer_holds_the_photo_where_it_was_pressed(win, strip, held):
    photo, view, index = strip.carried, win.canvas.targets_view, strip.model().index(_row(strip, "c"), 0)
    cell, center = strip.visualRect(index), _still(win)[0].center()
    assert photo.isVisible() and QApplication.overrideCursor().shape() == Qt.CursorShape.ClosedHandCursor
    assert photo.width() == pytest.approx(cell.width() * 0.6, abs=1)
    for move in (QPointF(), QPointF(40, 25)):
        held(center + move)
        offset = view.mapToGlobal(center + move).toPoint() - photo.pos()
        assert (offset - photo.rect().center()).manhattanLength() <= 3  # it was pressed in its middle
    assert view._gap is not None
    image = photo.grab().toImage()
    assert image.pixelColor(image.rect().center()).alpha() > 200


def test_a_release_that_another_window_took_ends_the_drag(win, qapp, strip, held):
    held(_still(win)[0].center())
    assert strip.carried.active
    source = strip.viewport()
    qapp.sendEvent(source, _move_event(source, QPointF(5, 5), Qt.MouseButton.NoButton))
    assert not strip.carried.active and win.canvas.targets_view._gap is None and QApplication.overrideCursor() is None


@pytest.mark.parametrize("dragged", (False, True))
def test_a_page_that_closes_under_the_button_leaves_the_selection_alone(win, qapp, strip, dragged):
    source, rows = strip.viewport(), [strip.model().index(_row(strip, name), 0) for name in ("Bright scene", "c", "d")]
    strip.scrollTo(rows[0])
    cells = [strip.visualRect(index).center() for index in rows]
    assert all(source.rect().contains(cell) for cell in cells)
    before = {index.row() for index in strip.selectionModel().selectedIndexes()}
    QTest.mousePress(source, Qt.MouseButton.LeftButton, pos=cells[0])
    if dragged:
        qapp.sendEvent(source, _move_event(source, cells[1], Qt.MouseButton.LeftButton))
        assert strip.carried.active
    with patch.object(win.controller.session, "select_file") as opened:
        win.controller.cancel_proof()
        for cell in cells[1:]:
            qapp.sendEvent(source, _move_event(source, cell, Qt.MouseButton.LeftButton))
        QTest.mouseRelease(source, Qt.MouseButton.LeftButton, pos=cells[2])
        qapp.processEvents()
        assert {index.row() for index in strip.selectionModel().selectedIndexes()} == before and not opened.called
        QTest.mouseClick(source, Qt.MouseButton.LeftButton, pos=cells[1])  # the next one is the list's again
        assert opened.call_args.args[0] == 2


def test_the_strip_dims_what_is_not_on_the_page(win, strip, qapp, monkeypatch):
    icon = QIcon(QPixmap.fromImage(_picture(200).scaled(60, 40)))
    monkeypatch.setattr(win.state, "thumbnails", {asset_thumbnail_key(a): icon for a in win.state.uploaded_files})
    win.controller.session.asset_model.refresh()

    def shade(file_hash, **state):
        image = strip._ghost(strip.model().index(_row(strip, file_hash), 0), **state).toImage()
        return image.pixelColor(image.rect().center()).lightness()

    on, off = shade("Dark scene"), shade("c")
    assert on == 200 > off
    assert shade("c", state=QStyle.StateFlag.State_MouseOver) == on  # so the photo the pointer takes is a bright one
    win.controller.toggle_on_targets_page("c")
    assert shade("c") == on
    win.controller.cancel_proof()
    assert shade("c") == shade("Dark scene") == off


def test_letting_go_adds_the_photo_and_frees_the_pointer(win, strip, held):
    page, view = win.state.targets_page, win.canvas.targets_view
    held(_second_place(view))
    assert view._gap.at == 1
    held.release(_second_place(view))
    assert _order(page) == ["Bright scene", "c", "Dark scene"]
    assert not strip.carried.isVisible() and QApplication.overrideCursor() is None
    assert view._gap is None


def test_letting_go_outside_the_page_adds_nothing(win, strip, held):
    held(QPointF(50, win.canvas.targets_view.height() + 60))
    assert win.canvas.targets_view._gap is None
    held.release(QPointF(50, win.canvas.targets_view.height() + 60))
    assert len(win.state.targets_page.photos) == 2 and not strip.carried.active


def test_esc_calls_the_drag_off_and_not_the_page(win, strip, held, qapp):
    QTest.keyClick(win.canvas.targets_view, Qt.Key.Key_Escape)
    qapp.processEvents()
    assert win.state.targets_page is not None and not strip.carried.active
    held.release(_still(win)[0].center())
    assert len(win.state.targets_page.photos) == 2


@pytest.mark.parametrize("end", ("the page closes", "another app comes up"))
def test_a_drag_does_not_outlive_its_page_or_its_app(win, strip, held, qapp, end):
    if end == "the page closes":
        win.controller.keep_proof()
    else:
        qapp.sendEvent(qapp, QEvent(QEvent.Type.ApplicationDeactivate))
    assert not strip.carried.active and not strip.carried.isVisible() and QApplication.overrideCursor() is None


def test_the_open_hand_shows_what_can_be_dragged(win, strip):
    assert strip.viewport().cursor().shape() == Qt.CursorShape.OpenHandCursor
    win.controller.cancel_proof()
    assert strip.viewport().cursor().shape() == Qt.CursorShape.ArrowCursor


def test_the_photos_make_room_while_one_is_carried(win, strip, qapp):
    """What the pointer shows is what it gets: letting go moves nothing."""
    view, page = win.canvas.targets_view, win.state.targets_page
    apart, middle = _still(win), _second_place(view)
    view.grab()
    assert _carry(view, "c", middle) == 1
    assert view._glide.state() == view._glide.State.Running and view._rects() == apart  # they start from there
    first, second = _still(win)
    gap = view._lay_out()[1]
    assert first.right() < gap.left() and first.bottom() < second.top() and gap.size() == first.size()
    assert _order(page) == ["Bright scene", "Dark scene"]
    _carry(view, "c", middle, drop=True)
    assert _order(page) == ["Bright scene", "c", "Dark scene"]
    assert _still(win) == [first, gap, second]


def test_they_close_up_when_it_leaves_the_page(win, strip, qapp):
    view = win.canvas.targets_view
    apart = _still(win)
    _carry(view, "c", _second_place(view))
    assert _still(win) != apart
    assert _carry(view, "c", QPointF(view.width() / 2, view.height() + 40)) is None
    assert _still(win) == apart
    _carry(view, "c", _second_place(view))
    view.carry_ended()
    assert _still(win) == apart


@pytest.mark.parametrize("count", range(1, 8))
def test_the_gap_stays_put_under_a_pointer_that_does(win, strip, count):
    """Moving photos aside puts others under the pointer, which must not send the gap on."""
    view, page = win.canvas.targets_view, win.state.targets_page
    shapes = [(6, 4), (4, 6), (5, 5), (12, 5), (4, 5), (3, 2), (5, 7)]
    page.photos = [SamplePhoto("", f"{i}", f"{i}", key=i, levels=[QImage(*shapes[i], QImage.Format.Format_RGB888)]) for i in range(count)]
    seen = set()
    for x in range(20, view.width(), 97):
        for y in range(20, view.height(), 83):
            at = _carry(view, "c", QPointF(x, y), shape=QSizeF(4, 5))
            seen.add(at)
            assert all(_carry(view, "c", QPointF(x, y), shape=QSizeF(4, 5)) == at for _ in range(3))
    assert seen == set(range(count + 1))  # and every place can be had


@pytest.mark.parametrize("most", (8, 3), ids=("room", "full"))
def test_a_drag_from_the_strip_moves_a_photo_that_is_there(win, strip, qapp, monkeypatch, most):
    """As one on the page does: nothing comes, goes or prints."""
    monkeypatch.setattr("negpy.desktop.targets_page.MOST_PHOTOS", most)
    view, page = win.canvas.targets_view, win.state.targets_page
    win.controller.toggle_on_targets_page("c")
    places, asked = _still(win), len(page._samples.asked)
    view.grab()
    assert _carry(view, "c", places[0].center(), shape=QSizeF(1, 9)) == 0  # its own shape counts, not the thumbnail's
    assert view._lay_out()[1].size() == places[2].size() and _order(page)[-1] == "c"
    moved = _still(win)
    shown = view.grab().toImage()
    at = (view._lay_out()[1].center() * shown.devicePixelRatio()).toPoint()
    assert shown.pixelColor(at).lightness() not in (10, 20, 200)  # an empty place, not the photo
    with patch.object(win.controller, "set_status") as status:
        _carry(view, "c", places[0].center(), drop=True)
    assert _order(page) == ["c", "Bright scene", "Dark scene"] and view._landing == page.photos[0].key
    assert view._rects()[0].size() == QSizeF(60, 40) and view._lifted is None and view._gap is None
    assert _still(win) == [moved[2], moved[0], moved[1]]
    assert len(page._samples.asked) == asked and not status.called
    assert not page._samples.dropped and not page._samples.resting


def test_it_is_back_in_its_place_when_the_drag_ends_elsewhere(win, strip, qapp):
    view, page = win.canvas.targets_view, win.state.targets_page
    apart = _still(win)
    beside, below = apart[0].center(), QPointF(view.width() / 2, view.height() + 40)
    for end in (lambda: _carry(view, "Dark scene", below), lambda: _carry(view, "Dark scene", below, drop=True), view.carry_ended):
        assert _carry(view, "Dark scene", beside) == 0
        end()
        assert view._lifted is None and view._gap is None
        assert _order(page) == ["Bright scene", "Dark scene"] and _still(win) == apart
    _carry(view, "Dark scene", beside)
    win.controller.cancel_proof()
    view.carry_ended()
    assert view._lifted is None  # the next page has the same keys


def test_only_a_page_with_room_has_a_place_for_another(win, strip, monkeypatch):
    view, page = win.canvas.targets_view, win.state.targets_page
    first = _still(win)[0]
    assert _carry(view, "c", first.center()) == 0
    monkeypatch.setattr("negpy.desktop.targets_page.MOST_PHOTOS", 2)
    with patch.object(win.controller, "set_status") as status:
        assert _carry(view, "c", first.center(), drop=True) is None  # no gap promises a place
    assert status.called and _order(page) == ["Bright scene", "Dark scene"]


def test_the_gap_is_drawn(win, strip, qapp):
    view = win.canvas.targets_view
    with patch("sys.excepthook") as hook:
        _carry(view, "c", QPointF(view.rect().center()))
        _still(win)
        image, gap = view.grab().toImage(), view._lay_out()[1]
        hook.assert_not_called()
    ratio = image.devicePixelRatio()
    ground = image.pixelColor(1, 1)
    assert image.pixelColor((gap.center() * ratio).toPoint()) != ground
    edge = image.pixelColor((QPointF(gap.left() + 1, gap.center().y()) * ratio).toPoint())
    assert edge.red() > edge.green() + 40


def test_a_photo_without_a_picture_has_the_place_of_its_print(win, strip, qapp):
    """Its print then moves nothing."""
    view, page = win.canvas.targets_view, win.state.targets_page
    page.add(_frame("sq")._replace(stand_in=QImage(), shape=QSizeF(30, 30)), 1)
    before = _still(win)
    view.grab()
    assert before[1].width() == pytest.approx(before[1].height())
    page._samples.printed.emit(page.photos[1].key, 1, [QImage(100, 101, QImage.Format.Format_RGB888)])
    assert view._glide.state() != view._glide.State.Running
    assert all((a.center() - b.center()).manhattanLength() < 3 for a, b in zip(before, _still(win)))


def test_a_print_of_another_shape_glides_in_and_keeps_its_shape(win, strip, qapp):
    view, page = win.canvas.targets_view, win.state.targets_page
    before = _still(win)
    view.grab()
    page._samples.printed.emit(0, 1, [QImage(100, 100, QImage.Format.Format_RGB888)])
    assert view._glide.state() == view._glide.State.Running
    view._glide.setCurrentTime(90)
    first, end = view._rects()[0], view._places()[0]
    assert first.width() == pytest.approx(first.height()) and end.width() == pytest.approx(end.height())
    assert view._rects()[1] != view._places()[1] != before[1]


def test_the_gap_for_a_photo_from_the_strip_has_the_shape_of_its_print(win, strip, qapp):
    assert strip.print_shape == win.controller.print_shape
    strip.print_shape = lambda asset: QSizeF(1, 2) if asset["hash"] == "c" else QSizeF()
    lifted = []
    strip.carried.moved.connect(lambda photo, _: lifted.append(photo.shape))
    for name in "cd":
        at = _cell(strip, name)
        strip._lift_photo(strip.model().index(_row(strip, name), 0), at, strip.viewport().mapToGlobal(at))
        strip.carried.carry(strip.viewport().mapToGlobal(at))
        strip.carried.call_off()
    assert lifted[0] == QSizeF(1, 2) and lifted[-1] == QSizeF(
        strip.itemDelegate().picture_aspect(strip.model().index(_row(strip, "d"), 0)), 1
    )


def test_a_dropped_photo_glides_from_the_pointer(win, strip, qapp):
    view = win.canvas.targets_view
    where = QPointF(view.rect().center()) + QPointF(30, 20)
    _carry(view, "c", where)
    _still(win)
    view.grab()
    _carry(view, "c", where, drop=True)
    assert view._glide.state() == view._glide.State.Running
    start, end = view._rects(), view._places()
    assert start[1].size() == QSizeF(60, 40) and (start[1].center() - where).manhattanLength() <= 2
    assert [start[0], start[2]] == [end[0], end[2]]
    assert _still(win) == view._rects() == end


# --- another order ---


@pytest.fixture
def three(win, strip, qapp):
    """The page with three photos, and a pointer that drags the first: `three(pos)`, `three.release(pos)`."""
    view, page = win.canvas.targets_view, win.state.targets_page
    win.controller.toggle_on_targets_page("c")
    page._samples.give(10, 20)
    page._samples.printed.emit(page.photos[2].key, len(page._samples.asked), [_picture(150)])
    places = _still(win)

    def drag(pos):
        qapp.sendEvent(view, _move_event(view, pos, Qt.MouseButton.LeftButton))

    drag.release = lambda pos: QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=pos.toPoint())
    drag.places = places
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=places[0].center().toPoint())
    drag(places[0].center() + QPointF(2, 0))
    assert not view.carried.active
    yield drag
    view.carried.call_off()
    assert QApplication.overrideCursor() is None


def test_a_photo_of_the_page_is_dragged_to_another_place(win, three):
    view, page = win.canvas.targets_view, win.state.targets_page
    asked = len(page._samples.asked)
    three(three.places[0].center() + QPointF(30, 0))
    assert view.carried.isVisible() and view._gap.at == 0 and _still(win) == three.places  # its own place is the gap
    three(three.places[2].center())
    assert view._gap.at == 2 and _order(page)[0] == "Bright scene"
    before = _still(win)
    three.release(three.places[2].center())
    assert _order(page) == ["Dark scene", "c", "Bright scene"] and not view.carried.isVisible()
    assert sorted(rect.x() for rect in _still(win)) == sorted(rect.x() for rect in before)
    assert page.rearranged and len(page._samples.asked) == asked and not page._samples.dropped
    page.remove(1)
    page.reset_layout()
    assert _order(page) == ["Bright scene", "Dark scene"]


def test_the_lifted_photo_leaves_its_place_and_glides_from_the_pointer(win, three):
    view = win.canvas.targets_view
    target = three.places[1].center()
    three(three.places[0].center() + QPointF(30, 0))
    three(target)
    _still(win)
    image, gap = view.grab().toImage(), view._lay_out()[1]
    assert image.pixelColor((gap.center() * image.devicePixelRatio()).toPoint()).lightness() not in (10, 20, 150)
    held = view.carried.geometry()
    three.release(target)
    start = view._rects()[1]
    assert QRect(view.mapToGlobal(start.topLeft()).toPoint(), start.size().toSize()) == held
    assert view._landing == win.state.targets_page.photos[1].key


def test_the_lifted_photo_has_the_same_size_on_a_sharper_screen(win, three, monkeypatch):
    view = win.canvas.targets_view
    monkeypatch.setattr(view, "devicePixelRatioF", lambda: 2.0)
    three(three.places[0].center() + QPointF(30, 0))
    assert view.carried.active and view.carried.width() == pytest.approx(three.places[0].width() * 0.6, abs=1)


def test_the_strip_takes_the_keys_only_without_the_page(win, strip):
    assert strip.focusPolicy() == Qt.FocusPolicy.NoFocus
    win.controller.cancel_proof()
    assert strip.focusPolicy() == Qt.FocusPolicy.StrongFocus


def test_esc_puts_the_photo_back(win, three, qapp):
    view, page = win.canvas.targets_view, win.state.targets_page
    three(three.places[2].center())
    QTest.keyClick(view, Qt.Key.Key_Escape)
    qapp.processEvents()
    assert win.state.targets_page is page and not view.carried.active
    assert _order(page) == ["Bright scene", "Dark scene", "c"] and _still(win) == three.places
    three.release(three.places[2].center())
    assert _order(page) == ["Bright scene", "Dark scene", "c"]


def test_a_photo_let_go_outside_lands_in_its_last_gap(win, three):
    view, page = win.canvas.targets_view, win.state.targets_page
    three(three.places[1].center())
    outside = QPointF(three.places[1].center().x(), view.height() + 80)
    three(outside)
    assert view._gap.at == 1
    three.release(outside)
    assert _order(page) == ["Dark scene", "Bright scene", "c"]


def test_a_lifted_photo_that_cannot_be_printed_is_let_go(win, three):
    view, page = win.canvas.targets_view, win.state.targets_page
    three(three.places[1].center())
    page._samples.failed.emit(0)
    assert _order(page) == ["Dark scene", "c"] and not view.carried.active and view._gap is None
    assert len(_still(win)) == 2


def test_the_page_can_close_during_a_drag(win, three):
    three(win.canvas.targets_view._places()[1].center())
    win.controller.cancel_proof()
    assert not win.canvas.targets_view.carried.isVisible() and QApplication.overrideCursor() is None


def test_the_open_hand_is_over_the_photos_that_can_move(win, strip, qapp):
    view, page = win.canvas.targets_view, win.state.targets_page

    def hand_at(pos):
        qapp.sendEvent(view, _move_event(view, pos, Qt.MouseButton.NoButton))
        return view.cursor().shape() == Qt.CursorShape.OpenHandCursor

    assert hand_at(_still(win)[1].center()) and not hand_at(QPointF(2, 2))
    assert view.remove_btn.cursor().shape() == Qt.CursorShape.ArrowCursor
    page.remove(0)
    alone = _still(win)[0].center()
    assert not hand_at(alone)
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=alone.toPoint())
    qapp.sendEvent(view, _move_event(view, alone + QPointF(60, 0), Qt.MouseButton.LeftButton))
    assert not view.carried.active
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=alone.toPoint())


def test_the_photo_under_the_pointer_can_be_taken_off(win, strip, qapp):
    view, page = win.canvas.targets_view, win.state.targets_page
    first, second = _still(win)
    none = Qt.MouseButton.NoButton
    assert view.remove_btn.isHidden()
    qapp.sendEvent(view, _move_event(view, second.center(), none))
    assert view.remove_btn.isVisible() and second.contains(QRectF(view.remove_btn.geometry()))
    qapp.sendEvent(view, _move_event(view, QPointF(2, 2), none))
    assert view.remove_btn.isHidden()
    qapp.sendEvent(view, _move_event(view, first.center(), none))
    QTest.mouseClick(view.remove_btn, Qt.MouseButton.LeftButton)
    assert _order(page) == ["Dark scene"] and view.remove_btn.isHidden()
    (alone,) = _still(win)
    qapp.sendEvent(view, _move_event(view, alone.center(), none))
    assert view.remove_btn.isHidden()  # the last one stays


def _said(view) -> list:
    """(place, words) of each caption."""
    drawn = []

    class Pen(QPainter):
        def drawText(self, at, words):  # noqa: N802
            if words:
                drawn.append((at.x(), at.x() + QFontMetricsF(self.font()).horizontalAdvance(words), words))
            super().drawText(at, words)

    with patch.object(targets_view, "QPainter", Pen):
        view.grab()
    return drawn


@pytest.mark.parametrize("width, words", ((400, ["Bright scene", "No change"]), (100, ["No change"]), (60, ["No change"])))
def test_a_name_gives_way_to_the_note(win, width, words):
    """Beside it, "Bright scene" would be "B…e" on a narrow photo."""
    view, photo = win.canvas.targets_view, win.state.targets_page.photos[0]
    photo.unchanged = True
    place = QRectF(20, 20, width, 60)
    with patch.object(view, "_rects", return_value=[place]):
        said = _said(view)
    assert [word for *_, word in said] == words
    assert (said[0][0] + said[-1][1]) / 2 == pytest.approx(place.center().x(), abs=1)


def test_a_long_file_name_stays_under_its_photo(win, strip, qapp):
    view, page = win.canvas.targets_view, win.state.targets_page
    page.photos[0].name, page.photos[0].file_name = "", "a very long name " * 40
    places = _still(win)
    left, right, words = _said(view)[0]
    assert words.startswith("a very") and "…" in words
    assert (left + right) / 2 == pytest.approx(places[0].center().x(), abs=1)
    assert left > 0 and right < places[1].left() and right - left <= places[0].width()
