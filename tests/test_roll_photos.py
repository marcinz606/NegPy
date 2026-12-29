from unittest.mock import MagicMock

import pytest
from PIL import Image
from PyQt6.QtGui import QImage

from negpy.desktop.view.widgets import roll_details
from negpy.desktop.view.widgets.roll_details import RollDetails
from negpy.desktop.workers import roll_photos
from negpy.desktop.workers.roll_photos import MAX_PHOTOS, RollPhotosJob, roll_photo, spread
from negpy.kernel.image.logic import calculate_file_hash
from negpy.services.assets.rolls import roll_edit_hash
from negpy.services.assets.thumbnails import thumbnail_cache_key


@pytest.mark.parametrize("count", [0, 1, 5, 6, 7, 800])
def test_a_spread_is_short_ordered_and_starts_at_the_first_photo(count):
    paths = [f"{i:04}" for i in range(count)]
    picked = spread(reversed(paths))
    assert len(picked) == len(set(picked)) == min(count, MAX_PHOTOS)
    assert picked == sorted(picked) and picked[:1] == paths[:1]


def _store(**by_key):
    store = MagicMock()
    store.get_thumbnail.side_effect = by_key.get
    return store


def test_a_photo_comes_from_the_cache_and_the_rolls_own_edit_goes_first(tmp_path, monkeypatch):
    path = tmp_path / "a.nef"
    path.write_bytes(b"x")
    file_hash = calculate_file_hash(str(path))
    shared, own = Image.new("RGB", (9, 6), "blue"), Image.new("RGB", (9, 6), "red")
    decode = MagicMock()
    monkeypatch.setattr(roll_photos, "get_thumbnail_worker", decode)
    keys = {thumbnail_cache_key(file_hash, False): shared, thumbnail_cache_key(roll_edit_hash(file_hash, "r1"), False): own}

    assert roll_photo(str(path), "r1", _store(**keys)).pixelColor(0, 0).red() == 255
    assert roll_photo(str(path), "r2", _store(**keys)).pixelColor(0, 0).blue() == 255
    decode.assert_not_called()


def test_an_uncached_photo_reads_only_the_preview_in_the_file_and_caches_nothing(tmp_path, monkeypatch):
    path = tmp_path / "a.nef"
    path.write_bytes(b"x")
    decode = MagicMock(return_value=None)
    monkeypatch.setattr(roll_photos, "get_thumbnail_worker", decode)
    store = _store()

    assert roll_photo(str(path), "r", store).isNull()

    assert decode.call_args.kwargs["fast_only"] is True
    assert store not in decode.call_args.args and "asset_store" not in decode.call_args.kwargs
    store.save_thumbnail.assert_not_called()


def test_a_cancelled_job_reads_no_further_photo(monkeypatch):
    read: list = []
    job = RollPhotosJob(["a", "b", "c"], "r", None, "")

    def photo(path, *_args):
        read.append(path)
        job.cancel()
        return QImage()

    monkeypatch.setattr(roll_photos, "roll_photo", photo)
    job.run()
    assert read == ["a"]


@pytest.fixture
def jobs(monkeypatch):
    started: list = []
    monkeypatch.setattr(roll_details.QThreadPool, "globalInstance", lambda: MagicMock(start=started.append))
    return started


def _show(card, roll_id, photos=("a",)):
    card.show_roll(roll_id, roll_id, "1 photo", list(photos), "", is_open=False, missing=False)


def test_only_the_roll_the_selection_rests_on_is_read(qapp, jobs):
    card = RollDetails(None)
    card.show()
    for roll_id in ("r1", "r2", "r3"):
        _show(card, roll_id)
    assert not jobs and card._timer.isActive()

    card._load()
    assert [job._args[0] for job in jobs] == ["r3"]
    _show(card, "r3")
    card._load()
    assert len(jobs) == 1, "the same roll is not read again"

    _show(card, "r4")
    assert jobs[0]._cancelled.is_set()


def test_a_hidden_card_reads_nothing(qapp, jobs):
    card = RollDetails(None)
    _show(card, "r1")
    card._load()
    assert not jobs


def test_a_roll_without_any_preview_says_so(qapp):
    card = RollDetails(None)
    _show(card, "r1", ("a", "b"))
    card.strip.set_image(0, QImage())
    assert not card.strip.message()
    card.strip.set_image(1, QImage())
    assert card.strip.message() and not card.strip.images()
    card.strip.set_image(1, QImage(9, 6, QImage.Format.Format_RGB888))
    assert not card.strip.message() and len(card.strip.images()) == 1
