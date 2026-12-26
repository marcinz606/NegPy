from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from negpy.infrastructure.storage.local_asset_store import LocalAssetStore
from negpy.kernel.system.config import APP_CONFIG
from negpy.services.assets import thumbnails
from negpy.services.assets.thumbnail_fingerprint import OLD_QUICK, QUICK, placed, read_mark


def test_a_quick_thumbnail_never_replaces_a_rendered_one_saved_during_its_decode(tmp_path) -> None:
    store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    store.initialize()
    key = thumbnails.thumbnail_cache_key("h", False)
    rendered = Image.new("RGB", (8, 8), (200, 0, 0))

    def decode_while_a_render_lands(*_a, **_k):
        store.save_thumbnail(key, rendered, fingerprint="rendered-fp")
        return Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))

    with patch.object(thumbnails, "decode_bounded_source_preview", side_effect=decode_while_a_render_lands):
        thumbnails.get_thumbnail_worker("/x.tif", "h", asset_store=store)

    assert store.get_thumbnail_fingerprint(key) == "rendered-fp"


@pytest.mark.parametrize(
    ("stored", "rotation", "looked_at", "decodes", "becomes"),
    [
        (QUICK, 1, False, 1, placed((1, False, False))),
        (QUICK, 0, False, 0, placed((0, False, False))),
        (QUICK, 0, True, 1, placed((0, False, False))),
        (OLD_QUICK, 0, False, 1, placed((0, False, False))),
        (OLD_QUICK, 3, True, 1, placed((3, False, False))),
        (placed((0, False, False)), 1, True, 0, placed((0, False, False))),
        (placed((3, True, False)), 0, True, 0, placed((3, True, False))),
        (placed((1, False, False)), 1, True, 0, placed((1, False, False))),
        ("a-render", 1, True, 0, "a-render"),
        (None, 1, True, 0, None),
    ],
)
def test_a_quick_thumbnail_is_made_again_at_most_once(tmp_path, stored, rotation: int, looked_at: bool, decodes: int, becomes) -> None:
    """Nothing tells whether a plain quick one is turned with its frame. The new one is marked, so it is made again once.
    Before Auto Orient looks at a frame that has no turn, the plain one stands as the file does, and only gets its mark.
    The oldest ones measured the film holder too, so each is made again."""
    store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    store.initialize()
    key = thumbnails.thumbnail_cache_key("h", False)
    store.save_thumbnail(key, Image.new("RGB", (APP_CONFIG.thumbnail_size,) * 2), fingerprint=stored)

    with patch.object(thumbnails, "decode_bounded_source_preview", return_value=Image.new("RGB", (16, 16))) as decode:
        for _ in range(2):
            thumb = thumbnails.get_thumbnail_worker(
                "/x.tif", "h", asset_store=store, orientation=(rotation, False, False), looked_at=looked_at, remake=True
            )

    assert decode.call_count == decodes
    assert read_mark(thumb) == becomes
    assert store.get_thumbnail_fingerprint(key) == becomes


@pytest.mark.parametrize("mark", [QUICK, OLD_QUICK])
def test_a_caller_that_does_not_ask_gets_the_quick_thumbnail_as_it_is(tmp_path, mark: str) -> None:
    """Library indexing does not know the Film Mode, so it would store a slide inverted."""
    store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    store.initialize()
    key = thumbnails.thumbnail_cache_key("h", False)
    store.save_thumbnail(key, Image.new("RGB", (APP_CONFIG.thumbnail_size,) * 2), fingerprint=mark)
    assert _decodes(store, orientation=(1, False, False), looked_at=True)[0] == 0
    assert store.get_thumbnail_fingerprint(key) == mark


@pytest.mark.parametrize("mark", [QUICK, OLD_QUICK])
@pytest.mark.parametrize(("fast_only", "kept"), [(False, True), (True, False)])
def test_a_quick_thumbnail_stays_when_it_cannot_be_made_again(tmp_path, fast_only: bool, kept: bool, mark: str) -> None:
    """The fast pass leaves the frame to the slow one, so only the slow one falls back."""
    store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    store.initialize()
    store.save_thumbnail(thumbnails.thumbnail_cache_key("h", False), Image.new("RGB", (APP_CONFIG.thumbnail_size,) * 2), fingerprint=mark)
    for failure in ({"return_value": None}, {"side_effect": OSError("unreadable")}):
        with patch.object(thumbnails, "decode_bounded_source_preview", **failure):
            thumb = thumbnails.get_thumbnail_worker(
                "/x.tif", "h", asset_store=store, orientation=(1, False, False), remake=True, fast_only=fast_only
            )
        assert (thumb is not None) == kept


def test_a_thumbnail_made_again_is_stored_as_its_frame_stands(tmp_path) -> None:
    """Quitting or leaving the roll right after the write must not lose the turn."""
    source = Image.fromarray(np.kron(np.array([[10, 90], [170, 250]], np.uint8), np.ones((64, 64), np.uint8))).convert("RGB")
    store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    store.initialize()
    key = thumbnails.thumbnail_cache_key("h", False)
    store.save_thumbnail(key, Image.new("RGB", (APP_CONFIG.thumbnail_size,) * 2, (0, 0, 200)), fingerprint=OLD_QUICK)
    with patch.object(thumbnails, "decode_bounded_source_preview", side_effect=lambda *_a, **_k: source.copy()):
        untouched = thumbnails.get_thumbnail_worker("/x.tif", "h")
        turned = thumbnails.get_thumbnail_worker("/x.tif", "h", asset_store=store, orientation=(1, True, False), remake=True)

    want = untouched.transpose(Image.Transpose.ROTATE_90).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    assert np.array_equal(np.asarray(turned), np.asarray(want))
    assert np.abs(np.asarray(store.get_thumbnail(key), int) - np.asarray(want, int)).mean() < 3
    assert not np.array_equal(np.asarray(want), np.asarray(untouched))


def _decodes(store, **kwargs) -> tuple:
    source = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))
    with patch.object(thumbnails, "decode_bounded_source_preview", return_value=source) as decode:
        thumb = thumbnails.get_thumbnail_worker("/x.tif", "h", asset_store=store, **kwargs)
    return decode.call_count, thumb


def test_a_new_quick_thumbnail_carries_its_mark_like_a_stored_one(tmp_path) -> None:
    store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    store.initialize()

    for decodes in (1, 0):
        count, thumb = _decodes(store)
        assert (count, read_mark(thumb)) == (decodes, placed((0, False, False)))
