from unittest.mock import patch

import numpy as np
from PIL import Image

from negpy.infrastructure.storage.local_asset_store import LocalAssetStore
from negpy.kernel.system.config import APP_CONFIG
from negpy.services.assets import thumbnails
from negpy.services.assets.thumbnail_fingerprint import OLD_QUICK, QUICK, decode_comment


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


def _stored(tmp_path, mark) -> LocalAssetStore:
    store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    store.initialize()
    ts = APP_CONFIG.thumbnail_size
    store.save_thumbnail(thumbnails.thumbnail_cache_key("h", False), Image.new("RGB", (ts, ts), (0, 0, 200)), fingerprint=mark)
    return store


def _decodes(store, **kwargs) -> tuple:
    source = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))
    with patch.object(thumbnails, "decode_bounded_source_preview", return_value=source) as decode:
        thumb = thumbnails.get_thumbnail_worker("/x.tif", "h", asset_store=store, **kwargs)
    return decode.call_count, thumb


def test_an_old_quick_thumbnail_is_made_again_once(tmp_path) -> None:
    store = _stored(tmp_path, OLD_QUICK)

    assert _decodes(store, remake=())[0] == 1
    assert store.get_thumbnail_fingerprint(thumbnails.thumbnail_cache_key("h", False)) == QUICK
    assert _decodes(store, remake=())[0] == 0


def test_a_thumbnail_made_again_is_stored_as_its_frame_stands(tmp_path) -> None:
    """Quitting or leaving the roll right after the write must not lose the turn."""
    source = Image.fromarray(np.kron(np.array([[10, 90], [170, 250]], np.uint8), np.ones((64, 64), np.uint8))).convert("RGB")
    steps = [Image.Transpose.ROTATE_90, Image.Transpose.FLIP_LEFT_RIGHT]
    store = _stored(tmp_path, OLD_QUICK)
    with patch.object(thumbnails, "decode_bounded_source_preview", return_value=source.copy()):
        untouched = thumbnails.get_thumbnail_worker("/x.tif", "h")
        turned = thumbnails.get_thumbnail_worker("/x.tif", "h", asset_store=store, remake=steps)

    want = untouched.transpose(steps[0]).transpose(steps[1])
    stored = store.get_thumbnail(thumbnails.thumbnail_cache_key("h", False))
    assert np.array_equal(np.asarray(turned), np.asarray(want))
    assert np.abs(np.asarray(stored, int) - np.asarray(want, int)).mean() < 3
    assert not np.array_equal(np.asarray(want), np.asarray(untouched))


def test_a_caller_that_does_not_ask_gets_the_old_quick_thumbnail(tmp_path) -> None:
    store = _stored(tmp_path, OLD_QUICK)

    assert _decodes(store)[0] == 0
    assert store.get_thumbnail_fingerprint(thumbnails.thumbnail_cache_key("h", False)) == OLD_QUICK


def test_a_rendered_thumbnail_is_never_made_again(tmp_path) -> None:
    for mark in ("rendered-fp", None):
        assert _decodes(_stored(tmp_path, mark), remake=())[0] == 0


def test_a_new_quick_thumbnail_carries_its_mark_like_a_stored_one(tmp_path) -> None:
    store = LocalAssetStore(str(tmp_path / "cache"), str(tmp_path / "icc"))
    store.initialize()

    for decodes in (1, 0):
        count, thumb = _decodes(store)
        assert (count, decode_comment(thumb.info.get("comment"))) == (decodes, QUICK)
