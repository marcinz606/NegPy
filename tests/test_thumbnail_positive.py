import unittest
from itertools import product
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import negpy_core
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.image.logic import apply_geometry_orientation, srgb_to_linear, uint8_to_float32
from negpy.services.assets.thumbnails import (
    _picture_area,
    get_thumbnail_worker,
    preview_positive,
    thumbnail_cache_key,
    turned_image,
)


def _orange_mask_negative() -> Image.Image:
    """A C41-looking negative: orange base (R >> B) with a dark patch where the scene
    was bright, and a light patch where the scene was dark."""
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[:, :] = (210, 130, 60)
    arr[:32, :] = (60, 34, 16)
    rng = np.random.default_rng(7)
    arr = np.clip(arr.astype(np.int16) + rng.integers(-6, 7, arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _negative_scene(height: int = 140, width: int = 150) -> np.ndarray:
    """A masked negative of a scene with hues, as linear light."""
    y, x = np.mgrid[0:height, 0:width] / 40.0
    density = np.stack([0.5 + 0.35 * np.sin(x + c) * np.cos(y * 1.3 + 2 * c) for c in range(3)], axis=-1)
    return np.array([0.75, 0.35, 0.16]) * 10.0 ** (-density)


def _to_preview(linear: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(linear, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8))


def _in_holder(scene: np.ndarray) -> Image.Image:
    """The scene inside its clear film border, in a black film holder."""
    linear = np.zeros((170, 256, 3))
    linear[8:162, 45:211] = np.array([0.75, 0.35, 0.16])
    linear[15 : 15 + scene.shape[0], 53 : 53 + scene.shape[1]] = scene
    return _to_preview(linear)


class TestPictureArea(unittest.TestCase):
    PICTURE = np.s_[20:150, 58:198]

    def test_a_film_holder_does_not_change_the_picture(self):
        """The black holder is the densest thing in the scan. As the white point it left the picture dark and blue."""
        scene = _negative_scene()
        alone = np.asarray(preview_positive(_to_preview(scene), "Color Negative"), dtype=float)
        held = np.asarray(preview_positive(_in_holder(scene), "Color Negative"), dtype=float)

        self.assertLess(np.abs(held[self.PICTURE] - alone[5:135, 5:145]).mean(), 12.0)
        self.assertGreater(held[:5].min(), 250.0)

    def test_a_blank_frame_in_a_holder_stays_dark(self):
        """Stretched to the full range, a frame with no picture shows its noise."""
        noise = np.random.default_rng(5).normal(1.0, 0.01, (140, 150, 3))
        held = np.asarray(preview_positive(_in_holder(np.array([0.7, 0.33, 0.15]) * noise), "Color Negative"), dtype=float)

        self.assertLess(held[self.PICTURE].mean(), 80.0)

    def test_a_flat_negative_gets_no_cast(self):
        """Under the mask red has the least contrast. Held back alone, it left the highlights cyan."""
        density = _negative_scene() / np.array([0.75, 0.35, 0.16])
        flat = np.array([0.75, 0.35, 0.16]) * density ** (0.2 * np.array([0.5, 0.8, 1.0]))
        result = np.asarray(preview_positive(_to_preview(flat), "Color Negative"), dtype=float)

        highlights = np.percentile(result, 98, axis=(0, 1))
        self.assertLess(highlights.max() - highlights.min(), 40.0)

    def test_a_soft_holder_edge_is_left_out(self):
        """The meter box may reach a little into the holder, which would set the white point again."""
        linear = np.zeros((200, 400, 3))
        with patch("negpy.features.geometry.logic.resolve_meter_rect", return_value=(0.1, 0.25, 0.9, 0.75)):
            y1, y2, x1, x2 = _picture_area(linear)

        # 3 % of 100 rows and of 320 columns.
        self.assertEqual((y1, y2, x1, x2), (53, 147, 49, 351))

    def test_a_strong_mask_keeps_its_blue_picture(self):
        """Blue under a daylight balance is a few percent of red, and still a picture of its own."""
        scene = _negative_scene() * np.array([1.0, 0.6, 0.12])
        result = np.asarray(preview_positive(_to_preview(scene), "Color Negative"), dtype=float)

        self.assertGreater(np.abs(result[..., 2] - result[..., 0]).mean(), 20.0)

    def test_a_frame_without_a_holder_is_measured_whole(self):
        preview = _to_preview(_negative_scene())
        linear = srgb_to_linear(uint8_to_float32(np.asarray(preview)))

        self.assertTrue(np.array_equal(np.asarray(preview_positive(preview, "Color Negative")), negpy_core.log_stretch_u8(linear)))


def test_a_picture_turns_like_the_geometry(monkeypatch) -> None:
    pixels = np.random.default_rng(1).integers(0, 256, (3, 5, 3), dtype=np.uint8)
    ways = list(product(range(4), (False, True), (False, True)))
    standing = {way: apply_geometry_orientation(pixels, *way) for way in ways}
    # Its threads develop the photos: a roll turned meanwhile would wait for them at each frame.
    monkeypatch.setattr(negpy_core, "orient", Mock(side_effect=AssertionError("waits for the threads of negpy_core")))
    for stands, wanted in product(ways, ways):
        img = Image.fromarray(standing[stands])
        img.info["comment"] = b"the mark of the old way up"
        turned = turned_image(img, stands, wanted)
        assert np.array_equal(np.asarray(turned), standing[wanted]), (stands, wanted)
        assert not turned.info and img.info


class TestPreviewPositive(unittest.TestCase):
    def test_negative_is_inverted(self):
        """The dense half of the negative is the scene's highlight, so it must come out
        the brighter half of the positive."""
        source = np.asarray(_orange_mask_negative(), dtype=np.float32)
        result = np.asarray(preview_positive(_orange_mask_negative()), dtype=np.float32)

        self.assertGreater(source[:32].mean(), 0.0)
        self.assertLess(source[:32].mean(), source[32:].mean())
        self.assertGreater(result[:32].mean(), result[32:].mean())

    def test_orange_mask_is_neutralized(self):
        """Per-channel bounds pull the base out: the positive must not stay orange."""
        result = np.asarray(preview_positive(_orange_mask_negative()), dtype=np.float32)
        spread = result.reshape(-1, 3).mean(axis=0)
        self.assertLess(float(spread.max() - spread.min()), 40.0)

    def test_narrowband_exposure_stays_neutral(self):
        """One exposure of an RGB-scan triplet holds its picture in a single channel. The
        log stretch turned the other two channels' noise into a solid green cast."""
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        rng = np.random.default_rng(11)
        arr[:, :, 0] = rng.integers(40, 220, (64, 64))
        arr[:, :, 1] = rng.integers(0, 3, (64, 64))
        arr[:, :, 2] = rng.integers(0, 3, (64, 64))

        result = np.asarray(preview_positive(Image.fromarray(arr)), dtype=np.float32)

        channel_means = result.reshape(-1, 3).mean(axis=0)
        self.assertLess(float(channel_means.max() - channel_means.min()), 5.0)

    def test_transparency_is_left_alone(self):
        """A slide is already a positive; inverting it would be the bug this replaces."""
        rng = np.random.default_rng(3)
        arr = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        slide = Image.fromarray(arr)

        result = preview_positive(slide)

        self.assertTrue(np.array_equal(np.asarray(result), arr))

    def test_stored_transparency_beats_the_heuristic(self):
        """The reported bug: a warm slide reads as an orange mask, so detection called it a
        negative and the filmstrip inverted it while the canvas rendered it right."""
        warm = np.zeros((64, 64, 3), dtype=np.uint8)
        warm[:, :] = (200, 120, 50)
        warm[:32, :] = (90, 50, 20)
        slide = Image.fromarray(warm)

        self.assertFalse(np.array_equal(np.asarray(preview_positive(slide)), warm))
        self.assertTrue(np.array_equal(np.asarray(preview_positive(slide, "Transparency")), warm))

    def test_stored_negative_is_inverted_without_detection(self):
        """A stored mode decides outright, so a negative the heuristic would have read as a
        slide is still inverted."""
        rng = np.random.default_rng(3)
        arr = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)

        result = preview_positive(Image.fromarray(arr), "Color Negative")

        self.assertFalse(np.array_equal(np.asarray(result), arr))

    def test_unknown_mode_falls_back_to_detection(self):
        """An empty mode must not resolve to C41 through ProcessMode._missing_ — a frame
        nothing has decided yet still gets the heuristic."""
        self.assertTrue(
            np.array_equal(
                np.asarray(preview_positive(_orange_mask_negative(), "")),
                np.asarray(preview_positive(_orange_mask_negative())),
            )
        )

    def test_cache_key_retires_stored_negatives(self):
        """A library scanned before this change must not keep serving its negatives."""
        self.assertNotEqual(thumbnail_cache_key("abc", False), "abc")
        self.assertNotEqual(thumbnail_cache_key("abc", True), "abc-rgb")
        self.assertNotEqual(thumbnail_cache_key("abc", False), thumbnail_cache_key("abc", True))


class TestThumbnailWorker(unittest.TestCase):
    def test_inversion_runs_on_the_shrunk_image(self):
        """preview_positive is float math over every pixel. Run on a full-size decode its
        temporaries cost about a gigabyte per worker, which OOM-killed the app on a
        400-frame folder with one worker per core."""
        big = Image.fromarray(np.full((2000, 3000, 3), 128, dtype=np.uint8))
        seen = []

        def _spy(img, process_mode=""):
            seen.append(img.size)
            return img

        with patch("negpy.services.assets.thumbnails.decode_bounded_source_preview", return_value=big):
            with patch("negpy.services.assets.thumbnails.preview_positive", side_effect=_spy):
                thumb = get_thumbnail_worker("frame.dng", "hash")

        ts = APP_CONFIG.thumbnail_size
        self.assertEqual(len(seen), 1)
        self.assertLessEqual(max(seen[0]), ts)
        self.assertEqual(max(thumb.size), ts)


if __name__ == "__main__":
    unittest.main()
