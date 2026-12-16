"""The recognized regions of a negative: the picture box, the film base and the two
metering windows derived from them."""

import numpy as np

import negpy_core
from negpy.features.exposure.recognize import (
    _inset_diagonal,
    _inset_pixels,
    measure_base_log_in,
    recognize_regions,
)


def _negative() -> np.ndarray:
    """A negative in a holder: an orange film base border around a darker picture."""
    h, w = 400, 600
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :] = (0.75, 0.45, 0.22)
    img[60:340, 120:480] = (0.10, 0.09, 0.08)
    # A gradient inside the picture, so the picture is not one flat value.
    yy, xx = np.mgrid[60:340, 120:480]
    img[60:340, 120:480, 0] += (xx - 120) / 360.0 * 0.15
    return img


def test_the_picture_box_holds_the_exposed_area():
    regions = recognize_regions(_negative())
    assert regions.picture is not None
    x0, y0, x1, y1 = regions.picture
    # The picture occupies the middle of the frame, not the whole frame.
    assert 0.15 < x0 < 0.3 and 0.7 < x1 < 0.9
    assert 0.1 < y0 < 0.3 and 0.7 < y1 < 0.9


def test_the_film_base_sits_beside_the_picture():
    regions = recognize_regions(_negative())
    assert regions.film_base is not None
    bx0, by0, bx1, by1 = regions.film_base
    # The base block lies outside the picture box on one side.
    outside = bx1 <= regions.picture[0] + 1e-6 or bx0 >= regions.picture[2] - 1e-6
    above = by1 <= regions.picture[1] + 1e-6 or by0 >= regions.picture[3] - 1e-6
    assert outside or above


def test_the_mask_covers_a_plausible_share_of_the_frame():
    regions = recognize_regions(_negative())
    # The base is a border around the picture: a third of the frame at most.
    assert 0.05 < regions.coverage < 0.9


def test_the_picture_metering_window_sits_inside_the_picture():
    regions = recognize_regions(_negative())
    assert regions.metering is not None
    mx0, my0, mx1, my1 = regions.metering
    px0, py0, px1, py1 = regions.picture
    assert px0 < mx0 and mx1 < px1
    assert py0 < my0 and my1 < py1


def test_the_film_base_window_is_smaller_than_the_film_base():
    regions = recognize_regions(_negative())
    assert regions.film_base is not None
    assert regions.base_metering is not None
    bx0, by0, bx1, by1 = regions.film_base
    mx0, my0, mx1, my1 = regions.base_metering
    assert mx0 > bx0 and mx1 < bx1
    assert my0 > by0 and my1 < by1


def test_the_measured_base_is_the_film_base_transmittance():
    regions = recognize_regions(_negative())
    assert regions.base_log is not None
    expected = np.log10((0.75, 0.45, 0.22))
    np.testing.assert_allclose(regions.base_log, expected, atol=1e-4)


def test_a_frame_without_a_film_edge_says_so():
    # A flat frame: no film edge to find, so nothing is recognized.
    flat = np.full((200, 200, 3), 0.3, dtype=np.float32)
    regions = recognize_regions(flat)
    assert regions.metering is None
    assert regions.reason


def test_the_diagonal_inset_scales_both_sides_by_the_same_factor():
    # A long strip: the inset must not eat a slice of its length.
    inset = _inset_diagonal((0.0, 0.0, 1.0, 0.04), 5.0)
    assert inset is not None
    x0, y0, x1, y1 = inset
    assert abs((x1 - x0) - 0.95) < 1e-9
    assert abs((y1 - y0) - 0.04 * 0.95) < 1e-9


def test_the_pixel_inset_takes_the_same_margin_on_every_side():
    # A thin band: the margin is a width in pixels, so the band loses as much as the rest.
    inset = _inset_pixels((0.0, 0.0, 1.0, 0.04), 6.0, 1000, 1000)
    assert inset is not None
    x0, y0, x1, y1 = inset
    assert abs(x0 * 1000 - 6.0) < 1e-6
    assert abs((1.0 - x1) * 1000 - 6.0) < 1e-6
    assert abs(y0 * 1000 - 6.0) < 1e-6
    assert abs((0.04 - y1) * 1000 - 6.0) < 1e-6


def test_a_band_too_thin_to_inset_has_no_window():
    # A 10 px band with a 6 px margin on each side: nothing is left.
    assert _inset_pixels((0.0, 0.0, 1.0, 0.01), 6.0, 1000, 1000) is None


def test_a_recognized_band_too_thin_to_inset_has_no_base_reading():
    regions = recognize_regions(_negative(), base_inset_px=1000.0)
    assert regions.metering is not None
    assert regions.film_base is not None
    assert regions.base_metering is None
    assert regions.base_log is None
    assert regions.reason == "base_metering_too_small"


def test_the_base_of_an_empty_rect_is_none():
    assert measure_base_log_in((0.5, 0.5, 0.5, 0.5), _negative()) is None
    assert measure_base_log_in(None, _negative()) is None


def test_a_picture_without_an_outer_film_box_does_not_crash(monkeypatch):
    monkeypatch.setattr(negpy_core, "film_and_picture", lambda _img: (None, (60, 340, 120, 480)))
    monkeypatch.setattr(
        negpy_core,
        "recognize_regions",
        lambda _img, _picture: (None, (0.0, 0.0, 0.2, 1.0), (0.75, 0.45, 0.22), 0.4, None, None),
    )
    regions = recognize_regions(_negative())
    assert regions.film_strip is None
    assert regions.picture is not None
    assert regions.base_log is not None
