import numpy as np
import pytest

from negpy.features.geometry.logic import flip_pixel_rect, turn_pixel_rect

W, H = 7, 5
RECT = (1, 2, 3, 2)


def _marked() -> np.ndarray:
    img = np.zeros((H, W), np.uint8)
    x, y, w, h = RECT
    img[y : y + h, x : x + w] = 1
    return img


def _assert_marks(img: np.ndarray, rect: tuple[int, int, int, int]) -> None:
    x, y, w, h = rect
    assert img[y : y + h, x : x + w].all()
    assert img.sum() == w * h


@pytest.mark.parametrize("turns", [0, 1, 2, 3, 5, -1])
def test_a_turned_rect_marks_the_same_pixels(turns):
    _assert_marks(np.rot90(_marked(), k=turns), turn_pixel_rect(RECT, W, H, turns))


@pytest.mark.parametrize("horizontal", [True, False])
def test_a_flipped_rect_marks_the_same_pixels(horizontal):
    _assert_marks(np.fliplr(_marked()) if horizontal else np.flipud(_marked()), flip_pixel_rect(RECT, W, H, horizontal))
