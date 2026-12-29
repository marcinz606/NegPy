"""Prints converted for the screen on the GPU: the CPU's colors, and safe from the renders after them."""

import numpy as np
import pytest

from negpy.desktop.converters import ImageConverter
from negpy.infrastructure.display.color_mgmt import get_display_lut
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture
from negpy.services.rendering.display_reader import DisplayReader
from negpy.services.rendering.gpu_engine import GPUEngine

pytestmark = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")


@pytest.fixture(scope="module")
def engine():
    engine = GPUEngine()
    engine._init_resources()
    yield engine
    engine.destroy_all()


@pytest.fixture
def reader(engine):
    reader = DisplayReader(engine, get_display_lut("Adobe RGB"))
    yield reader
    reader.close()


def _print(seed: int, h: int = 61, w: int = 83) -> np.ndarray:
    # Past 0..1 as well: a border or a highlight can leave it.
    return np.random.default_rng(seed).uniform(-0.1, 1.1, (h, w, 3)).astype(np.float32)


def _texture(pixels: np.ndarray) -> GPUTexture:
    tex = GPUTexture(pixels.shape[1], pixels.shape[0])
    tex.upload(pixels)
    return tex


def _take(reader) -> list:
    with reader.take() as levels:
        return [ImageConverter.from_rgb32(level) for level in levels]


def _rgb(image) -> np.ndarray:
    image = image.convertToFormat(image.Format.Format_RGB888)
    rows = np.frombuffer(image.constBits().asstring(image.sizeInBytes()), np.uint8).reshape(image.height(), -1)
    return rows[:, : 3 * image.width()].reshape(image.height(), image.width(), 3).astype(float)


def _averaged(pixels: np.ndarray, h: int, w: int) -> np.ndarray:
    """`pixels` averaged down over their whole area: enlarged until both sizes divide, then in blocks."""
    big = pixels.repeat(h, 0).repeat(w, 1)
    return big.reshape(h, pixels.shape[0], w, pixels.shape[1], 3).mean((1, 3))


@pytest.mark.parametrize("lut", ["display", "none"])
def test_a_print_and_its_half_have_the_colors_of_the_cpu_path(engine, lut):
    space = "Adobe RGB" if lut == "display" else "sRGB"  # sRGB on an sRGB screen needs no LUT
    assert (get_display_lut(space) is None) == (lut == "none")
    reader = DisplayReader(engine, get_display_lut(space))
    pixels = _print(1)
    tex = _texture(pixels)
    x, y, w, h = 5, 2, 71, 47  # the picture on its paper, with odd sides
    reader.start(tex, (x, y, w, h))
    whole, half = map(_rgb, _take(reader))
    expected = _rgb(ImageConverter.to_qimage(np.ascontiguousarray(pixels[y : y + h, x : x + w]), space))
    assert whole.shape == (h, w, 3) and np.abs(whole - expected).max() <= 1
    assert half.shape == (h // 2, w // 2, 3) and np.abs(half - _averaged(expected, h // 2, w // 2)).max() <= 1.5
    reader.close()
    tex.destroy()


def test_a_later_render_leaves_a_started_print_alone(reader):
    first, second = _print(2), _print(3)
    tex = _texture(first)
    size = (0, 0, tex.width, tex.height)
    reader.start(tex, size)
    tex.upload(second)  # the next render, into the same pooled texture
    reader.start(tex, size)
    for pixels in (first, second):
        assert np.abs(_rgb(_take(reader)[0]) - _rgb(ImageConverter.to_qimage(pixels))).max() <= 1
    tex.destroy()


def test_prints_of_any_size_follow_each_other(reader):
    for h, w in ((40, 60), (1, 1), (90, 30), (1, 7), (3, 5)):
        pixels = _print(h, h, w)
        tex = _texture(pixels)
        reader.start(tex, (0, 0, w, h))
        whole, half = _take(reader)
        expected, small = _rgb(ImageConverter.to_qimage(pixels)), (max(1, h // 2), max(1, w // 2))
        assert np.abs(_rgb(whole) - expected).max() <= 1
        assert (half.height(), half.width()) == small and np.abs(_rgb(half) - _averaged(expected, *small)).max() <= 1.5
        tex.destroy()


def test_closing_drops_the_prints_on_their_way(engine, monkeypatch):
    reader = DisplayReader(engine, None)
    tex = _texture(_print(4))
    for _ in range(3):
        reader.start(tex, (0, 0, tex.width, tex.height))
    _take(reader)
    held = [*reader._spare[0], *(buffer for entry in reader._started for buffer in entry[1:]), reader._lut]
    freed = []
    for kind in {type(resource) for resource in held}:
        monkeypatch.setattr(kind, "destroy", lambda self, free=kind.destroy: (freed.append(id(self)), free(self)))
    reader.close()
    assert not reader._started and not reader._spare
    assert len(held) == 7 and sorted(freed) == sorted(map(id, held))
    tex.destroy()
