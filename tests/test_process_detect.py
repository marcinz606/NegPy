import numpy as np
import pytest

from negpy.features.process.logic import (
    _picture_range,
    FilmReading,
    detect_process_and_source,
    detect_process_mode,
    detect_source_color,
    detection_window,
)
from negpy.features.process.models import ProcessMode


def _bw_scan() -> np.ndarray:
    """Monochrome: all channels equal."""
    gray = np.linspace(0.1, 0.9, 128 * 128, dtype=np.float32).reshape(128, 128)
    return np.stack([gray, gray, gray], axis=-1)


def _tinted_bw_scan() -> np.ndarray:
    """Monochrome with a color tint: a single grey scaled per channel."""
    gray = np.linspace(0.1, 0.9, 128 * 128, dtype=np.float32).reshape(128, 128)
    return np.stack([gray * 0.8, gray * 0.95, gray * 1.0], axis=-1)


def _patches(rng, low: float, high: float) -> np.ndarray:
    """128x128 of 8x8 patches, each its own value: a scene's hues cover areas, unlike noise."""
    return np.kron(rng.uniform(low, high, (16, 16)), np.ones((8, 8)))


def _c41_scan() -> np.ndarray:
    """Strong orange mask (red >> blue) over a color scene (decorrelated channels)."""
    rng = np.random.default_rng(0)
    r = np.clip(0.6 + _patches(rng, -0.15, 0.15), 0, 1).astype(np.float32)
    g = np.clip(0.4 + _patches(rng, -0.15, 0.15), 0, 1).astype(np.float32)
    b = np.clip(0.2 + _patches(rng, -0.15, 0.15), 0, 1).astype(np.float32)
    return np.stack([r, g, b], axis=-1)


def _phoenix_scan() -> np.ndarray:
    """Harman Phoenix C41: purple base (R≈B>>G), decorrelated channels."""
    rng = np.random.default_rng(2)
    r = np.clip(0.50 + _patches(rng, -0.10, 0.10), 0, 1).astype(np.float32)
    g = np.clip(0.30 + _patches(rng, -0.10, 0.10), 0, 1).astype(np.float32)
    b = np.clip(0.48 + _patches(rng, -0.10, 0.10), 0, 1).astype(np.float32)
    return np.stack([r, g, b], axis=-1)


def _e6_scan() -> np.ndarray:
    """Saturated positive with balanced channel means (no orange cast)."""
    rng = np.random.default_rng(1)
    return np.stack([_patches(rng, 0.0, 1.0) for _ in range(3)], axis=-1).astype(np.float32)


def test_detects_bw():
    assert detect_process_mode(_bw_scan()) == ProcessMode.BW


def test_detects_tinted_bw():
    assert detect_process_mode(_tinted_bw_scan()) == ProcessMode.BW


def test_detects_c41():
    assert detect_process_mode(_c41_scan()) == ProcessMode.C41


def test_detects_phoenix_c41():
    assert detect_process_mode(_phoenix_scan()) == ProcessMode.C41


def test_detects_e6():
    assert detect_process_mode(_e6_scan()) == ProcessMode.E6


def test_only_a_wide_range_makes_a_slide_sure():
    """A scanner that removes the orange mask leaves a negative with a slide's color balance, but not its range."""
    for darkest, sure in ((0.01, True), (0.02, False), (0.035, False), (0.1, False)):
        light = np.geomspace(darkest, 0.9, 128, dtype=np.float32)[:, None, None]
        scan = (0.5 + 0.5 * _e6_scan()) * light
        assert detect_process_and_source(scan) == FilmReading(ProcessMode.E6, True, sure)
        scan[60:72, 60:72] = 0.0  # dust, 1.5 % of the window
        assert detect_process_and_source(scan) == FilmReading(ProcessMode.E6, True, sure)
    for scan in (_bw_scan(), _phoenix_scan(), None):  # Phoenix: a reddened print has the same colors as its purple mask
        assert detect_process_and_source(scan).sure is False


def test_only_a_narrow_range_makes_a_negative_sure():
    """A slide of a warm scene has the color balance of an orange mask, but not a negative's range."""
    for darkest, sure in ((0.3, True), (0.03, True), (0.02, False), (0.01, False)):
        film = _c41_scan() * np.array([1, 1, 0.85], np.float32) * np.geomspace(darkest, 1.0, 128, dtype=np.float32)[:, None, None]
        assert detect_process_and_source(film) == FilmReading(ProcessMode.C41, True, sure), darkest
        for holder in (0.0001, 0.008):  # a film holder is no part of the range; the light around it brightens some
            film[:, :24] = film[:, -24:] = holder
            assert detect_process_and_source(film) == FilmReading(ProcessMode.C41, True, sure), (darkest, holder)


@pytest.mark.parametrize("paper", [(0.85, 0.80, 0.68), (0.85, 0.75, 0.44), (0.85, 0.50, 0.50), (0.48, 0.80, 0.45)])
def test_a_faded_positive_is_no_sure_negative(paper):
    """It lost its cyan dye, so it is as red as a mask and as flat as a negative, but not orange in its lightest parts."""
    darkness = np.linspace(1.6, 0.0, 128, dtype=np.float32)[:, None, None] * np.array([0.25, 0.9, 0.85], dtype=np.float32)
    faded = _e6_scan() * 0.1 + 0.9 * np.array(paper, dtype=np.float32) * 10**-darkness
    assert detect_process_and_source(faded) == FilmReading(ProcessMode.C41, True, False)


@pytest.mark.parametrize("top_and_bottom", [False, True])
def test_a_film_holder_in_the_picture_does_not_make_a_negative_a_slide(top_and_bottom):
    """An opaque holder is as dark as a slide's black. A slide keeps its range next to one."""
    for darkest, sure in ((0.01, True), (0.1, False)):
        light = np.geomspace(darkest, 0.9, 128, dtype=np.float32)[:, None, None]
        scan = (0.5 + 0.5 * _e6_scan()) * light
        scan[:, :24] = scan[:, -24:] = 0.0005
        if top_and_bottom:
            scan = scan.transpose(1, 0, 2)
        assert detect_process_and_source(scan) == FilmReading(ProcessMode.E6, True, sure)


def test_only_dark_edges_are_left_out_of_the_range():
    picture = np.geomspace(0.1, 0.9, 100, dtype=np.float32)[:, None].repeat(100, axis=1)
    picture[40:80] = 0.0005  # a dark band inside the picture is part of it
    dark, light = np.percentile(picture, (2, 98))
    assert _picture_range(picture) == pytest.approx(np.log10(light / dark), abs=0.01)
    assert _picture_range(np.pad(picture, 20, constant_values=0.0001)) == pytest.approx(_picture_range(picture), abs=0.01)
    assert _picture_range(np.zeros((8, 8), np.float32)) == 0.0


def test_invalid_input_falls_back_to_c41():
    assert detect_process_mode(None) == ProcessMode.C41
    assert detect_process_mode(np.zeros((4, 4), dtype=np.float32)) == ProcessMode.C41


def test_color_film_is_a_color_source():
    for scan in (_c41_scan(), _phoenix_scan(), _e6_scan()):
        assert detect_source_color(scan) is True


def test_bw_film_is_not_a_color_source():
    assert detect_source_color(_bw_scan()) is False
    assert detect_source_color(_tinted_bw_scan()) is False


def test_a_gray_scene_on_masked_film_reads_bw_but_stays_a_color_source():
    gray = np.linspace(0.1, 0.5, 128 * 128, dtype=np.float32).reshape(128, 128)
    scan = np.stack([gray * 1.0, gray * 0.6, gray * 0.4], axis=-1)
    assert detect_process_mode(scan) == ProcessMode.BW
    assert detect_source_color(scan) is True


def _camera_bw_scan(clip: bool) -> np.ndarray:
    """A B&W negative as a camera sees it without white balance: silver a little denser in blue,
    a weak red channel, sensor noise and, with `clip`, the thin end past sensor white."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:192, 0:256]
    density = 0.1 + 1.9 * (0.5 + 0.5 * np.sin(xx / 23.0) * np.cos(yy / 31.0))
    gain = np.array([0.45, 0.9, 0.68]) * (2.5 if clip else 1.0)
    k = np.array([0.95, 1.0, 1.1])
    scan = gain * 10.0 ** (-density[..., None] * k) + rng.normal(0.0, 0.002, (192, 256, 3))
    return np.clip(scan, 0.0, 1.0).astype(np.float32)


def test_a_camera_capture_of_bw_film_is_not_a_color_source():
    for clip in (False, True):
        mode, color, _ = detect_process_and_source(_camera_bw_scan(clip))
        assert (mode, color) == (ProcessMode.BW, False)


def test_a_frame_too_dark_for_a_chroma_spread_falls_back_to_correlation():
    gray = np.linspace(0.0, 0.002, 128 * 128, dtype=np.float32).reshape(128, 128)
    assert detect_process_mode(np.stack([gray, gray, gray], axis=-1)) == ProcessMode.BW


def test_the_window_is_the_strided_centre_crop():
    for h, w in [(0, 0), (0, 5), (1, 1), (7, 5), (290, 336), (337, 338), (1067, 1600), (3168, 4752)]:
        rows, cols = detection_window(h, w)
        cut_h, cut_w = int(h * 0.12), int(w * 0.12)
        crop = np.arange(h * w).reshape(h, w)[cut_h : h - cut_h, cut_w : w - cut_w]
        step = max(1, -(-max(crop.shape) // 256))
        np.testing.assert_array_equal(np.arange(h * w).reshape(h, w)[rows, cols], crop[::step, ::step])


def test_the_border_is_not_read():
    scan = np.zeros((600, 900, 3), dtype=np.float32) + (0.9, 0.4, 0.2)
    scan[60:-60, 90:-90] = np.linspace(0.1, 0.9, 480 * 720).reshape(480, 720, 1)
    assert detect_process_and_source(scan) == FilmReading(ProcessMode.BW, False)
