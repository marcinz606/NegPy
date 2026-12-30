from types import SimpleNamespace

import numpy as np
import pytest

from negpy.desktop.workers import flatfield_roll
from negpy.desktop.workers.flatfield_roll import FlatFieldRollTask, FlatFieldRollWorker
from negpy.features.flatfield.from_roll import (
    ROLL_MAX_FRAMES,
    ROLL_MIN_FRAMES,
    RollFlatReason,
    estimate_roll_flat,
    read_levels,
    sample_frames,
)

SHAPE = (240, 360)
CLEAR = np.array([0.55, 0.30, 0.18])  # the orange mask


def _light(tilt=0.0, falloff=0.06) -> np.ndarray:
    """Relative light in density: darker toward the short ends, more so in blue."""
    y, x = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]].astype(np.float64)
    x, y = x / (SHAPE[1] - 1) * 2 - 1, y / (SHAPE[0] - 1) * 2 - 1
    shape = -falloff * x**2 - 0.4 * falloff * y**2 + tilt * x
    return shape[..., None] * np.array([0.9, 1.0, 1.15])


def _frame(seed: int, light: np.ndarray, border=22, drift=0) -> np.ndarray:
    """A negative in a black holder: clear film around a picture whose tones change from frame to frame."""
    rng = np.random.default_rng(seed)
    h, w = SHAPE
    density = np.full(SHAPE, 3.0)
    top, left = 10 + drift, 12 - drift
    density[top : h - 12 + drift, left : w - 12 - drift] = 0.0
    density = np.repeat(density[..., None], 3, axis=2)
    y, x = np.mgrid[0:h, 0:w]
    waves = [np.sin(x / rng.uniform(4, 25) + rng.uniform(0, 6)) * np.cos(y / rng.uniform(4, 25) + rng.uniform(0, 6)) for _ in range(3)]
    picture = 0.9 + 0.35 * np.stack(waves, axis=-1)  # each dye varies on its own, so the picture has color
    inner = (slice(top + border, h - 12 - border + drift), slice(left + border, w - 12 - border - drift))
    density[inner] = picture[inner]
    tint = np.where(density == 3.0, 0.0, np.log10(CLEAR))
    level = rng.uniform(-0.08, 0.08)  # scattered light moves the whole border up and down
    log = tint + light + level - density + rng.normal(0, 0.002, (h, w, 3))
    return (10.0**log).astype(np.float32)


def _uneven(gain: np.ndarray, light: np.ndarray) -> float:
    rows = np.linspace(0, light.shape[0] - 1, gain.shape[0]).round().astype(int)
    cols = np.linspace(0, light.shape[1] - 1, gain.shape[1]).round().astype(int)
    left = (light[np.ix_(rows, cols)] + np.log10(gain))[14:-14, 16:-16]
    return float(np.sqrt(np.mean((left - left.mean(axis=(0, 1))) ** 2)))


def test_the_estimate_evens_out_the_light_the_frames_share():
    light = _light()
    frames = [read_levels(_frame(i, light, drift=i % 5 - 2)) for i in range(10)]

    result = estimate_roll_flat(frames)

    assert result.reason is None and result.used == 10
    assert _uneven(result.gain, light) < 0.15 * _uneven(np.ones_like(result.gain), light)
    assert 0.10 < result.falloff < 0.22
    assert result.gain.dtype == np.float32 and max(result.gain.shape) == 256


def test_even_light_gives_a_flat_gain():
    result = estimate_roll_flat([read_levels(_frame(i, _light(falloff=0.0))) for i in range(8)])
    assert np.abs(np.log10(result.gain)).max() < 0.004


def test_light_that_moves_halfway_gives_no_gain():
    frames = [read_levels(_frame(i, _light(tilt=0.0 if i < 5 else 0.06))) for i in range(10)]
    result = estimate_roll_flat(frames)
    assert result.gain is None and result.reason is RollFlatReason.MOVED


@pytest.mark.parametrize("count, border", [(ROLL_MIN_FRAMES - 1, 22), (10, 0)])
def test_too_few_frames_with_a_clear_border_give_no_gain(count, border):
    result = estimate_roll_flat([read_levels(_frame(i, _light(), border=border)) for i in range(count)])
    assert result.gain is None and result.reason is RollFlatReason.TOO_FEW


def test_a_long_roll_is_sampled_from_its_first_to_its_last_frame():
    assert sample_frames(0) == [] and sample_frames(7) == list(range(7))
    picked = sample_frames(37)
    assert len(picked) == ROLL_MAX_FRAMES and picked[0] == 0 and picked[-1] == 36
    assert max(np.diff(picked)) - min(np.diff(picked)) <= 1


def test_the_estimate_reads_light_that_falls_off_along_a_diagonal():
    y, x = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]].astype(np.float64)
    x, y = x / (SHAPE[1] - 1) * 2 - 1, y / (SHAPE[0] - 1) * 2 - 1
    light = np.repeat((-0.05 * (x + y) ** 2)[..., None], 3, axis=2)
    result = estimate_roll_flat([read_levels(_frame(i, light)) for i in range(8)])
    assert _uneven(result.gain, light) < 0.25 * _uneven(np.ones_like(result.gain), light)


def _scene(kind: str, i: int, light: np.ndarray) -> np.ndarray:
    image = _frame(i, light, border=0 if kind == "piece" else 22)
    if kind == "gap":  # bare light between the film and the holder, and its flare on the film
        image[:, 348:353] = 10.0 ** light[:, 348:353]
        image[:, 342:348] *= 1.1
    elif kind == "shadow":  # thin film in the color of clear film, in the middle of each picture
        image[90:150, 120:240] = 10.0 ** (np.log10(CLEAR) + light[90:150, 120:240] - 0.1)
    elif kind == "exposures":  # each frame has its own exposure, and printing makes part of the border denser
        image *= 0.35 + 0.13 * (i % 6)
        image[10:32, 40:200] *= 10**-0.05
        image[40:200, 326:348] *= 10**-0.05
    elif kind == "piece":  # clear film along a part of one side only
        image[10:32, 110:250] = _frame(i, light)[10:32, 110:250]
    return image.astype(np.float32)


@pytest.mark.parametrize("kind", ["gap", "shadow", "exposures"])
def test_the_estimate_reads_clear_film_only(kind):
    light = _light()
    result = estimate_roll_flat([read_levels(_scene(kind, i, light)) for i in range(8)])
    assert _uneven(result.gain, light) < 0.15 * _uneven(np.ones_like(result.gain), light)


def test_clear_film_on_a_part_of_one_side_gives_no_gain():
    result = estimate_roll_flat([read_levels(_scene("piece", i, _light())) for i in range(10)])
    assert result.gain is None and result.reason is RollFlatReason.TOO_FEW


@pytest.mark.parametrize("cut", [np.s_[30:-30, 34:], np.s_[34:-34, :-34], np.s_[34:, 34:], np.s_[:-34, 34:]])
def test_clear_film_on_one_side_or_a_corner_gives_no_gain(cut):
    frames = [read_levels(np.ascontiguousarray(_frame(i, _light(), drift=i % 3 - 1)[cut])) for i in range(10)]
    result = estimate_roll_flat(frames)
    assert result.gain is None and result.reason is RollFlatReason.TOO_FEW


@pytest.mark.parametrize("tilt", [0.07, 0.12])  # half a stop and four fifths of a stop from side to side
def test_a_light_that_leans_to_one_side_still_gives_a_gain_from_two_sides(tilt):
    light = _light(tilt=tilt)
    frames = [read_levels(np.ascontiguousarray(_frame(i, light, drift=i % 3 - 1)[34:-34])) for i in range(10)]
    result = estimate_roll_flat(frames)
    assert result.gain is not None
    cut = light[34:-34]
    assert _uneven(result.gain, cut) < 0.2 * _uneven(np.ones_like(result.gain), cut)


def test_a_gray_picture_edge_where_the_border_is_cropped_away_does_not_bend_the_estimate():
    light = _light()
    frames = []
    for i in range(10):
        frame = _frame(i, light)
        frame[24:-24, -52:-34] = CLEAR * 10 ** (light[24:-24, -52:-34] - 0.3)
        frames.append(read_levels(np.ascontiguousarray(frame[:, :-34])))
    result = estimate_roll_flat(frames)
    cut = light[:, :-34]
    assert _uneven(result.gain, cut) < 0.05 * _uneven(np.ones_like(result.gain), cut)


@pytest.mark.parametrize("strip", [np.s_[10:18, 12:-12], np.s_[10:30, 12:-12], np.s_[10:-10, -32:-12]])
def test_bare_light_beside_black_and_white_film_is_not_taken_for_clear_film(strip):
    light = np.repeat(_light()[..., 1:2], 3, axis=2)
    frames = []
    for i in range(8):
        frame = np.repeat(_frame(i, light, border=26)[..., 1:2], 3, axis=2)
        frame[strip] *= 10**0.28  # the film's base takes away this much
        frames.append(read_levels(frame))
    result = estimate_roll_flat(frames)
    assert result.gain is None or _uneven(result.gain, light) < 0.3 * _uneven(np.ones_like(result.gain), light)


def test_film_that_never_lies_in_the_same_place_gives_no_gain():
    clear = np.full((*SHAPE, 3), 1e-3, np.float32)
    frames = []
    for i in range(6):
        frame = clear.copy()
        frame[(slice(8, 110), slice(10, 160)) if i < 3 else (slice(130, 232), slice(200, 350))] = [0.55, 0.30, 0.18]
        frames.append(read_levels(frame))
    assert estimate_roll_flat(frames).gain is None


def _worker(decode, monkeypatch):
    seen = SimpleNamespace(finished=[], cancelled=0, errors=[], progress=[])
    worker = FlatFieldRollWorker(SimpleNamespace(load_linear_preview=decode))
    worker.finished.connect(lambda *args: seen.finished.append(args))
    worker.cancelled.connect(lambda: setattr(seen, "cancelled", seen.cancelled + 1))
    worker.error.connect(seen.errors.append)
    worker.progress.connect(lambda *args: seen.progress.append(args[:2]))
    monkeypatch.setattr(
        flatfield_roll, "estimate_roll_flat", lambda frames: SimpleNamespace(frames=frames, reason=None, used=0, halves=0, falloff=0)
    )
    return worker, seen


def _files(count):
    return FlatFieldRollTask(tuple(f"/r/{i}.arw" for i in range(count)))


def test_the_worker_reads_frames_plainly_in_sensor_layout_and_in_roll_order(qapp, monkeypatch):
    calls = []

    def decode(path, **kwargs):
        calls.append(kwargs)
        i = int(path[3:-4])
        image = np.full((60, 90, 3), 0.1 + 0.1 * i, np.float32)
        # A camera held upright: the decode is turned, the sensor is not.
        return (np.rot90(image).copy(), None, {"orientation": 6}) if i == 2 else (image, None, {"orientation": 1})

    worker, seen = _worker(decode, monkeypatch)
    worker.process(_files(4))

    ((result, read, unread),) = seen.finished
    assert read == 4 and seen.progress[-1] == (4, 4)
    assert all(c == {"use_camera_wb": False, "full_resolution": False} for c in calls)
    assert {f.spread.shape for f in result.frames} == {(60, 90)}
    assert [round(float(10 ** f.levels[30, 45, 1]), 2) for f in result.frames] == [0.1, 0.2, 0.3, 0.4]


def test_the_worker_leaves_out_unreadable_files_and_other_sizes(qapp, monkeypatch):
    def decode(path, **_kwargs):
        if path == "/r/1.arw":
            raise OSError("gone")
        return np.full((60, 80 if path == "/r/3.arw" else 90, 3), 0.2, np.float32), None, {}

    worker, seen = _worker(decode, monkeypatch)
    worker.process(_files(5))
    ((result, read, unread),) = seen.finished
    assert (len(result.frames), read, unread) == (3, 4, 1) and not seen.errors


def test_a_cancelled_worker_reports_it_and_no_result(qapp, monkeypatch):
    worker, seen = _worker(lambda path, **_: (np.full((60, 90, 3), 0.2, np.float32), None, {}), monkeypatch)
    worker.cancel()
    worker.process(_files(3))
    assert seen.cancelled == 1 and not seen.finished
    worker.arm()
    worker.process(_files(3))
    assert len(seen.finished) == 1


@pytest.mark.parametrize("strip", [np.s_[10:24, 12:-12], np.s_[10:-10, -26:-12]])
@pytest.mark.parametrize("stain", [0.05, 0.25])  # silver takes a little more blue than red, a staining developer far more
def test_bare_light_beside_black_and_white_film_that_is_not_quite_neutral_is_no_tilt(strip, stain):
    light = np.repeat(_light()[..., 1:2], 3, axis=2)
    frames = []
    for i in range(8):
        gray = np.log10(np.repeat(_frame(i, light, border=26)[..., 1:2], 3, axis=2))
        clear = np.percentile(gray, 85)
        frame = 10.0 ** (gray + (gray - clear) * np.array([-stain / 2, 0.0, stain]))
        frame[strip] *= 10**0.28
        frames.append(read_levels(frame.astype(np.float32)))
    result = estimate_roll_flat(frames)
    assert result.gain is None or _uneven(result.gain, light) < 0.3 * _uneven(np.ones_like(result.gain), light)


@pytest.mark.parametrize("moved_at", [4, 6])
def test_light_that_moves_far_gives_no_gain(moved_at):
    # Two sides in view. A lean of a whole roll must not hide the frames that were lit another way.
    lights = [_light(tilt=0.0 if i < moved_at else 0.12) for i in range(10)]
    result = estimate_roll_flat([read_levels(np.ascontiguousarray(_frame(i, light)[34:-34])) for i, light in enumerate(lights)])
    assert result.gain is None and result.reason is RollFlatReason.MOVED
