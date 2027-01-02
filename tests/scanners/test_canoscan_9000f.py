"""CanoScan 9000F: the frames of a film holder, and the SANE passes that scan them."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from negpy.infrastructure.loaders.coolscan import canoscan_info
from negpy.infrastructure.scanners.base import ScannerDevice
from negpy.infrastructure.scanners.canoscan_9000f import (
    BED_HEIGHT_MM,
    BED_WIDTH_MM,
    PREVIEW_DPI,
    FrameRect,
    infrared_dpi,
    carriage_slip,
    infrared_on_color,
    without_holder,
    without_slip,
    is_canoscan_9000f,
    nudged,
)
from negpy.infrastructure.scanners.holder_frames import find_frames
from negpy.infrastructure.scanners.params import ScanParams
from negpy.infrastructure.scanners.sane_backend import SaneBackend

_ID = "pixma:04A91908"
_MM = PREVIEW_DPI / 25.4
_LIGHT = np.array([57000, 57500, 47000], dtype=np.float32)
_BASE = np.array([0.40, 0.20, 0.10], dtype=np.float32)  # of the light, a color negative
_STRIPS = ((76.5, 100.7), (115.7, 139.7))
_STRIP_TOP, _STRIP_BOTTOM = 21.5, 247.0


def _bed() -> np.ndarray:
    rng = np.random.default_rng(1)
    bed = rng.normal(250, 200, (round(BED_HEIGHT_MM * _MM), round(BED_WIDTH_MM * _MM), 3)).astype(np.float32)
    _fill(bed, 70, 0, 145, 6.5, 1.0)  # the calibration slot
    return bed


def _fill(bed: np.ndarray, x0: float, y0: float, x1: float, y1: float, level: Any) -> None:
    area = bed[round(y0 * _MM) : round(y1 * _MM), round(x0 * _MM) : round(x1 * _MM)]
    area[:] = _LIGHT * np.asarray(level, dtype=np.float32)


def _picture(bed: np.ndarray, x0: float, y0: float, x1: float, y1: float, base: Any, seed: int) -> None:
    area = bed[round(y0 * _MM) : round(y1 * _MM), round(x0 * _MM) : round(x1 * _MM)]
    area[:] = _LIGHT * np.asarray(base) * np.random.default_rng(seed).uniform(0.15, 0.9, (*area.shape[:2], 1))


def _strip(bed: np.ndarray, window: tuple[float, float], starts: list[float], end: float, *, base: Any = _BASE) -> None:
    """An empty window, film from its top to `end`, and a 36 mm picture at each start."""
    x0, x1 = window
    _fill(bed, x0, _STRIP_TOP, x1, _STRIP_BOTTOM, 1.0)
    _fill(bed, x0, _STRIP_TOP, x1, end, base)
    for seed, y in enumerate(starts):
        _picture(bed, x0, max(y, _STRIP_TOP), x1, y + 36.0, base, seed)


def _uint16(bed: np.ndarray) -> np.ndarray:
    return np.clip(bed, 0, 65535).astype(np.uint16)


def _assert_covers(frames: list[FrameRect], starts: list[float]) -> None:
    assert len(frames) == len(starts)
    for frame, start in zip(frames, starts):
        assert frame.top == pytest.approx(max(start, _STRIP_TOP), abs=0.9)
        assert frame.bottom == pytest.approx(start + 36.0, abs=0.9)


# ── frame detection ───────────────────────────────────────────────────


def test_finds_the_frames_of_a_short_strip_and_skips_the_empty_window() -> None:
    bed = _bed()
    starts = [22.0, 60.0, 98.0, 136.0]
    _strip(bed, _STRIPS[0], starts, 173.5)
    _fill(bed, *(_STRIPS[1][0], _STRIP_TOP, _STRIPS[1][1], _STRIP_BOTTOM), 1.0)
    frames = find_frames(_uint16(bed), PREVIEW_DPI)
    _assert_covers(frames, starts)
    assert frames[0].left == pytest.approx(_STRIPS[0][0], abs=0.2)
    assert frames[0].right == pytest.approx(_STRIPS[0][1], abs=0.2)


def test_two_strips_count_from_the_left_strip() -> None:
    bed = _bed()
    first = [22.0 + 37.6 * i for i in range(6)]
    second = [24.0 + 38.2 * i for i in range(5)]
    _strip(bed, _STRIPS[0], first, _STRIP_BOTTOM)
    _strip(bed, _STRIPS[1], second, 216.0)
    _assert_covers(find_frames(_uint16(bed), PREVIEW_DPI), first + second)


def test_a_half_clear_picture_is_one_frame_and_a_blank_one_is_none() -> None:
    bed = _bed()
    starts = [23.0, 61.0, 99.0, 137.0]
    _strip(bed, _STRIPS[0], starts, 175.0)
    x0, x1 = _STRIPS[0]
    _fill(bed, x0, 70.0, x1, 84.0, _BASE)  # a clear part across the whole film
    _fill(bed, x0, 99.0, x1, 135.0, _BASE)  # an unexposed frame
    _assert_covers(find_frames(_uint16(bed), PREVIEW_DPI), [23.0, 61.0, 137.0])


def test_finds_slides_between_dark_rebates() -> None:
    bed = _bed()
    starts = [23.0, 61.0, 99.0]
    x0, x1 = _STRIPS[0]
    _fill(bed, x0, _STRIP_TOP, x1, _STRIP_BOTTOM, 1.0)
    _fill(bed, x0, _STRIP_TOP, x1, 136.5, 0.004)
    for seed, y in enumerate(starts):
        _picture(bed, x0, y, x1, y + 36.0, 0.7, seed)
    _assert_covers(find_frames(_uint16(bed), PREVIEW_DPI, positive=True), starts)


@pytest.mark.parametrize("positive", [False, True])
def test_one_slot_can_hold_a_negative_strip_and_a_slide_strip(positive: bool) -> None:
    bed = _bed()
    negatives, slides = [22.0, 60.0, 98.0], [138.0, 176.0]
    x0, x1 = _STRIPS[0]
    _strip(bed, _STRIPS[0], negatives, 135.5)
    _fill(bed, x0, 135.5, x1, 214.0, 0.012)
    for seed, y in enumerate(slides):
        _picture(bed, x0, y, x1, y + 36.0, 0.6, seed)
    _assert_covers(find_frames(_uint16(bed), PREVIEW_DPI, positive=positive), negatives + slides)


@pytest.mark.parametrize("positive", [False, True])
def test_a_slide_strip_shows_its_film_even_with_a_dark_and_a_warm_picture(positive: bool) -> None:
    bed = _bed()
    starts = [23.0, 61.0, 99.0, 137.0]
    x0, x1 = _STRIPS[1]
    _fill(bed, x0, _STRIP_TOP, x1, _STRIP_BOTTOM, 1.0)
    _fill(bed, x0, _STRIP_TOP, x1, 174.5, 0.016)
    for seed, (y, level) in enumerate(zip(starts, (0.5, 0.034, (0.6, 0.25, 0.08), 0.5))):
        _picture(bed, x0, y, x1, y + 36.0, level, seed)
    _assert_covers(find_frames(_uint16(bed), PREVIEW_DPI, positive=positive), starts)


def test_a_black_and_white_strip_is_cut_as_a_negative() -> None:
    bed = _bed()
    starts = [22.0, 60.0, 98.0, 136.0]
    _strip(bed, _STRIPS[0], starts, 173.5, base=0.6)
    _assert_covers(find_frames(_uint16(bed), PREVIEW_DPI), starts)


def test_cuts_a_120_strip_at_its_rebates() -> None:
    bed = _bed()
    _fill(bed, 80, _STRIP_TOP, 137, _STRIP_BOTTOM, _BASE)
    for seed, y in enumerate((25.0, 87.0, 149.0)):
        _picture(bed, 80, y, 137, y + 56.0, _BASE, seed)
    frames = find_frames(_uint16(bed), PREVIEW_DPI)
    assert [round(f.top) for f in frames] == pytest.approx([25, 87, 149], abs=1)
    assert all(f.height == pytest.approx(57.0, abs=1.0) for f in frames)


def _mounts(places: str) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """A holder with one place for each letter: a (L)andscape or (U)pright slide, an (E)mpty place, a mount with no (F)ilm."""
    bed = _bed()
    pictures = []
    for seed, place in enumerate(places):
        x, y = 108.0, 52.0 + 56.0 * seed
        _fill(bed, x - 37.0, y - 15.0, x + 37.0, y + 15.0, 1.0)
        _fill(bed, x - 25.5, y - 25.5, x + 25.5, y + 25.5, 1.0)
        if place == "E":
            continue
        _fill(bed, x - 25.0, y - 25.0, x + 25.0, y + 25.0, 0.01)
        for side in (-1, 1):
            _fill(bed, x + side * 22.0 - 2.0, y - 24.0, x + side * 22.0 + 2.0, y + 24.0, 0.045)
        half_x, half_y = (11.2, 17.2) if place == "U" else (17.2, 11.2)
        box = (x - half_x, y - half_y, x + half_x, y + half_y)
        if place == "F":
            _fill(bed, *box, 1.0)
            continue
        _picture(bed, *box, 0.7, seed)
        pictures.append(box)
    return _uint16(bed), pictures


@pytest.mark.parametrize("positive", [True, False])
@pytest.mark.parametrize("places", ["LLLL", "UUUU", "LUUU", "ULUL", "LEEE", "EEUE", "LFFL", "FFFF"])
def test_each_mounted_slide_is_one_frame_in_any_place_and_direction(places: str, positive: bool) -> None:
    scan, pictures = _mounts(places)
    frames = find_frames(scan, PREVIEW_DPI, positive=positive)
    assert len(frames) == len(pictures)
    for frame, (left, top, right, bottom) in zip(frames, pictures):
        edges = (left - frame.left, top - frame.top, frame.right - right, frame.bottom - bottom)
        assert all(0.2 < edge < 1.0 for edge in edges)


def test_mounted_slides_count_column_by_column() -> None:
    bed = _bed()
    for x in (110.0, 60.0):
        for seed, y in enumerate((30.0, 90.0)):
            _picture(bed, x, y, x + 34.4, y + 22.4, 0.7, seed)
    frames = find_frames(_uint16(bed), PREVIEW_DPI, positive=True)
    assert [(f.left > 100, f.top > 80) for f in frames] == [(False, False), (False, True), (True, False), (True, True)]


def test_a_slide_with_a_black_side_keeps_its_whole_opening() -> None:
    scan, [(left, top, right, bottom)] = _mounts("LEEE")
    mm = PREVIEW_DPI / 25.4
    scan[int(top * mm) : int(bottom * mm), int(left * mm) : int((left + 12.0) * mm)] = 600
    [frame] = find_frames(scan, PREVIEW_DPI, positive=True)
    assert frame.left < left and frame.top < top and frame.right > right and frame.bottom > bottom


def test_an_empty_holder_has_no_frames() -> None:
    bed = _bed()
    for x0, x1 in _STRIPS:
        _fill(bed, x0, _STRIP_TOP, x1, _STRIP_BOTTOM, 1.0)
    assert find_frames(_uint16(bed), PREVIEW_DPI) == []
    assert find_frames(np.zeros((2953, 1736, 3), dtype=np.uint16), PREVIEW_DPI) == []


# ── infrared ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(("dpi", "expected"), [(300, 600), (600, 600), (2400, 2400), (4800, 2400), (9600, 2400)])
def test_infrared_runs_at_a_resolution_the_mode_has(dpi: int, expected: int) -> None:
    assert infrared_dpi(dpi) == expected


@pytest.mark.parametrize(("dpi", "ir_dpi"), [(300, 600), (1200, 1200), (4800, 2400)])
@pytest.mark.parametrize(("left", "toward"), [(76.5, 1), (125.0, -1)])
def test_infrared_follows_the_lens_and_keeps_a_one_pixel_defect(dpi: int, ir_dpi: int, left: float, toward: int) -> None:
    """The infrared lies left of the color on the left strip, and right of it on the right strip."""
    size = round(12 * ir_dpi / 25.4)
    shape = (40 * dpi // ir_dpi, round(11 * dpi / 25.4))
    for column in range(round(size * 0.2), round(size * 0.8), 7):
        ir = np.full((40, size), 40000, dtype=np.uint16)
        ir[20, column] = 9000
        placed, covered = infrared_on_color(ir, shape, dpi=dpi, ir_dpi=ir_dpi, left=left, ir_left=left - 0.508)
        assert placed.shape == covered.shape == shape and covered.all()
        rows, cols = np.nonzero(placed == 9000)
        assert len(rows) and rows.min() == 20 * dpi // ir_dpi
        ir_mm = left - 0.508 + (column + 0.5) * 25.4 / ir_dpi
        color_mm = left + (cols.mean() + 0.5) * 25.4 / dpi
        assert (color_mm - ir_mm) * toward > 0.03
        assert color_mm - ir_mm == pytest.approx(0.0067 * (107.5 - color_mm), abs=25.4 / min(dpi, ir_dpi))


def test_infrared_marks_the_pixels_it_does_not_cover() -> None:
    _, covered = infrared_on_color(np.ones((9, 40), dtype=np.uint16), (10, 20), dpi=600, ir_dpi=600, left=76.5, ir_left=76.5)
    assert not covered[9].any()
    assert not covered[:, 0].any() and covered[:9, 6:].all()


def _dusty(slips: list[tuple[int, int]], *, dust: int = 400, shape: tuple[int, int] = (1600, 600)) -> tuple[np.ndarray, np.ndarray]:
    """A red plane, and its infrared read `slip` rows too early from each `(row, slip)` on."""
    rng = np.random.default_rng(4)
    light = np.ones(shape)
    for y, x in zip(rng.integers(0, shape[0] - 9, dust), rng.integers(0, shape[1] - 9, dust)):
        light[y : y + rng.integers(4, 9), x : x + rng.integers(4, 9)] = 0.5
    slip = np.zeros(shape[0], dtype=int)
    for row, value in slips:
        slip[row:] = value
    picture = 0.5 + 0.3 * np.sin(np.arange(shape[0]) / 90.0)[:, None]
    red = light * picture * rng.normal(1.0, 0.01, shape)
    ir = light[np.clip(np.arange(shape[0]) - slip, 0, shape[0] - 1)] * rng.normal(1.0, 0.01, shape)
    return (red * 40000).astype(np.uint16), (ir * 40000).astype(np.uint16)


@pytest.mark.parametrize("slips", [[(0, 0)], [(0, 5)], [(0, -4)], [(0, 6), (189, 2)]])
def test_infrared_follows_the_carriage_along_the_film(slips: list[tuple[int, int]]) -> None:
    red, ir = _dusty(slips)
    expected = np.zeros(len(red), dtype=int)
    for row, value in slips:
        expected[row:] = value
    found = carriage_slip(red, ir, 4800)
    # The change lies at the edge of a band, and a band is 1 mm.
    assert (found == expected).mean() > 0.98
    placed, covered = without_slip(red, ir, np.ones(ir.shape, dtype=bool), 4800)
    straight = _dusty([(0, 0)])[1]
    settled = slice(400, -10)
    assert ((placed[settled] < 30000) == (straight[settled] < 30000)).mean() > 0.999
    last = slips[-1][1]
    assert covered[:, 0].sum() == len(ir) - max(last, 0) - max(-slips[0][1], 0)


def test_infrared_without_dust_keeps_its_place() -> None:
    red, ir = _dusty([(0, 0)], dust=0)
    covered = np.ones(ir.shape, dtype=bool)
    assert not carriage_slip(red, ir, 4800).any()
    assert without_slip(red, ir, covered, 4800)[0] is ir


def test_a_crop_smaller_than_the_search_keeps_its_infrared() -> None:
    red, ir = _dusty([(0, 0)], dust=1, shape=(12, 40))
    assert not carriage_slip(red, ir, 4800).any()


@pytest.mark.parametrize("dpi", [600, 2400])
def test_infrared_is_black_under_a_mount_and_keeps_the_dust(dpi: int) -> None:
    edge = dpi // 50
    ir = np.full((dpi, dpi + 1), 50000, dtype=np.uint16)
    ir[:edge], ir[-edge:], ir[:, :edge], ir[:, -edge:] = 2600, 2600, 2600, 2600
    middle = dpi // 2
    ir[middle : middle + edge, middle : middle + edge] = 9000
    cleaned = without_holder(ir, dpi)
    assert not cleaned[:edge].any() and not cleaned[:, -edge:].any()
    inside = slice(2 * edge, -2 * edge)
    assert np.array_equal(cleaned[inside, inside], ir[inside, inside])


def test_a_hair_at_the_edge_of_the_scan_is_not_a_mount() -> None:
    ir = np.full((600, 800), 50000, dtype=np.uint16)
    ir[:200, 300:306] = 9000
    assert without_holder(ir, 600) is ir


# ── the device ────────────────────────────────────────────────────────


class _Option(SimpleNamespace):
    def is_active(self) -> bool:
        return True

    def is_settable(self) -> bool:
        return True


class _Pixma:
    """A python-sane device with the option rules of `pixma` on this scanner."""

    def __init__(self, bed: np.ndarray) -> None:
        self.__dict__.update(bed=bed, values={"source": "Flatbed", "mode": "Color", "resolution": 75}, passes=[], ran=False)

    @property
    def opt(self) -> dict[str, _Option]:
        film = self.values["source"] == "Transparency Unit"
        infrared = self.values["mode"] == "Infrared"
        dpi = [600, 1200, 2400] if infrared else [300, 600, 1200, 2400, 4800, 9600]
        modes = ["Color", "Gray", "Infrared"] if film else ["Color", "Gray", "48 bits color"]
        across, along = _Option(constraint=(0.0, 216.07, 0.0), unit=3), _Option(constraint=(0.0, 297.01, 0.0), unit=3)
        return {
            "source": _Option(constraint=["Flatbed", "Transparency Unit"]),
            "mode": _Option(constraint=modes),
            "resolution": _Option(constraint=dpi),
            "tl_x": across,
            "br_x": across,
            "tl_y": along,
            "br_y": along,
        }

    def __setattr__(self, name: str, value: Any) -> None:
        constraint = self.opt[name].constraint
        if isinstance(constraint, list):
            assert value in constraint, f"{name}={value}"
        else:
            assert constraint[0] <= value <= constraint[1], f"{name}={value}"
        self.values[name] = value

    def reopened(self) -> "_Pixma":
        self.__dict__["ran"] = False
        return self

    def start(self) -> None:
        if self.ran:
            raise RuntimeError("Error during device I/O")  # the unit ends a scan only on close
        self.__dict__["ran"] = True
        self.passes.append(dict(self.values))

    def arr_snap(self, progress=None) -> np.ndarray:
        v = self.values
        step = v["resolution"] / 25.4
        shape = (round((v["br_y"] - v["tl_y"]) * step), round((v["br_x"] - v["tl_x"]) * step))
        if v["mode"] == "Infrared":
            return np.full(shape, 40000, dtype=np.uint16)
        if v["resolution"] == PREVIEW_DPI and v["br_x"] == BED_WIDTH_MM:
            return self.bed
        return np.full((*shape, 3), 9000, dtype=np.uint16)

    def cancel(self) -> None:
        pass

    def close(self) -> None:
        pass


def _loaded(count: int) -> np.ndarray:
    bed = _bed()
    _strip(bed, _STRIPS[0], [22.0 + 38.0 * i for i in range(count)], 22.0 + 38.0 * count)
    return _uint16(bed)


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> tuple[SaneBackend, _Pixma, ScannerDevice]:
    dev = _Pixma(_loaded(3))
    module = SimpleNamespace(
        init=lambda: None,
        get_devices=lambda: [(_ID, "CANON", "Canoscan 9000F", "multi-function peripheral")],
        open=lambda _id: dev.reopened(),
    )
    monkeypatch.setitem(__import__("sys").modules, "sane", module)
    backend = SaneBackend()
    [device] = backend.list_devices()
    return backend, dev, device


def _params(**changes: Any) -> ScanParams:
    return ScanParams(**{"dpi": 1200, "depth": 16, "capture_ir": False, "frame": 1, **changes})


def _scan(backend: SaneBackend, **changes: Any):
    return backend.scan(_ID, _params(**changes), lambda *_: None, threading.Event())


def test_only_the_two_9000f_models_take_this_path() -> None:
    assert is_canoscan_9000f("pixma:04A91908") and is_canoscan_9000f("pixma:04A9190D")
    assert not is_canoscan_9000f("pixma:04A91901") and not is_canoscan_9000f("genesys:libusb:001:008")


def test_capabilities_describe_the_transparency_unit(rig) -> None:
    caps = rig[2].capabilities
    assert caps.ir_channel and caps.roll_discovery and caps.manual_holder and caps.dpi_fixed
    assert caps.supported_depths == (16,)
    assert caps.supported_dpi == (300, 600, 1200, 2400, 4800, 9600)


def test_detected_frames_scan_without_a_second_measurement(rig) -> None:
    backend, dev, _ = rig
    assert backend.detect_frames(_ID) == 3
    results = [_scan(backend, frame=n, capture_ir=True) for n in (1, 2, 3)]
    assert [(p["mode"], p["resolution"]) for p in dev.passes] == [("Color", 300)] + [("Color", 1200), ("Infrared", 1200)] * 3
    for result in results:
        assert result.rgb.dtype == np.uint16 and result.ir.shape == result.rgb.shape[:2]
    tops = [p["tl_y"] for p in dev.passes[1::2]]
    assert tops == pytest.approx([22.0, 60.0, 98.0], abs=0.9)
    assert max(p["br_x"] for p in dev.passes) <= BED_WIDTH_MM


def test_a_scan_with_infrared_names_its_scanner_and_film(rig) -> None:
    backend, _dev, _ = rig
    assert _scan(backend, capture_ir=True).capture_info == canoscan_info("negative", 1200)
    assert _scan(backend, frame=2).capture_info is None


def test_a_held_session_scans_frame_after_frame(rig) -> None:
    backend, dev, _ = rig
    with backend.open_session(_ID) as session:
        for frame in (1, 2):
            session.scan(_params(frame=frame, capture_ir=True), lambda *_: None, threading.Event())
    assert [p["mode"] for p in dev.passes] == ["Color"] + ["Color", "Infrared"] * 2


def test_new_film_is_measured_again(rig) -> None:
    backend, dev, _ = rig
    assert backend.detect_frames(_ID) == 3
    _scan(backend, frame=1)
    dev.__dict__["bed"] = _loaded(5)
    assert backend.detect_frames(_ID) == 5
    _scan(backend, frame=1)
    dev.__dict__["bed"] = _loaded(2)
    _scan(backend, frame=1)
    with pytest.raises(RuntimeError, match="Frame 5"):
        _scan(backend, frame=5)


def test_window_and_offset_move_the_scan(rig) -> None:
    backend, dev, _ = rig
    _scan(backend, frame=2)
    whole = dev.passes[-1]
    _scan(backend, frame=3, frame_offset_mm=1.5, window=(0.25, 0.5, 0.75, 1.0))
    part = dev.passes[-1]
    assert part["br_x"] - part["tl_x"] == pytest.approx((whole["br_x"] - whole["tl_x"]) / 2, abs=0.05)
    assert part["br_y"] == pytest.approx(whole["br_y"] + 38.0 + 1.5, abs=0.6)


def _lose_the_address(monkeypatch: pytest.MonkeyPatch, backend: SaneBackend) -> list[str]:
    """The scanner opens again only after a new start of SANE."""
    calls: list[str] = []
    opened = backend._sane.open

    def open_device(device_id: str):
        if "init" not in calls:
            raise RuntimeError("Invalid argument")
        return opened(device_id)

    monkeypatch.setattr(backend._sane, "open", open_device)
    monkeypatch.setattr(backend._sane, "init", lambda: calls.append("init"))
    monkeypatch.setattr(backend._sane, "exit", lambda: calls.append("exit"), raising=False)
    return calls


def test_a_scanner_that_lost_its_usb_address_opens_again(rig, monkeypatch) -> None:
    backend, _dev, _ = rig
    calls = _lose_the_address(monkeypatch, backend)
    assert backend.detect_frames(_ID) == 3
    assert calls == ["exit", "init"]


def test_a_refresh_finds_a_scanner_that_lost_its_usb_address(rig, monkeypatch) -> None:
    backend, _dev, device = rig
    _lose_the_address(monkeypatch, backend)
    assert [found.id for found in backend.refresh_devices()] == [device.id]


def test_sane_does_not_start_again_under_another_open_scanner(rig, monkeypatch) -> None:
    backend, _dev, _ = rig
    calls = _lose_the_address(monkeypatch, backend)
    backend._active_sessions["other"] = SimpleNamespace(device_id="other", opened_id="other")
    with pytest.raises(RuntimeError, match="Failed to open scanner"):
        backend.detect_frames(_ID)
    assert calls == []


def test_a_nudge_stays_on_the_bed() -> None:
    rect = FrameRect(76.0, 210.0, 100.0, 247.0)
    assert nudged(rect, 9.0).bottom == BED_HEIGHT_MM
    assert nudged(rect, -400.0).top == 0.0


def test_strip_preview_cuts_landscape_tiles_and_moves_them_without_a_pass(rig) -> None:
    backend, dev, device = rig
    session = backend.open_roll(device, dpi=300)
    previews = list(session.preview(range(1, 101), cancel=threading.Event()))
    assert [p.slot for p in previews] == [1, 2, 3]
    assert all(p.rgb.shape[1] > p.rgb.shape[0] for p in previews)
    moved = previews[0].cut(0.05)
    assert moved.offset == pytest.approx(0.05)
    assert len(dev.passes) == 1


def test_stop_during_a_pass_ends_the_scan(rig) -> None:
    backend, dev, _ = rig
    backend.detect_frames(_ID)
    stop = threading.Event()
    with pytest.raises(RuntimeError, match="cancelled"):
        backend.scan(_ID, _params(capture_ir=True), lambda *_: stop.set(), stop)
    assert [p["mode"] for p in dev.passes[1:]] == ["Color"]


def test_an_empty_holder_says_so(rig) -> None:
    backend, dev, _ = rig
    dev.__dict__["bed"] = _uint16(_bed())
    assert backend.detect_frames(_ID) == 0
    with pytest.raises(RuntimeError, match="No frames"):
        _scan(backend)
