"""A drag of rotation, tilt, swing or distortion keeps the meter readings of the frame before it.
The frame after the drag measures again, and equals a frame that no drag came before."""

import math
from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np
import pytest

import negpy.services.rendering.gpu_engine as gpu_engine
import negpy.services.rendering.image_processor as image_processor
from negpy.domain.interfaces import PipelineContext
from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.logic import carry_rect, frame_to_film_matrix, turned_crop
from negpy.features.geometry.models import GeometryConfig, with_auto_crop
from negpy.features.geometry.processor import GeometryProcessor
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.services.view.coordinate_mapping import CoordinateMapping

needs_gpu = pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")

_WARPS = [{"fine_rotation": 3.0}, {"converge_v": 6.0}, {"converge_h": -6.0}, {"distortion_k1": 0.05}]


def _sub(cfg: WorkspaceConfig, name: str, **kw) -> WorkspaceConfig:
    return replace(cfg, **{name: replace(getattr(cfg, name), **kw)})


def _film(in_holder: bool = False) -> np.ndarray:
    """A negative with dense corners, so a warp moves different film into the meter."""
    rng = np.random.default_rng(0)
    h, w = 400, 600
    yy, xx = np.mgrid[0:h, 0:w]
    t = 0.2 + 0.5 * xx / w + 0.8 * ((yy / h - 0.5) ** 2 + (xx / w - 0.5) ** 2)
    img = np.stack([0.70 * 10 ** (-1.2 * t), 0.45 * 10 ** (-1.3 * t), 0.25 * 10 ** (-1.4 * t)], -1)
    img *= rng.uniform(0.9, 1.1, img.shape)
    if in_holder:
        frame = np.full((h, w, 3), 3e-4)
        frame[60:340, 90:510] = (0.70, 0.45, 0.25)
        frame[72:328, 102:498] = img[72:328, 102:498]
        img = frame
    return np.ascontiguousarray(img, dtype=np.float32)


def _crops() -> dict[str, WorkspaceConfig]:
    base = WorkspaceConfig()
    plain = _sub(base, "geometry", crop_to_valid=False, crop_from_auto=False)
    return {
        "whole frame": plain,
        "void-free crop": _sub(plain, "geometry", crop_to_valid=True),
        "own crop": _sub(plain, "geometry", crop_rect=(0.2, 0.2, 0.8, 0.7)),
        "auto crop": with_auto_crop(plain, True),
    }


def _found(cfg: WorkspaceConfig, metrics: dict) -> WorkspaceConfig:
    """`cfg` with the auto crop that its render found."""
    rect, key, *_ = metrics["autocrop_resolved"]
    return _sub(cfg, "geometry", crop_rect=rect, crop_detect_key=key)


def _turned(start: WorkspaceConfig, img: np.ndarray, angle: float) -> WorkspaceConfig:
    return replace(start, geometry=turned_crop(start.geometry, replace(start.geometry, fine_rotation=angle), img.shape))


class _Bench:
    """One engine that takes the drag, and one that renders each frame from nothing."""

    def __init__(self) -> None:
        self.img = _film(in_holder=True)
        self.proc = image_processor.ImageProcessor()

    def render(self, cfg: WorkspaceConfig, *, hold: bool = False, proc=None) -> tuple[np.ndarray, dict]:
        out, metrics = (proc or self.proc).run_pipeline(self.img, cfg, "film", render_size_ref=600.0, hold_meter=hold)
        assert "gpu_fallback" not in metrics
        return out.readback().copy(), metrics

    def fresh(self, cfg: WorkspaceConfig) -> tuple[np.ndarray, dict]:
        proc = image_processor.ImageProcessor()
        try:
            return self.render(cfg, proc=proc)
        finally:
            proc.cleanup()


@pytest.fixture
def bench():
    b = _Bench()
    yield b
    b.proc.cleanup()


@needs_gpu
@pytest.mark.parametrize("crop", list(_crops()))
@pytest.mark.parametrize("warp", _WARPS, ids=lambda w: next(iter(w)))
def test_the_frame_after_a_drag_equals_one_with_no_drag(bench, crop, warp):
    start = _crops()[crop]
    end = _sub(start, "geometry", **warp)
    name, value = next(iter(warp.items()))
    bench.render(start)
    for part in (0.3, 0.7, 1.0):
        bench.render(_sub(start, "geometry", **{name: value * part}), hold=True)

    # The last drag frame has these settings already, so only the readings tell the two apart.
    settled, settled_metrics = bench.render(end)
    fresh, fresh_metrics = bench.fresh(end)
    assert np.array_equal(settled, fresh)
    for reading in ("metered_anchor", "textural_range", "shadow_point", "highlight_point", "neutral_axis_refs", "scan_clip_fractions"):
        assert settled_metrics[reading] == fresh_metrics[reading], reading


@needs_gpu
@pytest.mark.parametrize("of", ["the baseline", "a work print"])
@pytest.mark.parametrize("crop", ["whole frame", "own crop"])
def test_each_half_of_the_split_keeps_its_readings_in_a_drag(bench, crop, of):
    edit = _sub(_sub(_crops()[crop], "exposure", auto_exposure=False), "retouch", dust_threshold=0.5)
    baseline, readings = _crops()[crop], ("metered_anchor", "textural_range", "scan_clip_fractions")
    if of == "a work print":
        baseline = _sub(baseline, "process", analysis_rect=(0.3, 0.3, 0.6, 0.6))
    still = {cfg.exposure: bench.render(cfg)[1] for cfg in (edit, baseline)}
    for angle in (3.0, 5.0):
        for cfg in (baseline, edit):
            _, held = bench.render(_sub(cfg, "geometry", fine_rotation=angle), hold=True)
            assert [held[r] for r in readings] == [still[cfg.exposure][r] for r in readings]
    assert len(bench.proc._held_meter_rects) <= 2
    for cfg in (edit, baseline):
        end = _sub(cfg, "geometry", fine_rotation=3.0)
        assert np.array_equal(bench.render(end)[0], bench.fresh(end)[0]), "the settled frame measures again"

    bench.proc.engine_gpu.drop_held_meter(_sub(edit, "geometry", fine_rotation=8.0).geometry)
    assert bench.proc.engine_gpu._analysis_cache is None and bench.proc.engine_gpu._other_meter[0] is None


@needs_gpu
def test_other_renders_leave_the_readings_of_both_halves(bench):
    """The proof view prints with the canvas's own processor."""
    edit = _sub(_crops()["whole frame"], "exposure", auto_exposure=False)
    halves = (_crops()["whole frame"], edit)
    still = {cfg.exposure: bench.render(cfg)[1]["metered_anchor"] for cfg in halves}
    kept = bench.proc.held_readings()
    for density in (0.8, 1.2):
        small = bench.img[::2, ::2].copy()
        bench.proc.run_pipeline(small, _sub(edit, "exposure", density=density), "proof", render_size_ref=300.0)
    bench.proc.hold_readings(kept)
    for cfg in halves:
        _, held = bench.render(_sub(cfg, "geometry", fine_rotation=4.0), hold=True)
        assert held["metered_anchor"] == still[cfg.exposure]


@needs_gpu
def test_a_drag_keeps_the_readings_and_measures_nothing(bench, monkeypatch):
    start = _crops()["whole frame"]
    _, before = bench.render(start)
    grids, boxes = [], []
    grid, box = gpu_engine.prefilter_log_grid, image_processor.resolve_meter_rect
    monkeypatch.setattr(gpu_engine, "prefilter_log_grid", lambda *a, **k: grids.append(1) or grid(*a, **k))
    monkeypatch.setattr(image_processor, "resolve_meter_rect", lambda *a, **k: boxes.append(1) or box(*a, **k))

    for angle in (1.0, 2.0, 3.0):
        _, held = bench.render(_sub(start, "geometry", fine_rotation=angle), hold=True)
        assert held["metered_anchor"] == before["metered_anchor"]
        assert held["scan_clip_fractions"] == before["scan_clip_fractions"]
        assert "meter_resolved" not in held
    assert (grids, boxes) == ([], [])

    _, after = bench.render(_sub(start, "geometry", fine_rotation=3.0))
    assert (len(grids), len(boxes)) == (1, 1)
    assert after["metered_anchor"] != before["metered_anchor"]


@needs_gpu
def test_a_drag_on_the_small_copy_of_a_large_preview_keeps_the_readings(bench, monkeypatch):
    """An HQ preview renders its drag frames from a smaller copy."""
    start = _crops()["auto crop"]
    _, before = bench.render(start)
    turned = _turned(_found(start, before), bench.img, 3.0)
    large, bench.img = bench.img, bench.img[::2, ::2].copy()
    _, held = bench.render(turned, hold=True)
    assert "autocrop_resolved" not in held and "meter_resolved" not in held
    assert held["metered_anchor"] == before["metered_anchor"]

    bench.img = large
    settled, metrics = bench.render(turned)
    fresh, fresh_metrics = bench.fresh(turned)
    assert np.array_equal(settled, fresh)
    assert metrics["metered_anchor"] == fresh_metrics["metered_anchor"] != before["metered_anchor"]


@needs_gpu
@pytest.mark.parametrize("change", [{"autocrop_rebate_trim": 0.0}, {"autocrop_ratio": "1:1"}])
def test_an_auto_crop_that_looks_for_another_picture_measures_it(bench, change):
    start = _crops()["auto crop"]
    _, before = bench.render(start)
    found = before["autocrop_resolved"]
    changed = _sub(start, "geometry", crop_rect=found.rect, crop_detect_key=found.key, **change)
    _, dragged = bench.render(changed, hold=True)
    _, fresh = bench.fresh(changed)
    assert dragged["metered_anchor"] == fresh["metered_anchor"] != before["metered_anchor"]


@needs_gpu
def test_an_auto_crop_that_moves_with_the_film_keeps_the_readings(bench):
    start = _crops()["auto crop"]
    _, before = bench.render(start)
    start = _found(start, before)
    for angle in (2.0, 5.0):
        _, held = bench.render(_turned(start, bench.img, angle), hold=True)
        assert held["metered_anchor"] == before["metered_anchor"]
        assert held["active_roi"] != before["active_roi"]


@needs_gpu
@pytest.mark.parametrize("route", ["cpu", "tiles"])
@pytest.mark.parametrize("before", ["a print", "nothing"])
def test_the_next_drag_does_not_read_what_the_last_one_held(bench, monkeypatch, route, before):
    """An HQ preview prints its full frames in tiles, which leave the engine's meter cache alone. With nothing
    before it, the first frame of the drag measures."""
    start = _crops()["own crop"]
    turned = _sub(start, "geometry", fine_rotation=5.0)
    if before == "a print":
        bench.render(start)
    bench.render(_sub(start, "geometry", fine_rotation=1.0), hold=True)
    with monkeypatch.context() as m:
        m.setattr(bench.proc.engine_gpu, "requires_tiling", lambda *a, **k: True)
        bench.proc.run_pipeline(bench.img, turned, "film", render_size_ref=600.0, prefer_gpu=route == "tiles")
    brighter = _sub(turned, "exposure", density=1.2)
    _, dragged = bench.render(brighter, hold=True)
    _, fresh = bench.fresh(brighter)
    assert dragged["metered_anchor"] == fresh["metered_anchor"]


@needs_gpu
def test_a_print_slider_drag_leaves_the_readings_filed_as_measured(bench, monkeypatch):
    start = _crops()["whole frame"]
    bench.render(start)
    anchors = []
    anchor = gpu_engine.measure_anchor_from_log
    monkeypatch.setattr(gpu_engine, "measure_anchor_from_log", lambda *a, **k: anchors.append(1) or anchor(*a, **k))
    bench.render(_sub(start, "exposure", density=1.2), hold=True)
    bench.render(_sub(start, "exposure", density=1.2))
    assert anchors == []


@needs_gpu
def test_a_tilt_drag_that_shrinks_a_drawn_crop_keeps_the_readings(bench):
    start = _crops()["own crop"]
    x1, y1, x2, y2 = start.geometry.crop_rect
    _, before = bench.render(start)
    smaller = (x1 + 0.02, y1 + 0.02, x2 - 0.02, y2 - 0.02)
    _, held = bench.render(_sub(start, "geometry", converge_v=6.0, crop_rect=smaller), hold=True)
    assert held["metered_anchor"] == before["metered_anchor"]


@needs_gpu
@pytest.mark.parametrize("change", [("geometry", {"flip_horizontal": True}), ("process", {"analysis_buffer": 0.2})])
def test_a_drag_frame_with_another_change_measures(bench, change):
    start = _crops()["own crop"]
    bench.render(start)
    section, fields = change
    moved = _sub(_sub(start, "geometry", fine_rotation=2.0), section, **fields)
    held, _ = bench.render(moved, hold=True)
    fresh, _ = bench.fresh(moved)
    assert np.array_equal(held, fresh)


_CARRIED = [
    {"fine_rotation": 4.0},
    {"converge_v": 6.0},
    {"converge_h": -6.0},
    {"distortion_k1": 0.05},
    {"fine_rotation": -3.0, "converge_v": 4.0},
]


@pytest.mark.parametrize("turns", [0, 1])
@pytest.mark.parametrize("warp", _CARRIED, ids=str)
def test_a_carried_crop_stays_on_its_film(warp, turns):
    """The crop holds no film that it did not hold before the warp, and nearly all of what it did."""
    before = GeometryConfig(rotation=turns, fine_rotation=1.0, converge_v=-1.0, distortion_k1=0.01)
    after = replace(before, **warp)
    shape, rect = (400, 600, 3), (0.25, 0.3, 0.65, 0.7)
    x1, y1, x2, y2 = carry_rect(rect, shape, before, after)

    def in_source(nx: float, ny: float, geometry: GeometryConfig) -> tuple[float, float]:
        grid = CoordinateMapping.create_uv_grid(
            400,
            600,
            geometry.rotation,
            geometry.fine_rotation,
            False,
            False,
            autocrop=False,
            distortion_k1=geometry.distortion_k1,
            converge_v=geometry.converge_v,
            converge_h=geometry.converge_h,
        )
        return CoordinateMapping.map_click_to_raw(nx, ny, grid)

    assert in_source((x1 + x2) / 2, (y1 + y2) / 2, after) == pytest.approx(in_source(0.45, 0.5, before), abs=0.01)
    assert (x2 - x1) * (y2 - y1) > 0.85 * (0.65 - 0.25) * (0.7 - 0.3)
    assert (x2 - x1) / (y2 - y1) == pytest.approx((0.65 - 0.25) / (0.7 - 0.3))
    assert carry_rect(rect, shape, before, before) == pytest.approx(rect, abs=1e-4)


@pytest.mark.parametrize(
    "warp", [{"converge_v": 10.0}, {"converge_h": -10.0}, {"converge_v": 5.0, "converge_h": 5.0}, {"distortion_k1": 0.1}], ids=str
)
def test_a_carried_crop_takes_in_nothing_around_its_film(warp):
    """Tilt and Swing narrow the film at one end, where the scanner bed would show beside it."""
    shape, rect = (400, 600), (0.15, 0.15, 0.85, 0.85)
    film = np.zeros((*shape, 3), np.float32)
    film[60:340, 90:510] = 1.0
    after = GeometryConfig(**warp)
    out = GeometryProcessor(after).process(film, PipelineContext(scale_factor=1.0, original_size=(600, 400), process_mode="C41"))
    x1, y1, x2, y2 = carry_rect(rect, shape, GeometryConfig(), after)
    held = out[math.ceil(y1 * 400) + 1 : math.floor(y2 * 400) - 1, math.ceil(x1 * 600) + 1 : math.floor(x2 * 600) - 1]
    assert held.min() > 0.99
    assert (x2 - x1) * (y2 - y1) > 0.75 * 0.7 * 0.7


def test_a_turned_crop_keeps_its_size_and_a_full_one_stays_in_the_frame():
    flat, turned = GeometryConfig(), GeometryConfig(fine_rotation=5.0)
    x1, y1, x2, y2 = carry_rect((0.2, 0.2, 0.8, 0.8), (400, 600), flat, turned)
    assert (x2 - x1, y2 - y1) == pytest.approx((0.6, 0.6), abs=1e-6)
    x1, y1, x2, y2 = carry_rect((0.0, 0.05, 0.98, 1.0), (400, 600), flat, turned)
    assert min(x1, y1) >= -1e-9 and max(x2, y2) <= 1 + 1e-9


def test_a_crop_that_grows_on_the_film_stays_in_the_frame():
    before, after = GeometryConfig(converge_v=15.0), GeometryConfig(converge_v=-15.0)
    for rect in ((0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.9, 1.0), (0.05, 0.0, 1.0, 0.95)):
        for a, b in ((before, after), (after, before)):
            x1, y1, x2, y2 = carry_rect(rect, (400, 600), a, b)
            assert x2 - x1 <= 1 + 1e-9 and y2 - y1 <= 1 + 1e-9
            assert min(x1, y1) >= -1e-9 and max(x2, y2) <= 1 + 1e-9


def test_a_carried_crop_keeps_the_film_it_holds():
    """Tilt makes the film near one edge wider."""
    rect, before, after = (0.45, 0.02, 0.55, 0.12), GeometryConfig(), GeometryConfig(converge_v=15.0)
    x1, y1, x2, y2 = carry_rect(rect, (400, 600), before, after)
    to_film = frame_to_film_matrix(after, 600, 400)
    left, right = (p[:2] / p[2] for p in (to_film @ (x, (y1 + y2) / 2, 1.0) for x in (x1, x2)))
    assert left == pytest.approx((0.45, 0.07), abs=2e-3) and right == pytest.approx((0.55, 0.07), abs=2e-3)


def test_a_drag_holds_only_a_meter_rect_of_its_own_photo():
    proc = image_processor.ImageProcessor()
    img = _film(in_holder=True)
    start = _crops()["whole frame"]
    turned = _sub(start, "geometry", fine_rotation=1.0)
    resolved, _ = proc._meter_rect(img, start, "film", hold=False)
    assert proc._meter_rect(img, turned, "film", hold=True)[1] is None
    assert proc._meter_rect(img, turned, "another film", hold=True)[1] is not None

    proc._meter_rect(img, start, "film", hold=False)
    proc._meter_rect(img, _crops()["own crop"], "film", hold=False)
    assert proc._meter_rect(img, turned, "film", hold=True)[1] is not None, "a crop has no meter rect to hold"

    proc._meter_rect(img, start, "film", hold=False)
    measured = _sub(turned, "process", local_floors=(-2.0, -2.1, -2.2), local_ceils=(-0.5, -0.6, -0.7))
    held, _ = proc._meter_rect(img, measured, "film", hold=True)
    assert held.process.meter_rect == resolved.process.meter_rect
    assert held.process.local_floors == (0.0, 0.0, 0.0), "measured without the rect"


def test_a_drag_holds_a_meter_rect_for_each_half_of_the_split():
    """Healed hairs give the edit a source of its own."""
    proc, img = image_processor.ImageProcessor(), _film(in_holder=True)
    start = _crops()["whole frame"]
    turned = _sub(start, "geometry", fine_rotation=1.0)
    for source in ("an older edit", "film", "healed film", "healed film"):
        proc._meter_rect(img, start, source, hold=False)
    for source in ("film", "healed film"):
        assert proc._meter_rect(img, turned, source, hold=True)[1] is None
    assert proc._meter_rect(img, turned, "an older edit", hold=True)[1] is not None


def test_the_cpu_crop_tool_measures_a_crop_found_again_at_the_same_angle():
    """Auto Crop turned off and on, on a turned photo."""
    img, proc, fresh = _film(in_holder=True), image_processor.ImageProcessor(), image_processor.ImageProcessor()

    def shown(p, cfg, hold=False):
        out, metrics = p.run_pipeline(img, cfg, "film", render_size_ref=600.0, prefer_gpu=False, crop_preview_full=True, hold_meter=hold)
        return np.array(out), metrics

    start = _crops()["auto crop"]
    turned = _turned(_found(start, shown(proc, start)[1]), img, 6.0)
    _, held = shown(proc, turned, hold=True)
    again = _sub(start, "geometry", fine_rotation=6.0)
    settled, metrics = shown(proc, again)
    expected, wanted = shown(fresh, again)
    assert held["active_roi"] != wanted["active_roi"], "the test needs a crop that is found elsewhere"
    assert metrics["active_roi"] == wanted["active_roi"] and np.array_equal(settled, expected)


@needs_gpu
def test_the_print_measures_a_crop_found_again_at_the_same_angle(bench, monkeypatch):
    """The first drag frame after a print in tiles has nothing to hold, so it measures the crop that it turns."""
    start = _crops()["auto crop"]
    with monkeypatch.context() as m:
        m.setattr(bench.proc.engine_gpu, "requires_tiling", lambda *a, **k: True)
        metrics = bench.proc.run_pipeline(bench.img, start, "film", render_size_ref=600.0)[1]
    _, dragged = bench.render(_turned(_found(start, metrics), bench.img, 5.0), hold=True)
    again = _sub(start, "geometry", fine_rotation=5.0)
    print_, settled = bench.render(again)
    expected, fresh = bench.fresh(again)
    assert dragged["metered_anchor"] != fresh["metered_anchor"], "the test needs a crop that is found elsewhere"
    assert settled["metered_anchor"] == fresh["metered_anchor"] and np.array_equal(print_, expected)


def test_the_picture_box_is_found_once_per_drag_without_a_gpu(monkeypatch):
    boxes = []
    box = image_processor.resolve_meter_rect
    monkeypatch.setattr(image_processor, "resolve_meter_rect", lambda *a, **k: boxes.append(1) or box(*a, **k))
    proc = image_processor.ImageProcessor()
    img = _film(in_holder=True)
    start = _crops()["whole frame"]

    def render(angle: float, hold: bool) -> dict:
        cfg = _sub(start, "geometry", fine_rotation=angle)
        return proc.run_pipeline(img, cfg, "film", render_size_ref=600.0, prefer_gpu=False, hold_meter=hold)[1]

    assert render(0.0, False)["meter_resolved"].rect is not None
    for angle in (1.0, 2.0, 3.0):
        assert "meter_resolved" not in render(angle, True)
    assert len(boxes) == 1
    assert "meter_resolved" in render(3.0, False)
    assert len(boxes) == 2


@pytest.mark.parametrize(
    "change",
    [
        lambda c: _sub(c, "geometry", crop_rect=(0.2, 0.2, 0.8, 0.7)),
        lambda c: with_auto_crop(c, True),
        lambda c: _sub(c, "process", analysis_rect=(0.3, 0.3, 0.7, 0.7)),
    ],
    ids=["own crop", "auto crop", "freehand region"],
)
def test_a_drag_that_sets_its_own_meter_area_leaves_the_held_box_out(change):
    proc = image_processor.ImageProcessor()
    img = _film(in_holder=True)
    start = _sub(_crops()["whole frame"], "process", local_floors=(-2.0, -2.1, -2.2), local_ceils=(-0.5, -0.6, -0.7))
    resolved, _ = proc._meter_rect(img, start, "film", hold=False)
    assert resolved.process.meter_rect is not None
    moved = change(start)
    assert proc._meter_rect(img, moved, "film", hold=True) == (moved, None)


@pytest.mark.parametrize(
    "task, held",
    [({"interactive": True, "hold_meter": True}, True), ({"interactive": True}, False)],
)
def test_the_worker_holds_the_meter_for_the_drags_that_ask(task, held):
    from negpy.desktop.workers.render import RenderTask, RenderWorker

    worker = RenderWorker()
    worker._processor = MagicMock()
    img = np.zeros((4, 4, 3), np.float32)
    worker._processor.run_pipeline.return_value = (img, {})
    worker.process(RenderTask(buffer=img, config=WorkspaceConfig(), source_hash="film", preview_size=600.0, **task))
    assert worker._processor.run_pipeline.call_args.kwargs["hold_meter"] is held
