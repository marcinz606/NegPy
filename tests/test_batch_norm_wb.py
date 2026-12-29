"""Regression: batch normalization must decode each file with the same white
balance the render path uses (use_camera_wb = not linear_raw). Analysing in a
different WB space shifts per-channel bounds and produces a color cast (the
roll-average "everything goes red" bug).
"""

from dataclasses import replace

import numpy as np

from negpy.desktop.workers.render import NormalizationInput, NormalizationTask, NormalizationWorker
from negpy.domain.models import WorkspaceConfig
from negpy.features.lens.models import LensCorrections


class _FakePreviewService:
    """Records the use_camera_wb flag each file is decoded with."""

    def __init__(self) -> None:
        self.calls: dict[str, bool] = {}

    def peek_linear_preview(self, *_args, **_kwargs):
        return None

    def load_linear_preview(
        self,
        path,
        color_space,
        use_camera_wb,
        full_resolution,
        file_hash,
        demosaic="Auto",
        positive_decode="",
        highlight_mode=0,
        bake_camera_wb=False,
        lens_corrections=LensCorrections(),
        lens_flatfield=None,
        ice=None,
    ):
        self.calls[file_hash] = use_camera_wb
        raw = np.full((8, 8, 3), 0.5, dtype=np.float32)
        return raw, (8, 8), {}


def _frames(settings: dict[str, WorkspaceConfig]) -> list[NormalizationInput]:
    return [NormalizationInput(file_info={"path": f"/{h}.dng", "hash": h, "name": h}, config=cfg) for h, cfg in settings.items()]


def test_batch_analysis_decodes_in_render_wb(qapp):
    base = WorkspaceConfig()
    settings = {
        "h_cam": replace(base, process=replace(base.process, linear_raw=False)),
        "h_flat": replace(base, process=replace(base.process, linear_raw=True)),
    }
    preview = _FakePreviewService()
    worker = NormalizationWorker(preview)

    task = NormalizationTask(
        frames=_frames(settings),
        workspace_color_space="sRGB",
    )

    captured: list[tuple] = []
    worker.finished.connect(lambda f, c, o: captured.append((f, c, o)))

    worker.process(task)

    # use_camera_wb must equal (not linear_raw) for each file.
    assert preview.calls["h_cam"] is True  # linear_raw=False -> camera WB (matches render)
    assert preview.calls["h_flat"] is False  # linear_raw=True  -> flat WB

    # Sanity: analysis completed and emitted floors/ceils.
    assert len(captured) == 1
    floors, ceils, _outliers = captured[0]
    assert len(floors) == 3 and len(ceils) == 3


def test_a_roll_average_reads_the_light_of_each_frame_with_ml_awb(qapp, monkeypatch):
    from negpy.desktop.workers import render

    read, done = [], []
    monkeypatch.setattr(render, "light_reader", lambda: lambda picture: read.append(1) or np.array([2.0, 1.0, 0.5]))
    preview = _FakePreviewService()
    raw = np.power(10.0, -np.random.default_rng(0).uniform(0.3, 1.8, (64, 64, 1)) * np.array([0.8, 1.0, 1.2])).astype(np.float32)
    preview.load_linear_preview = lambda *_a, **_k: (raw, raw.shape[:2], {})
    worker = NormalizationWorker(preview)
    worker.finished.connect(lambda *result: done.append(result))
    base = WorkspaceConfig()

    settings = {"h": replace(base, process=replace(base.process, auto_wb=True))}
    worker.process(NormalizationTask(frames=_frames(settings), workspace_color_space="sRGB"))

    assert done and len(read) == 1


def test_batch_analysis_meters_each_frame_with_its_own_buffer_and_luma_range(qapp, monkeypatch):
    """Each file is analyzed with its own saved analysis_buffer / luma_range_clip."""
    import negpy.features.exposure.normalization as norm_mod

    captured_kwargs: list[dict] = []

    class _Bounds:
        floors = (0.0, 0.0, 0.0)
        ceils = (1.0, 1.0, 1.0)

    def _spy(transformed, **kwargs):
        captured_kwargs.append(kwargs)
        return _Bounds()

    monkeypatch.setattr(norm_mod, "analyze_log_exposure_bounds", _spy)

    base = WorkspaceConfig()
    settings = {
        "h1": replace(base, process=replace(base.process, analysis_buffer=0.20, luma_range_clip=5.0)),
        "h2": replace(base, process=replace(base.process, analysis_buffer=0.01, luma_range_clip=-2.0)),
    }
    worker = NormalizationWorker(_FakePreviewService())

    task = NormalizationTask(
        frames=_frames(settings),
        workspace_color_space="sRGB",
    )

    worker.process(task)

    assert sorted((kw["analysis_buffer"], kw["percentile_clip"]) for kw in captured_kwargs) == [(0.01, -2.0), (0.20, 5.0)]


def test_batch_analysis_meters_each_frames_own_region(qapp, monkeypatch):
    """A frame with a freehand region meters that region, as its render does; the rest
    keep the roll-wide buffer."""
    import negpy.features.exposure.normalization as norm_mod

    captured_kwargs: list[dict] = []

    class _Bounds:
        floors = (0.0, 0.0, 0.0)
        ceils = (1.0, 1.0, 1.0)

    def _spy(transformed, **kwargs):
        captured_kwargs.append(kwargs)
        return _Bounds()

    monkeypatch.setattr(norm_mod, "analyze_log_exposure_bounds", _spy)

    base = WorkspaceConfig()
    base = replace(base, process=replace(base.process, analysis_buffer=0.12))
    settings = {
        "h_region": replace(base, process=replace(base.process, analysis_rect=(0.25, 0.25, 0.75, 0.75))),
        "h_plain": base,
    }
    task = NormalizationTask(
        frames=_frames(settings),
        workspace_color_space="sRGB",
    )

    NormalizationWorker(_FakePreviewService()).process(task)

    by_roi = {kw["roi"]: kw["analysis_buffer"] for kw in captured_kwargs}
    assert by_roi == {(2, 6, 2, 6): 0.0, None: 0.12}


def test_batch_analysis_meters_the_meter_rect_of_a_frame_with_no_crop(qapp, monkeypatch):
    """As its render does: a frozen meter rect stands in for a crop, a crop outranks it, and a
    rect frozen under another detection is found again (here: no film box, so the whole frame)."""
    import negpy.features.exposure.normalization as norm_mod
    from negpy.features.geometry.logic import meter_detection_key

    captured_kwargs: list[dict] = []

    class _Bounds:
        floors = (0.0, 0.0, 0.0)
        ceils = (1.0, 1.0, 1.0)

    def _spy(transformed, **kwargs):
        captured_kwargs.append(kwargs)
        return _Bounds()

    monkeypatch.setattr(norm_mod, "analyze_log_exposure_bounds", _spy)

    base = WorkspaceConfig()
    meter = dict(meter_rect=(0.25, 0.25, 0.75, 0.75), meter_key=meter_detection_key(base.geometry, (8, 8)))
    settings = {
        "h_meter": replace(base, process=replace(base.process, **meter)),
        "h_crop": replace(base, geometry=replace(base.geometry, crop_rect=(0.0, 0.0, 0.5, 1.0)), process=replace(base.process, **meter)),
        "h_stale": replace(base, process=replace(base.process, meter_rect=(0.25, 0.25, 0.75, 0.75), meter_key="stale")),
    }
    task = NormalizationTask(
        frames=_frames(settings),
        workspace_color_space="sRGB",
    )

    NormalizationWorker(_FakePreviewService()).process(task)

    assert sorted((kw["roi"] for kw in captured_kwargs), key=str) == sorted([(2, 6, 2, 6), (0, 8, 0, 4), None], key=str)


class _VaryingPreviewService(_FakePreviewService):
    """Decodes each file to a flat color driven by `fills`, so a mocked analysis
    function can derive deterministic, per-file bounds straight from the pixel data."""

    def __init__(self, fills: dict[str, tuple[float, float, float]]) -> None:
        super().__init__()
        self.fills = fills

    def load_linear_preview(
        self,
        path,
        color_space,
        use_camera_wb,
        full_resolution,
        file_hash,
        demosaic="Auto",
        positive_decode="",
        highlight_mode=0,
        bake_camera_wb=False,
        lens_corrections=LensCorrections(),
        lens_flatfield=None,
        ice=None,
    ):
        self.calls[file_hash] = use_camera_wb
        raw = np.full((8, 8, 3), self.fills[file_hash], dtype=np.float32)
        return raw, (8, 8), {}


def _bounds_from_pixels(transformed, **_kwargs):
    """A fake analyze_log_exposure_bounds: floors/ceils bracket the fake decode's own
    flat fill color, so each frame's synthetic pixel value drives its own bounds."""

    class _Bounds:
        pass

    mean = transformed.reshape(-1, 3).mean(axis=0)
    b = _Bounds()
    b.floors = tuple(mean - 0.1)
    b.ceils = tuple(mean + 0.1)
    return b


def test_batch_analysis_flags_a_frame_whose_color_is_far_from_the_pool(qapp, monkeypatch):
    """A frame whose color is far from the rest is reported by hash: the two halves of a
    half-frame scan share one path."""
    import negpy.features.exposure.normalization as norm_mod

    monkeypatch.setattr(norm_mod, "analyze_log_exposure_bounds", _bounds_from_pixels)

    # 5 normal frames (flat 0.5 in every channel) + 1 outlier, blue channel only.
    fills = {f"h{i}": (0.5, 0.5, 0.5) for i in range(5)}
    fills["h_outlier"] = (0.5, 0.5, 0.9)
    base = WorkspaceConfig()
    settings = {h: base for h in fills}
    preview = _VaryingPreviewService(fills)
    worker = NormalizationWorker(preview)

    task = NormalizationTask(
        frames=_frames(settings),
        workspace_color_space="sRGB",
    )

    captured: list[tuple] = []
    worker.finished.connect(lambda f, c, o: captured.append((f, c, o)))

    worker.process(task)

    assert len(captured) == 1
    _floors, _ceils, outliers = captured[0]
    assert outliers == ["h_outlier"]


def test_batch_analysis_reports_no_outliers_when_the_roll_is_uniform(qapp, monkeypatch):
    import negpy.features.exposure.normalization as norm_mod

    monkeypatch.setattr(norm_mod, "analyze_log_exposure_bounds", _bounds_from_pixels)

    fills = {f"h{i}": (0.5, 0.5, 0.5) for i in range(6)}
    base = WorkspaceConfig()
    preview = _VaryingPreviewService(fills)
    worker = NormalizationWorker(preview)

    task = NormalizationTask(
        frames=_frames({h: base for h in fills}),
        workspace_color_space="sRGB",
    )

    captured: list[tuple] = []
    worker.finished.connect(lambda f, c, o: captured.append((f, c, o)))

    worker.process(task)

    assert captured[0][2] == []


def test_batch_analysis_measures_each_frame_with_its_own_crosstalk(qapp, monkeypatch):
    import negpy.features.exposure.normalization as norm_mod

    captured: dict[float, object] = {}

    def _spy(transformed, **kwargs):
        captured[float(transformed.reshape(-1, 3)[0, 0])] = kwargs["unmix"]
        return _bounds_from_pixels(transformed)

    monkeypatch.setattr(norm_mod, "analyze_log_exposure_bounds", _spy)

    base = WorkspaceConfig()
    settings = {
        "h_off": replace(base, process=replace(base.process, crosstalk_strength=0.0)),
        "h_full": replace(base, process=replace(base.process, crosstalk_strength=1.0)),
    }
    worker = NormalizationWorker(_VaryingPreviewService({"h_off": (0.25, 0.5, 0.5), "h_full": (0.75, 0.5, 0.5)}))
    worker.process(
        NormalizationTask(
            frames=_frames(settings),
            workspace_color_space="sRGB",
        )
    )

    assert captured[0.25] is None
    expected = norm_mod.effective_crosstalk_matrix(settings["h_full"].process, settings["h_full"].process.process_mode)
    np.testing.assert_allclose(captured[0.75], expected)


def test_batch_analysis_decodes_a_triplet_as_a_composite(qapp):
    """A triplet's bounds must come from the assembled three-band source. Measured on the
    lone red exposure, green and blue hold sensor leak alone, and the roll baseline then
    puts every frame's real G/B above their ceils — a solid red roll."""
    from negpy.features.rgbscan.models import RgbScanConfig

    class _TripletPreviewService(_FakePreviewService):
        def __init__(self) -> None:
            super().__init__()
            self.merged: list[tuple[str, str, str]] = []

        def load_linear_preview_rgb(self, red_path, rgbscan, color_space, **kw):
            self.merged.append((red_path, rgbscan.green_path, rgbscan.blue_path))
            return np.full((8, 8, 3), 0.5, dtype=np.float32), (8, 8), {}

    base = WorkspaceConfig()
    triplet = replace(base, rgbscan=RgbScanConfig(enabled=True, green_path="/g.dng", blue_path="/b.dng"))
    preview = _TripletPreviewService()
    worker = NormalizationWorker(preview)

    worker.process(
        NormalizationTask(
            frames=[NormalizationInput(file_info={"path": "/r.dng", "hash": "h_r", "name": "r"}, config=triplet)],
            workspace_color_space="sRGB",
        )
    )

    assert preview.merged == [("/r.dng", "/g.dng", "/b.dng")]
    assert preview.calls == {}  # never the lone red exposure


def test_batch_analysis_meters_the_flat_fielded_frame(qapp, monkeypatch):
    """The render flat-fields before it meters; Roll Analysis must measure the same pixels."""
    import negpy.features.exposure.normalization as norm_mod
    import negpy.features.flatfield.logic as ff
    from negpy.features.flatfield.models import FlatFieldConfig

    seen: list[np.ndarray] = []

    class _Bounds:
        floors = (0.0, 0.0, 0.0)
        ceils = (1.0, 1.0, 1.0)

    monkeypatch.setattr(norm_mod, "analyze_log_exposure_bounds", lambda transformed, **kw: (seen.append(transformed), _Bounds())[1])
    gain = np.full((8, 8, 3), 2.0, dtype=np.float32)
    ff.set_gain_provider(lambda pid: (gain, "t"))
    try:
        base = WorkspaceConfig()
        cfg = replace(base, flatfield=FlatFieldConfig(apply=True, profile_id="p"), geometry=replace(base.geometry, autocrop_offset=0))
        task = NormalizationTask(
            frames=_frames({"h1": cfg}),
            workspace_color_space="sRGB",
        )
        NormalizationWorker(_FakePreviewService()).process(task)
    finally:
        ff.set_gain_provider(None)

    assert seen and np.allclose(seen[0], 1.0)


def test_background_normalization_runs_concurrently_when_ram_allows(monkeypatch) -> None:
    import threading
    from dataclasses import replace as dc_replace

    import negpy.desktop.workers.render as render_workers

    barrier = threading.Barrier(2, timeout=5)

    class _BarrierPreview(_FakePreviewService):
        def load_linear_preview(self, *args, **kwargs):
            barrier.wait()
            return super().load_linear_preview(*args, **kwargs)

    monkeypatch.setattr(render_workers, "APP_CONFIG", dc_replace(render_workers.APP_CONFIG, max_workers=6))
    monkeypatch.setattr(render_workers, "available_system_memory_bytes", lambda: 4 * 1024 * 1024 * 1024)
    finished: list = []
    worker = NormalizationWorker(_BarrierPreview())
    worker.finished.connect(lambda *a: finished.append(a))
    base = WorkspaceConfig()
    task = NormalizationTask(
        frames=_frames({"h1": base, "h2": base}),
        workspace_color_space="sRGB",
        background=True,
    )
    worker.process(task)
    assert len(finished) == 1


def test_background_normalization_peeks_warm_cache_and_avoids_navigation_lru_churn(monkeypatch) -> None:
    import negpy.desktop.workers.render as render_workers

    monkeypatch.setattr(render_workers, "available_system_memory_bytes", lambda: None)

    class _PeekAndDecodeService(_FakePreviewService):
        def __init__(self) -> None:
            super().__init__()
            self.peeked: list[str] = []
            self.decoded_hashes: list = []

        def peek_linear_preview(self, path, color_space, *, file_hash=None, **_kwargs):
            self.peeked.append(file_hash)
            if file_hash == "h_warm":
                return np.full((8, 8, 3), 0.5, dtype=np.float32), (8, 8), {}
            return None

        def load_linear_preview(self, path, color_space, use_camera_wb, full_resolution, file_hash, *args, **kwargs):
            self.decoded_hashes.append((path, file_hash))
            return super().load_linear_preview(path, color_space, use_camera_wb, full_resolution, file_hash, *args, **kwargs)

    svc = _PeekAndDecodeService()
    worker = NormalizationWorker(svc)
    base = WorkspaceConfig()
    task = NormalizationTask(
        frames=_frames({"h_warm": base, "h_cold": base}),
        workspace_color_space="sRGB",
        background=True,
    )
    worker.process(task)
    assert set(svc.peeked) == {"h_warm", "h_cold"}
    assert svc.decoded_hashes == [("/h_cold.dng", None)]
