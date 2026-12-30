from dataclasses import replace

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.process.models import ProcessMode
from negpy.services.rendering import base_read
from negpy.services.rendering.image_processor import ImageProcessor


@pytest.fixture
def counted(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(base_read, "measure_base_log", lambda image: calls.append(1) or (float(image.mean()), 0.0, 0.0))
    return calls


def _img(v: float) -> np.ndarray:
    return np.full((8, 8, 3), v, dtype=np.float32)


def test_base_log_for_measures_once_per_key(counted):
    first = base_read.base_log_for("a", _img(0.5))
    assert base_read.base_log_for("a", _img(0.9)) == first
    base_read.base_log_for("b", _img(0.5))
    assert len(counted) == 2


def test_base_log_for_evicts_the_oldest_past_its_capacity(counted):
    for i in range(base_read.CAPACITY + 1):
        base_read.base_log_for(i, _img(0.5))
    base_read.base_log_for(base_read.CAPACITY, _img(0.5))
    assert len(counted) == base_read.CAPACITY + 1
    base_read.base_log_for(0, _img(0.5))
    assert len(counted) == base_read.CAPACITY + 2


def test_a_source_with_no_base_is_cached_too(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(base_read, "measure_base_log", lambda image: calls.append(1) or None)
    assert base_read.base_log_for("none", _img(0.5)) is None
    assert base_read.base_log_for("none", _img(0.5)) is None
    assert base_read.cached_base_log("none") is None
    assert calls == [1]


def test_a_lookup_never_measures(counted):
    assert base_read.cached_base_log("missing") is base_read.NOT_READ
    assert base_read.cached_base_log(None) is base_read.NOT_READ
    assert counted == []


def test_no_key_measures_without_caching(counted):
    base_read.base_log_for(None, _img(0.5))
    base_read.base_log_for(None, _img(0.5))
    assert len(counted) == 2


def test_a_prefetched_read_serves_the_render(counted):
    from negpy.services.rendering.image_processor import read_source_base

    img = np.random.default_rng(1).random((90, 60, 3), dtype=np.float32) * 0.5 + 0.2
    cfg = WorkspaceConfig()
    read_source_base(img, cfg, "frame")
    ImageProcessor(use_gpu=False).run_pipeline(img, cfg, "frame", render_size_ref=90, prefer_gpu=False, readback_metrics=True)
    assert counted == [1]


def test_a_render_without_readback_never_measures(counted):
    img = np.random.default_rng(1).random((90, 60, 3), dtype=np.float32)
    ImageProcessor(use_gpu=False).run_pipeline(
        img, WorkspaceConfig(), "quiet", render_size_ref=90, prefer_gpu=False, readback_metrics=False
    )
    assert counted == []


def test_a_linear_raw_or_demosaic_toggle_reads_the_base_again(counted):
    img = np.random.default_rng(1).random((90, 60, 3), dtype=np.float32)
    cfg = WorkspaceConfig()
    proc = ImageProcessor(use_gpu=False)
    run = lambda c: proc.run_pipeline(img, c, "frame", render_size_ref=90, prefer_gpu=False, readback_metrics=True)  # noqa: E731
    run(cfg)
    run(replace(cfg, process=replace(cfg.process, linear_raw=not cfg.process.linear_raw)))
    run(replace(cfg, process=replace(cfg.process, demosaic_preview="DCB" if cfg.process.demosaic_preview != "DCB" else "AHD")))
    assert counted == [1, 1, 1]


def test_a_render_without_stage_caching_never_reads(counted):
    img = np.random.default_rng(1).random((90, 60, 3), dtype=np.float32)
    ImageProcessor(use_gpu=False).run_pipeline(
        img, WorkspaceConfig(), "export", render_size_ref=90, prefer_gpu=False, readback_metrics=True, cache_stages=False
    )
    assert counted == []


def test_a_gpu_drag_with_no_read_leaves_the_base_density_out():
    from negpy.infrastructure.gpu.device import GPUDevice

    if not GPUDevice.get().is_available:
        pytest.skip("GPU not available")
    from negpy.services.rendering.gpu_engine import GPUEngine

    img = np.random.default_rng(1).random((90, 60, 3), dtype=np.float32)
    engine = GPUEngine()
    try:
        _tex, drag = engine.process_to_texture(
            img, WorkspaceConfig(), scale_factor=1.0, apply_layout=False, readback_metrics=False, source_hash="d", analysis_source_hash="d"
        )
    finally:
        engine.destroy_all()
    assert "film_base_density" not in drag


def _render(processor, photo: np.ndarray, **options) -> dict:
    config = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, process_mode=ProcessMode.C41))
    return processor.run_pipeline(photo, config, "photo", render_size_ref=64, prefer_gpu=False, **options)[1]


@pytest.fixture
def processor():
    processor = ImageProcessor(use_gpu=False)
    yield processor
    processor.destroy_all()


def test_a_drag_of_the_smaller_copy_reads_the_base_of_the_photo(counted, processor):
    photo, copy = np.full((48, 64, 3), 0.5, np.float32), np.full((24, 32, 3), 0.4, np.float32)
    read = _render(processor, photo)["source_base_log"]
    drag = _render(processor, copy, interactive_scopes=frozenset())
    assert drag["source_base_log"] == read
    assert len(counted) == 1


def test_a_drag_before_the_sharp_picture_reads_its_own_copy(counted, processor):
    copy = np.full((24, 32, 3), 0.4, np.float32)
    drag = _render(processor, copy, interactive_scopes=frozenset())
    assert drag["source_base_log"] == pytest.approx((0.4, 0.0, 0.0))


def test_a_settled_render_reads_the_base_at_its_own_size(counted, processor):
    photo, smaller = np.full((48, 64, 3), 0.5, np.float32), np.full((24, 32, 3), 0.4, np.float32)
    _render(processor, photo)
    assert _render(processor, smaller)["source_base_log"] == pytest.approx((0.4, 0.0, 0.0))


def test_the_base_of_another_source_or_decode_is_not_borrowed(counted):
    key = ("photo", (48, 64, 3), "linear", 1)
    base_read.base_log_for(key, _img(0.5))
    base_read.base_log_for("photo", _img(0.9))
    assert base_read.base_log_at_other_size(("photo", (24, 32, 3), "linear", 1)) == pytest.approx((0.5, 0.0, 0.0))
    assert base_read.base_log_at_other_size(("other", (24, 32, 3), "linear", 1)) is base_read.NOT_READ
    assert base_read.base_log_at_other_size(("photo", (24, 32, 3), "camera", 1)) is base_read.NOT_READ
