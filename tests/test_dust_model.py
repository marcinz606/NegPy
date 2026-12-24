"""AI dust detection with a fake model: no test runs inference or touches the network."""

import threading
from dataclasses import replace

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.process.models import ProcessMode
from negpy.features.retouch.logic import ai_dust_score, hair_bake_token, luma_bake_token
from negpy.features.retouch.models import DUST_AI, RetouchConfig
from negpy.features.stitch.models import StitchConfig
from negpy.services.assets import dust_model
from negpy.services.rendering import image_processor as ip
from negpy.services.rendering.image_processor import ImageProcessor

AI = replace(WorkspaceConfig(), retouch=RetouchConfig(dust_remove=True, dust_detector=DUST_AI))
SPECK = np.s_[400:405, 700:705]


@pytest.fixture(autouse=True)
def _sandbox_cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(dust_model.APP_CONFIG, "cache_dir", str(tmp_path))


@pytest.fixture
def model(monkeypatch):
    """A model that calls every dark pixel dust; the list counts its frames."""
    runs = []

    def infer():
        runs.append(1)
        return lambda tile: (tile[0].min(axis=0) < 0.2).astype(np.float32)

    monkeypatch.setattr(dust_model, "_infer", infer)
    monkeypatch.setattr(dust_model, "model_ready", lambda: True)
    return runs


def _scan(h=800, w=1200) -> np.ndarray:
    img = np.random.default_rng(3).normal(0.0, 0.005, (h, w, 3)).astype(np.float32)
    img += np.linspace(0.3, 0.8, w, dtype=np.float32)[None, :, None]
    img[SPECK] = 0.05
    return img


def _processor(monkeypatch, scan: np.ndarray) -> ImageProcessor:
    service = ImageProcessor(use_gpu=False)
    monkeypatch.setattr(service, "_load_source_f32", lambda *a, **k: (scan, None, "Adobe RGB"))
    return service


def _exporting(service: ImageProcessor) -> list:
    searched: list = []
    service.on_dust_search = searched.append
    return searched


def _split(half: int) -> tuple:
    return (half, 0.5, None, 0.0, "x")


@pytest.mark.parametrize("shape", [(512, 512), (1301, 977), (300, 700), (40, 45)])
def test_tiling_gives_back_what_an_identity_model_returns(shape):
    plane = np.random.default_rng(1).random(shape, dtype=np.float32)
    rgb = np.repeat(plane[:, :, None], 3, axis=2)

    out = dust_model.run_tiled(rgb, lambda tile: tile[0, 0])

    np.testing.assert_allclose(out, plane, atol=1e-6)


def test_a_stopped_search_raises_before_the_next_tile():
    tiles = []

    with pytest.raises(dust_model.DustSearchCancelled):
        dust_model.run_tiled(
            np.zeros((900, 900, 3), np.float32),
            lambda t: tiles.append(1) or np.zeros((512, 512), np.float32),
            is_cancelled=lambda: bool(tiles),
        )

    assert len(tiles) == 1


def test_a_dark_scan_is_lifted_and_a_bw_one_is_gray():
    scan = np.full((64, 64, 3), (0.1, 0.05, 0.02), np.float32)

    lifted = dust_model._model_input(scan, mono=False)
    gray = dust_model._model_input(scan, mono=True)

    assert lifted.max() == pytest.approx(0.8)  # 8x is the ceiling
    assert np.ptp(gray, axis=2).max() == 0


def test_forks_share_a_result_and_other_frames_do_not():
    key = dust_model.dust_map_key("abc", (), AI)

    assert dust_model.dust_map_key("abc#roll:r1", (), AI) == key
    assert dust_model.dust_map_key("abc", (), replace(AI, retouch=replace(AI.retouch, dust_ai_threshold=0.9))) == key
    others = {
        dust_model.dust_map_key("abd", (), AI),
        dust_model.dust_map_key("abc#1", (_split(1),), AI),
        dust_model.dust_map_key("abc#2", (_split(2),), AI),
        dust_model.dust_map_key("abc", (), replace(AI, process=replace(AI.process, process_mode=ProcessMode.BW))),
        dust_model.dust_map_key("abc", (), replace(AI, stitch=StitchConfig(stitch_enabled=True, stitch_paths=("b.tif",)))),
        dust_model.dust_map_key("abc", (), replace(AI, geometry=replace(AI.geometry, lens_distortion_from_metadata=True))),
    }
    assert key not in others and len(others) == 6


def test_a_diptych_reads_the_result_of_its_split_halves():
    crop = (0.1, 0.1, 0.9, 0.9)
    alone = dust_model.dust_map_key("abc#2", ((2, 0.4, crop, 0.01, "x"),), AI)

    assert dust_model.dust_map_key("abc#2", ((0, 0.4, crop, 0.01, "x"), (2, 0.4, None, 0.01, "x")), AI) == alone


def test_an_unreadable_result_reads_as_none_and_is_searched_again(tmp_path):
    found = (np.zeros((4, 4), np.uint8), np.zeros((4, 4), np.uint8))
    dust_model.store_map("k", found)
    with open(dust_model._map_path("k"), "wb") as fh:
        fh.write(b"not a zip")

    assert dust_model.load_map("k") is None
    assert not dust_model.has_map("k")

    dust_model.store_map("k", found)
    assert dust_model.load_map("k") is not None


def test_a_composite_with_a_missing_part_never_reads_the_plain_frame():
    broken = replace(AI, stitch=StitchConfig(stitch_enabled=True, stitch_paths=("/nowhere/b.tif",)))

    assert dust_model.dust_map_key("abc#stitch", (), broken) != dust_model.dust_map_key("abc", (), AI)


def _marks(*marks) -> tuple:
    confidence, contrast = np.zeros((400, 600), np.uint8), np.zeros((400, 600), np.uint8)
    for x, conf, sigma in marks:
        confidence[200:206, x : x + 6] = round(conf * 255)
        contrast[202:204, x + 2 : x + 4] = round(sigma * 20)
    return confidence, contrast


def test_a_mark_needs_confidence_and_contrast_over_the_grain():
    dust_map = _marks((100, 0.9, 9.0), (200, 0.4, 9.0), (300, 0.9, 1.0))

    score, hairs, marks = ai_dust_score(dust_map, 0.5, (400, 600))

    assert marks == 1 and hairs is None
    assert score[203, 103] < 0.1 and score[203, 203] == 1.0 and score[203, 303] == 1.0


def test_a_higher_threshold_keeps_fewer_marks():
    dust_map = _marks((100, 0.9, 9.0), (200, 0.4, 9.0), (300, 0.6, 9.0))

    assert [ai_dust_score(dust_map, t, (400, 600))[2] for t in (0.3, 0.5, 0.8)] == [3, 2, 1]


def test_a_smaller_plane_keeps_the_same_marks():
    dust_map = _marks((100, 0.9, 9.0), (300, 0.9, 9.0), (400, 0.9, 1.0))

    score, _, marks = ai_dust_score(dust_map, 0.5, (200, 300))

    assert marks == 2 and score.shape == (200, 300)
    assert score[101, 51] < 0.1 and score[101, 151] < 0.1 and score[101, 201] == 1.0


def test_a_long_thin_mark_is_a_hair():
    confidence, contrast = np.zeros((400, 600), np.uint8), np.zeros((400, 600), np.uint8)
    confidence[200:203, 100:300] = 230
    contrast[200:203, 100:300] = 200

    score, hairs, marks = ai_dust_score((confidence, contrast), 0.5, (400, 600))

    assert marks == 1 and score is None and hairs[201, 200] == 1


def test_a_threshold_or_detector_change_makes_a_new_bake():
    ret = AI.retouch
    for token in (luma_bake_token, hair_bake_token):
        assert token(ret) != token(replace(ret, dust_ai_threshold=0.6))
        assert token(ret) != token(replace(ret, dust_detector="standard"))
        assert token(ret) == token(replace(ret, dust_threshold=0.2)), "a Standard control does nothing here"


def test_a_frame_without_a_search_is_not_repaired_and_starts_none(model):
    scan = _scan()

    _, metrics = ImageProcessor(use_gpu=False).run_pipeline(scan, AI, "abc", 1200.0, prefer_gpu=False)

    assert model == []
    assert metrics["detected_dust_mask"] is None and metrics["ai_dust_marks"] is None


def test_a_render_reads_the_stored_search(model):
    scan = _scan()
    dust_model.store_map(dust_model.dust_map_key("abc", (), AI), dust_model.find_dust(*ip.dust_planes(scan), mono=False))
    model.clear()
    service = ImageProcessor(use_gpu=False)

    before = WorkspaceConfig()
    plain, _ = service.run_pipeline(scan, before, "abc", 1200.0, prefer_gpu=False)
    repaired, metrics = service.run_pipeline(scan, AI, "abc", 1200.0, prefer_gpu=False)

    assert model == [], "a render never runs the model"
    assert metrics["ai_dust_marks"] == 1
    assert metrics["detected_dust_mask"][402, 702]
    assert np.abs(repaired[402, 702] - plain[402, 702]).max() > 0.1


def test_a_search_that_ends_renders_the_open_frame_anew(model):
    scan = _scan()
    service = ImageProcessor(use_gpu=False)
    before, _ = service.run_pipeline(scan, AI, "abc", 1200.0, prefer_gpu=False)

    dust_model.store_map(dust_model.dust_map_key("abc", (), AI), dust_model.find_dust(*ip.dust_planes(scan), mono=False))
    after, _ = service.run_pipeline(scan, AI, "abc", 1200.0, prefer_gpu=False)

    assert np.abs(after[402, 702] - before[402, 702]).max() > 0.1


def test_an_exclusion_releases_an_ai_mark(model):
    scan = _scan()
    dust_model.store_map(dust_model.dust_map_key("abc", (), AI), dust_model.find_dust(*ip.dust_planes(scan), mono=False))
    kept = replace(AI, retouch=replace(AI.retouch, dust_exclusion_strokes=[([[702 / 1199, 402 / 799]], 40.0)]))

    _, metrics = ImageProcessor(use_gpu=False).run_pipeline(scan, kept, "abc", 1200.0, prefer_gpu=False)

    assert metrics["detected_dust_mask"] is None


def test_an_export_searches_a_frame_once_and_keeps_the_result(model, monkeypatch):
    service = _processor(monkeypatch, _scan())
    searched = _exporting(service)

    first, _, _ = service._prepare_export_source("a.tif", AI, "abc")
    second, _, _ = service._prepare_export_source("a.tif", AI, "abc")

    assert searched == ["a.tif"] and len(model) == 1
    assert first[402, 702].min() > 0.3, "the speck is repaired"
    np.testing.assert_array_equal(first, second)


def test_only_an_export_searches(model, monkeypatch):
    service = _processor(monkeypatch, _scan())

    out, _, _ = service._prepare_export_source("a.tif", AI, "abc")

    assert model == []
    assert out[402, 702].max() < 0.1


def test_an_export_without_the_model_goes_on_and_is_counted(monkeypatch):
    service = _processor(monkeypatch, _scan())
    searched = _exporting(service)

    out, _, _ = service._prepare_export_source("a.tif", AI, "abc")

    assert out[402, 702].max() < 0.1
    assert searched == [] and service.dust_search_skipped == {("a.tif", 0)}


def test_a_stopped_export_search_reports_no_error(model, monkeypatch):
    service = _processor(monkeypatch, _scan())
    _exporting(service)
    service.dust_search_cancelled = lambda: True

    assert service.render_export("a.tif", AI, AI.export, "abc", prefer_gpu=False) == (None, "")


def test_the_worker_stores_what_it_finds_and_a_stopped_one_does_not(model, monkeypatch):
    from negpy.desktop.workers.dust_search import DustSearchTask, DustSearchWorker

    worker = DustSearchWorker()
    monkeypatch.setattr(worker._processor, "_load_source_f32", lambda *a, **k: (_scan(), None, "Adobe RGB"))
    finished: list = []
    worker.finished.connect(finished.append)
    stopped = threading.Event()
    stopped.set()

    worker.run(DustSearchTask(key="stopped", file_path="a.tif", config=AI, stop=stopped))
    task = DustSearchTask(key="done", file_path="a.tif", config=AI)
    worker.run(task)

    assert finished == [task]
    assert dust_model.has_map("done") and not dust_model.has_map("stopped")
