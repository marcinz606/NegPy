"""Batch-export pipelining: the finisher thread encodes and writes the previous
render while the next file renders, and the prefetcher prepares the next source
into the ImageProcessor handoff slot."""

import threading
from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np
import tifffile

from negpy.desktop.workers.export import ExportTask, ExportWorker
from negpy.domain.models import ExportFormat, ExportPresetOutputMode, WorkspaceConfig, preset_from_export_config
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG


def _preset(tmp_path, **overrides):
    preset = preset_from_export_config(DEFAULT_WORKSPACE_CONFIG.export)
    return replace(preset, output_mode=ExportPresetOutputMode.ABSOLUTE, output_path=str(tmp_path), **overrides)


def _task(tmp_path, name: str, preset=None, **kwargs) -> ExportTask:
    return ExportTask(
        file_info={"name": name, "path": str(tmp_path / name), "hash": name},
        params=DEFAULT_WORKSPACE_CONFIG,
        export_settings=preset if preset is not None else _preset(tmp_path),
        **kwargs,
    )


def _worker(render=(np.zeros((4, 4, 3), np.float32), "sRGB"), encode=(b"JPGDATA", "jpg")):
    worker = ExportWorker()
    proc = MagicMock()
    proc.render_export.return_value = render
    proc.encode_export.return_value = encode
    worker._processor = proc
    return worker, proc


def test_finisher_writes_rendered_file_before_finished(tmp_path) -> None:
    worker, proc = _worker()
    written_at_finish: list[list] = []
    worker.finished.connect(lambda: written_at_finish.append(list(tmp_path.glob("*.jpg"))))

    worker.run_batch([_task(tmp_path, "a.cr2")])

    assert len(written_at_finish) == 1
    assert len(written_at_finish[0]) == 1
    assert written_at_finish[0][0].read_bytes() == b"JPGDATA"


def test_encode_runs_off_the_render_thread(tmp_path) -> None:
    worker, proc = _worker()
    idents: list[int] = []
    proc.encode_export.side_effect = lambda *a, **k: (idents.append(threading.get_ident()), (b"X", "jpg"))[1]

    worker.run_batch([_task(tmp_path, "a.cr2")])

    assert idents and idents[0] != threading.get_ident()


def test_encode_error_surfaces_and_batch_continues(tmp_path) -> None:
    worker, proc = _worker(encode=(None, "encode boom"))
    errors: list[str] = []
    finished: list[bool] = []
    worker.error.connect(errors.append)
    worker.finished.connect(lambda: finished.append(True))

    worker.run_batch([_task(tmp_path, "a.cr2"), _task(tmp_path, "b.cr2")])

    assert errors == ["encode boom", "encode boom"]
    assert finished == [True]
    assert list(tmp_path.glob("*.jpg")) == []


def test_cancel_still_writes_the_rendered_file(tmp_path) -> None:
    worker, proc = _worker()

    def _render(*_a, **_k):
        worker.cancel()
        return (np.zeros((4, 4, 3), np.float32), "sRGB")

    proc.render_export.side_effect = _render
    cancelled: list[bool] = []
    worker.cancelled.connect(lambda: cancelled.append(True))

    worker.run_batch([_task(tmp_path, "a.cr2"), _task(tmp_path, "b.cr2")])

    assert cancelled == [True]
    assert proc.render_export.call_count == 1
    assert len(list(tmp_path.glob("*.jpg"))) == 1


def test_prefetch_skips_a_diptych_next_task(tmp_path) -> None:
    worker, proc = _worker(render=(None, "render failed"))
    cfg = DEFAULT_WORKSPACE_CONFIG
    diptych = _task(tmp_path, "b.cr2", diptych=(cfg, cfg))

    worker.run_batch([_task(tmp_path, "a.cr2"), diptych])

    proc.prefetch_export_source.assert_not_called()


def _real_processor_and_source(tmp_path):
    from negpy.services.rendering.image_processor import ImageProcessor

    arr = (np.random.default_rng(0).random((64, 96, 3)) * 40000 + 8000).astype(np.uint16)
    path = tmp_path / "s.tif"
    tifffile.imwrite(path, arr, photometric="rgb")
    return ImageProcessor(), str(path)


def test_prefetch_fills_slot_and_prepare_serves_from_it(tmp_path) -> None:
    proc, path = _real_processor_and_source(tmp_path)
    cfg = WorkspaceConfig()

    proc.prefetch_export_source(path, cfg, "hash1")
    assert proc._prepare_slot is not None

    calls: list[int] = []
    orig = proc._prepare_export_source_locked
    proc._prepare_export_source_locked = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]

    buf, _cs, _token = proc._prepare_export_source(path, cfg, "hash1")
    assert calls == []
    assert buf is proc._prepare_slot[1][0]

    # A different source hash misses the slot and computes the same pixels.
    buf2, _cs2, _token2 = proc._prepare_export_source(path, cfg, "hash2")
    assert calls == [1]
    assert np.array_equal(buf, buf2)

    proc.release_source_cache()
    assert proc._prepare_slot is None


def test_prefetch_failure_is_swallowed(tmp_path) -> None:
    from negpy.services.rendering.image_processor import ImageProcessor

    proc = ImageProcessor()
    proc.prefetch_export_source(str(tmp_path / "missing.tif"), WorkspaceConfig(), "h")
    assert proc._prepare_slot is None


def test_empty_batch_finishes_cleanly() -> None:
    worker, proc = _worker()
    finished: list[bool] = []
    errors: list[str] = []
    cancelled: list[bool] = []
    worker.finished.connect(lambda: finished.append(True))
    worker.error.connect(errors.append)
    worker.cancelled.connect(lambda: cancelled.append(True))

    worker.run_batch([])

    assert finished == [True]
    assert errors == []
    assert cancelled == []


def test_progress_emitted_per_task_in_order(tmp_path) -> None:
    worker, proc = _worker(render=(None, "skip"))
    seen: list[tuple] = []
    worker.progress.connect(lambda c, t, n: seen.append((c, t, n)))

    worker.run_batch([_task(tmp_path, "a.cr2"), _task(tmp_path, "b.cr2")])

    assert seen == [(1, 2, "a"), (2, 2, "b")]


def test_render_error_skips_file_but_batch_continues(tmp_path) -> None:
    worker, proc = _worker()
    proc.render_export.side_effect = [(None, "render boom"), (np.zeros((4, 4, 3), np.float32), "sRGB")]
    errors: list[str] = []
    finished: list[bool] = []
    worker.error.connect(errors.append)
    worker.finished.connect(lambda: finished.append(True))

    worker.run_batch([_task(tmp_path, "a.cr2"), _task(tmp_path, "b.cr2")])

    assert errors == ["render boom"]
    assert finished == [True]
    assert len(list(tmp_path.glob("*.jpg"))) == 1


def test_write_error_surfaces_and_batch_continues(tmp_path, monkeypatch) -> None:
    import negpy.desktop.workers.export as export_mod

    worker, proc = _worker()

    def _boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(export_mod.os, "replace", _boom)
    errors: list[str] = []
    finished: list[bool] = []
    worker.error.connect(errors.append)
    worker.finished.connect(lambda: finished.append(True))

    worker.run_batch([_task(tmp_path, "a.cr2"), _task(tmp_path, "b.cr2")])

    assert errors == ["disk full", "disk full"]
    assert finished == [True]
    assert list(tmp_path.glob("*.jpg")) == []
    assert list(tmp_path.glob("*.part")) == []  # tmp file cleaned up on failure


def test_an_exception_fails_one_file_and_the_batch_finishes(tmp_path) -> None:
    worker, proc = _worker()
    proc.render_export.side_effect = [RuntimeError("kaboom"), (np.zeros((4, 4, 3), np.float32), "sRGB")]
    errors: list[str] = []
    finished: list[bool] = []
    worker.error.connect(errors.append)
    worker.finished.connect(lambda: finished.append(True))

    worker.run_batch([_task(tmp_path, "a.cr2"), _task(tmp_path, "b.cr2")])

    assert errors == ["Export failed for a.cr2: kaboom"]
    assert finished == [True]
    assert len(list(tmp_path.glob("*.jpg"))) == 1


def test_an_exception_in_the_finisher_fails_one_file_and_the_batch_finishes(tmp_path) -> None:
    worker, proc = _worker()
    proc.encode_export.side_effect = [RuntimeError("disk gone"), (b"JPG", "jpg")]
    errors: list[str] = []
    finished: list[bool] = []
    worker.error.connect(errors.append)
    worker.finished.connect(lambda: finished.append(True))

    worker.run_batch([_task(tmp_path, "a.cr2"), _task(tmp_path, "b.cr2")])

    assert errors == ["disk gone"]
    assert finished == [True]


def test_free_text_exposure_with_a_decimal_denominator_parses() -> None:
    import piexif

    from negpy.features.metadata.writer import _parse_exposure_str

    assert _parse_exposure_str("1/2.5s f/8")[piexif.ExifIFD.ExposureTime] == (2, 5)
    assert _parse_exposure_str("1/125s")[piexif.ExifIFD.ExposureTime] == (1, 125)
    assert piexif.ExifIFD.ExposureTime not in _parse_exposure_str("1/0s")


def test_no_overwrite_numbers_a_conflicting_target(tmp_path) -> None:
    worker, _ = _worker()
    task = _task(tmp_path, "a.cr2")  # overwrite defaults to False

    worker.run_batch([task])
    worker.run_batch([task])

    files = sorted(p.name for p in tmp_path.glob("*.jpg"))
    assert len(files) == 2
    assert any("_2" in n for n in files)


def test_overwrite_replaces_the_existing_target(tmp_path) -> None:
    preset = _preset(tmp_path, overwrite=True)
    worker, _ = _worker()
    task = _task(tmp_path, "a.cr2", preset=preset)

    worker.run_batch([task])
    worker.run_batch([task])

    assert len(list(tmp_path.glob("*.jpg"))) == 1


def test_metadata_embeds_on_the_finisher_thread(tmp_path, monkeypatch) -> None:
    from negpy.features.metadata.models import MetadataConfig

    embed = MagicMock(return_value=b"WITHMETA")
    monkeypatch.setattr("negpy.desktop.workers.export.embed_metadata", embed)
    worker, proc = _worker()
    task = _task(tmp_path, "a.cr2", metadata_config=MetadataConfig(film="Portra 400"))

    worker.run_batch([task])

    embed.assert_called_once()
    assert embed.call_args.args[0] == b"JPGDATA"
    assert list(tmp_path.glob("*.jpg"))[0].read_bytes() == b"WITHMETA"


def test_protect_original_metadata_uses_preserve(tmp_path, monkeypatch) -> None:
    from negpy.features.metadata.models import MetadataConfig

    preserve = MagicMock(return_value=b"PRESERVED")
    embed = MagicMock()
    monkeypatch.setattr("negpy.desktop.workers.export.preserve_source_metadata", preserve)
    monkeypatch.setattr("negpy.desktop.workers.export.embed_metadata", embed)
    worker, proc = _worker()
    task = _task(tmp_path, "a.cr2", metadata_config=MetadataConfig(protect_original_metadata=True))

    worker.run_batch([task])

    preserve.assert_called_once()
    embed.assert_not_called()
    assert list(tmp_path.glob("*.jpg"))[0].read_bytes() == b"PRESERVED"


def test_tiff_metadata_goes_through_the_embed_plan(tmp_path, monkeypatch) -> None:
    from negpy.features.metadata.models import MetadataConfig

    plan = (b"exif", b"xmp", False)
    monkeypatch.setattr("negpy.desktop.workers.export.export_embed_plan", MagicMock(return_value=plan))
    embed = MagicMock()
    monkeypatch.setattr("negpy.desktop.workers.export.embed_metadata", embed)
    worker, proc = _worker(encode=(b"TIFFDATA", "tiff"))
    preset = _preset(tmp_path, export_fmt=ExportFormat.TIFF)
    task = _task(tmp_path, "a.cr2", preset=preset, metadata_config=MetadataConfig())

    worker.run_batch([task])

    assert proc.encode_export.call_args.kwargs["embed_plan"] == plan
    embed.assert_not_called()
    assert list(tmp_path.glob("*.tiff"))[0].read_bytes() == b"TIFFDATA"


def test_completed_batch_never_emits_cancelled(tmp_path) -> None:
    worker, _ = _worker()
    cancelled: list[bool] = []
    worker.cancelled.connect(lambda: cancelled.append(True))

    worker.run_batch([_task(tmp_path, "a.cr2")])

    assert cancelled == []


def test_slot_key_discriminates_every_field(tmp_path) -> None:
    proc, path = _real_processor_and_source(tmp_path)
    cfg = WorkspaceConfig()

    calls: list[int] = []
    orig = proc._prepare_export_source_locked
    proc._prepare_export_source_locked = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]

    proc.prefetch_export_source(path, cfg, "base")
    assert len(calls) == 1

    other_cfg = replace(cfg, retouch=replace(cfg.retouch, dust_threshold=cfg.retouch.dust_threshold + 0.1))
    misses = [
        (path, cfg, "other-hash", {}),
        (path, other_cfg, "base", {}),
        (path, cfg, "base", {"half": 1}),
        (path, cfg, "base", {"half": 1, "split_x": 0.4}),
        (path, cfg, "base", {"gutter_thickness": 0.1}),
    ]
    for n, (p, c, h, kw) in enumerate(misses, start=2):
        proc._prepare_export_source(p, c, h, **kw)
        assert len(calls) == n, f"variation {kw or h} must miss the slot"

    proc._prepare_export_source(path, cfg, "base")
    assert len(calls) == len(misses) + 1  # exact key still served from the slot


def test_prepare_miss_keeps_the_slot(tmp_path) -> None:
    proc, path = _real_processor_and_source(tmp_path)
    cfg = WorkspaceConfig()

    proc.prefetch_export_source(path, cfg, "keep")
    slot = proc._prepare_slot
    proc._prepare_export_source(path, cfg, "miss")
    assert proc._prepare_slot is slot


def test_prefetch_same_key_twice_computes_once(tmp_path) -> None:
    proc, path = _real_processor_and_source(tmp_path)
    cfg = WorkspaceConfig()

    calls: list[int] = []
    orig = proc._prepare_export_source_locked
    proc._prepare_export_source_locked = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]

    proc.prefetch_export_source(path, cfg, "twice")
    proc.prefetch_export_source(path, cfg, "twice")
    assert calls == [1]


def test_render_export_uses_the_prefetched_source(tmp_path) -> None:
    proc, path = _real_processor_and_source(tmp_path)
    proc.engine_gpu = None
    cfg = WorkspaceConfig()

    proc.prefetch_export_source(path, cfg, "hx")
    calls: list[int] = []
    orig = proc._prepare_export_source_locked
    proc._prepare_export_source_locked = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]

    buf, cs = proc.render_export(path, cfg, cfg.export, "hx")

    assert calls == []
    assert isinstance(buf, np.ndarray)
    assert cs


def test_process_export_equals_render_plus_encode(tmp_path) -> None:
    proc, path = _real_processor_and_source(tmp_path)
    proc.engine_gpu = None
    cfg = WorkspaceConfig()

    bits1, fmt1 = proc.process_export(path, cfg, cfg.export, "pe")
    buf, cs = proc.render_export(path, cfg, cfg.export, "pe")
    bits2, fmt2 = proc.encode_export(buf, cfg.export, cs)

    assert bits1 == bits2
    assert fmt1 == fmt2 == "jpg"


def test_render_export_error_returns_none_and_message(tmp_path) -> None:
    from negpy.services.rendering.image_processor import ImageProcessor

    proc = ImageProcessor()
    bits, msg = proc.render_export(str(tmp_path / "missing.tif"), WorkspaceConfig(), WorkspaceConfig().export, "h")
    assert bits is None
    assert msg


def test_encode_export_error_returns_none_and_message() -> None:
    from negpy.services.rendering.image_processor import ImageProcessor

    proc = ImageProcessor.__new__(ImageProcessor)  # encode path touches no state
    cfg = WorkspaceConfig()
    # JXL cannot encode the working space; the raised ValueError must come back as (None, msg).
    export = replace(cfg.export, export_fmt=ExportFormat.JXL, export_color_space="No Such Space")
    bits, msg = proc.encode_export(np.zeros((4, 4, 3), np.float32), export, "No Such Space")
    assert bits is None
    assert "JPEG XL" in msg


def test_concurrent_prefetch_and_prepare_agree(tmp_path) -> None:
    proc, path = _real_processor_and_source(tmp_path)
    cfg = WorkspaceConfig()

    ref, _cs, _tok = proc._prepare_export_source(path, cfg, "cA")

    t = threading.Thread(target=proc.prefetch_export_source, args=(path, cfg, "cB"))
    t.start()
    got, _cs2, _tok2 = proc._prepare_export_source(path, cfg, "cC")
    t.join()

    assert np.array_equal(ref, got)
    assert proc._prepare_slot is not None
    assert np.array_equal(ref, proc._prepare_slot[1][0])


def test_a_frame_never_opened_exports_with_its_source_exif(tmp_path, monkeypatch) -> None:
    from negpy.desktop.workers import export as export_mod
    from negpy.features.metadata.models import MetadataConfig

    exif = {"0th": {271: b"Nikon"}}
    monkeypatch.setattr(export_mod, "read_exif_from_file", lambda path: exif)
    seen: list = []
    monkeypatch.setattr(export_mod, "embed_metadata", lambda bits, cfg, source_exif, **k: (seen.append(source_exif), bits)[1])
    worker, _ = _worker()

    worker.run_batch([_task(tmp_path, "a.cr2", metadata_config=MetadataConfig())])

    assert seen == [exif]


def test_overwrite_never_replaces_another_frame_of_the_same_batch(tmp_path) -> None:
    """A RAW+JPEG pair names to one stem; Overwrite must not let the JPEG replace the RAW's export."""
    worker, proc = _worker()
    proc.encode_export.side_effect = [(b"FIRST", "jpg"), (b"SECOND", "jpg")]
    preset = _preset(tmp_path, overwrite=True)
    src = tmp_path / "src"
    src.mkdir()

    worker.run_batch([_task(src, "DSC_0001.NEF", preset), _task(src, "DSC_0001.JPG", preset)])

    assert sorted(p.read_bytes() for p in tmp_path.glob("*.jpg")) == [b"FIRST", b"SECOND"]


def test_encode_slots_follow_known_ram_above_the_reserve() -> None:
    from negpy.desktop.workers import export as export_worker

    gib = 1 << 30
    reserve = export_worker.MIN_RAM_RESERVE_BYTES
    assert export_worker.encode_slots(gib, None) == 1
    assert export_worker.encode_slots(gib, reserve) == 1
    assert export_worker.encode_slots(gib, reserve + 4 * gib) == min(2, export_worker._ENCODE_WORKERS)
    assert export_worker.encode_slots(gib, 1 << 50) == export_worker._ENCODE_WORKERS


def _two_encoders(monkeypatch) -> None:
    from negpy.desktop.workers import export as export_worker

    monkeypatch.setattr(export_worker, "_ENCODE_WORKERS", 2)
    monkeypatch.setattr(export_worker, "available_system_memory_bytes", lambda: 1 << 50)


def test_two_encodes_at_once_never_share_an_output_name(tmp_path, monkeypatch) -> None:
    _two_encoders(monkeypatch)
    worker, proc = _worker()
    both = threading.Barrier(2, timeout=10)
    proc.encode_export.side_effect = lambda buffer, *_a, **_k: (both.wait(), (b"X", "jpg"))[1]
    preset = _preset(tmp_path, overwrite=True)
    src = tmp_path / "src"
    src.mkdir()

    worker.run_batch([_task(src, "DSC_0001.NEF", preset), _task(src, "DSC_0001.JPG", preset)])

    assert len(list(tmp_path.glob("*.jpg"))) == 2


def test_errors_of_parallel_encodes_keep_the_task_order(tmp_path, monkeypatch) -> None:
    _two_encoders(monkeypatch)
    worker, proc = _worker()
    renders = iter(np.full((4, 4, 3), i, np.float32) for i in range(2))
    proc.render_export.side_effect = lambda *_a, **_k: (next(renders), "sRGB")
    second_done = threading.Event()

    def _encode(buffer, *_a, **_k):
        index = int(buffer[0, 0, 0])
        if index == 0:
            second_done.wait(timeout=10)
        else:
            second_done.set()
        return None, f"boom {index}"

    proc.encode_export.side_effect = _encode
    errors: list[str] = []
    worker.error.connect(errors.append)

    worker.run_batch([_task(tmp_path, "a.cr2"), _task(tmp_path, "b.cr2")])

    assert second_done.is_set()
    assert errors == ["boom 0", "boom 1"]


def test_a_resized_export_runs_the_lab_sharpening_once_after_the_resize(tmp_path) -> None:
    from negpy.domain.models import ExportResolutionMode

    proc, path = _real_processor_and_source(tmp_path)
    proc.engine_gpu = None
    cfg = WorkspaceConfig()
    export = replace(cfg.export, export_resolution_mode=ExportResolutionMode.TARGET_PX.value, export_target_long_edge_px=300)
    sharp = replace(cfg, lab=replace(cfg.lab, sharpen=0.8))
    soft = replace(cfg, lab=replace(cfg.lab, sharpen=0.0))

    out, _ = proc.render_export(path, sharp, export, "rs")
    plain, _ = proc.render_export(path, soft, export, "rs")
    expected = proc._sharpen_resized_content(plain.copy(), None, replace(sharp, export=export))

    assert max(out.shape[:2]) == 300
    np.testing.assert_array_equal(out, expected)
    assert not np.array_equal(out, plain)


def test_a_dust_search_shows_in_the_progress_and_missing_models_give_one_warning(tmp_path) -> None:
    worker, proc = _worker()
    proc.dust_search_skipped = set()
    progress: list[tuple] = []
    warnings: list[str] = []
    worker.progress.connect(lambda *args: progress.append(args))
    worker.warning.connect(warnings.append)

    def _render(path, *_a, **_k):
        proc.on_dust_search(path)
        proc.dust_search_skipped.add((path, 0))
        return np.zeros((4, 4, 3), np.float32), "sRGB"

    proc.render_export.side_effect = _render
    worker.run_batch([_task(tmp_path, "a.cr2"), _task(tmp_path, "b.cr2")])

    assert (2, 2, "b: finding dust") in progress
    assert len([w for w in warnings if "2 of 2 exports have no optical dust removal" in w]) == 1


def test_a_stopped_dust_search_is_no_error(tmp_path) -> None:
    worker, proc = _worker()
    errors: list[str] = []
    worker.error.connect(errors.append)

    def _render(*_a, **_k):
        worker.cancel()
        assert proc.dust_search_cancelled()
        return None, ""

    proc.render_export.side_effect = _render
    worker.run_batch([_task(tmp_path, "a.cr2")])

    assert errors == []
