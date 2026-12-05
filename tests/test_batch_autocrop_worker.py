from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from negpy.features.lens.models import LensCorrections

import negpy.desktop.workers.render as render_workers
import negpy.services.rendering.lens as lens_module
from negpy.desktop.workers.render import (
    BatchAutoCropInput,
    BatchAutoCropResult,
    BatchAutoCropTask,
    BatchAutoCropWorker,
)
from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.batch_autocrop import ResolvedCrop
from negpy.features.rgbscan.models import RgbScanConfig


class _PreviewService:
    def __init__(self) -> None:
        self.linear_calls: list[dict] = []
        self.rgb_calls: list[dict] = []

    def load_linear_preview(
        self,
        file_path,
        color_space,
        use_camera_wb,
        full_resolution,
        file_hash,
        demosaic="Auto",
        positive_decode="",  # noqa: ARG002 (accepted, not asserted on)
        highlight_mode=0,  # noqa: ARG002 (accepted, not asserted on)
        bake_camera_wb=False,  # noqa: ARG002 (accepted, not asserted on)
        lens_corrections=LensCorrections(),  # noqa: ARG002 (accepted, not asserted on)
        lens_flatfield=None,  # noqa: ARG002 (accepted, not asserted on)
        ice=None,  # noqa: ARG002 (accepted, not asserted on)
    ):
        self.linear_calls.append(
            {
                "file_path": file_path,
                "color_space": color_space,
                "use_camera_wb": use_camera_wb,
                "full_resolution": full_resolution,
                "file_hash": file_hash,
                "demosaic": demosaic,
            }
        )
        raw = np.full((8, 12, 3), 0.5, dtype=np.float32)
        return raw, (12, 8), {"orientation": 6}

    def load_linear_preview_rgb(
        self,
        red_path,
        rgbscan,
        color_space,
        use_camera_wb,
        full_resolution,
        file_hash,
        demosaic="Auto",  # noqa: ARG002 (accepted, not asserted on)
        parallel_channels=True,
    ):
        self.rgb_calls.append(
            {
                "red_path": red_path,
                "parallel_channels": parallel_channels,
                "green_path": rgbscan.green_path,
                "blue_path": rgbscan.blue_path,
                "color_space": color_space,
                "use_camera_wb": use_camera_wb,
                "full_resolution": full_resolution,
                "file_hash": file_hash,
                "align": rgbscan.align,
            }
        )
        raw = np.full((8, 12, 3), 0.25, dtype=np.float32)
        return raw, (12, 8), {}


def _input(name: str, config: WorkspaceConfig, fingerprint: tuple = ()) -> BatchAutoCropInput:
    return BatchAutoCropInput(
        file_info={"name": name, "path": f"/{name}.dng", "hash": f"hash-{name}"},
        config=config,
        fingerprint=fingerprint,
    )


def _task(*frames: BatchAutoCropInput, generation: int = 0) -> BatchAutoCropTask:
    return BatchAutoCropTask(frames=list(frames), workspace_color_space="Display P3", generation=generation)


def _stub_detection(monkeypatch) -> None:
    monkeypatch.setattr(
        render_workers,
        "detect_crop_candidate",
        lambda key, _image, *, target_ratio, rebate_trim=1.0, slide=False: SimpleNamespace(key=key, target_ratio=target_ratio),
    )
    monkeypatch.setattr(render_workers, "resolve_roll_crops", lambda _evidence: [])


def test_batch_autocrop_decodes_with_render_white_balance(qapp, monkeypatch) -> None:
    _stub_detection(monkeypatch)
    base = WorkspaceConfig()
    camera_wb = replace(base, process=replace(base.process, linear_raw=False))
    flat_wb = replace(base, process=replace(base.process, linear_raw=True))
    preview = _PreviewService()
    worker = BatchAutoCropWorker(preview)

    worker.process(_task(_input("camera", camera_wb), _input("flat", flat_wb)))

    assert {call["file_hash"]: call["use_camera_wb"] for call in preview.linear_calls} == {
        "hash-camera": True,
        "hash-flat": False,
    }
    assert all(call["color_space"] == "Display P3" for call in preview.linear_calls)
    assert all(call["full_resolution"] is False for call in preview.linear_calls)


def test_batch_autocrop_uses_asset_rgb_triplet_paths(qapp, monkeypatch) -> None:
    _stub_detection(monkeypatch)
    base = WorkspaceConfig()
    rgb = RgbScanConfig(enabled=True, green_path="/green.dng", blue_path="/blue.dng", align=False)
    config = replace(base, rgbscan=rgb, process=replace(base.process, linear_raw=False))
    preview = _PreviewService()
    worker = BatchAutoCropWorker(preview)

    worker.process(_task(_input("red", config)))

    assert preview.linear_calls == []
    assert preview.rgb_calls == [
        {
            "red_path": "/red.dng",
            "green_path": "/green.dng",
            "blue_path": "/blue.dng",
            "color_space": "Display P3",
            "use_camera_wb": True,
            "full_resolution": False,
            "file_hash": "hash-red",
            "align": False,
            "parallel_channels": False,
        }
    ]


def test_batch_autocrop_applies_flatfield_and_crop_free_geometry(qapp, monkeypatch) -> None:
    base = WorkspaceConfig()
    geometry = replace(
        base.geometry,
        rotation=1,
        fine_rotation=2.5,
        flip_horizontal=True,
        distortion_k1=0.023,
        crop_rect=(0.1, 0.2, 0.8, 0.9),
        crop_from_auto=True,
        autocrop_offset=17,
        autocrop_ratio="4:3",
        autocrop_rebate_trim=1.25,
    )
    flatfield = replace(
        base.flatfield,
        apply=True,
        profile_id="rig-1",
    )
    config = replace(base, geometry=geometry, flatfield=flatfield)
    preview = _PreviewService()
    worker = BatchAutoCropWorker(preview)
    captured: dict = {}

    def _apply_flatfield(image, received_config, gain_crop=None, orientation=1):
        captured["flatfield_config"] = received_config
        captured["gain_crop"] = gain_crop
        captured["orientation"] = orientation
        return image + 1.0

    class _GeometryProcessor:
        def __init__(self, received_geometry):
            captured["geometry"] = received_geometry

        def process(self, image, context):
            captured["geometry_input"] = image.copy()
            captured["context"] = context
            return image + 2.0

    def _detect(key, transformed, *, target_ratio, rebate_trim=1.0, slide=False):
        captured["detected_key"] = key
        captured["detected_image"] = transformed.copy()
        captured["target_ratio"] = target_ratio
        captured["rebate_trim"] = rebate_trim
        return SimpleNamespace(key=key, canvas_shape=(8, 12))

    monkeypatch.setattr(lens_module, "apply_flatfield", _apply_flatfield)
    monkeypatch.setattr(render_workers, "GeometryProcessor", _GeometryProcessor)
    monkeypatch.setattr(render_workers, "detect_crop_candidate", _detect)
    monkeypatch.setattr(render_workers, "resolve_roll_crops", lambda _evidence: [])

    worker.process(_task(_input("frame", config)))

    assert captured["flatfield_config"] == flatfield
    assert captured["orientation"] == 6
    assert captured["gain_crop"] is None
    assert captured["geometry"].crop_rect is None
    assert captured["geometry"].crop_from_auto is False
    assert captured["geometry"].autocrop_offset == 0
    assert captured["geometry"].rotation == 1
    assert captured["geometry"].fine_rotation == 2.5
    assert captured["geometry"].flip_horizontal is True
    assert captured["geometry"].distortion_k1 == 0.023
    assert np.allclose(captured["geometry_input"], 1.5)
    assert np.allclose(captured["detected_image"], 3.5)
    assert captured["target_ratio"] == "4:3"
    assert captured["rebate_trim"] == 1.25
    assert captured["context"].original_size == (12, 8)
    assert captured["context"].scale_factor == 1.0


def _flatfield_config() -> WorkspaceConfig:
    base = WorkspaceConfig()
    return replace(base, flatfield=replace(base.flatfield, apply=True, profile_id="rig-1"))


def test_batch_autocrop_cuts_the_flatfield_gain_to_the_half(qapp, monkeypatch) -> None:
    _stub_detection(monkeypatch)
    crops: list = []
    monkeypatch.setattr(lens_module, "apply_flatfield", lambda image, _config, gain_crop=None, **_kw: crops.append(gain_crop) or image)
    frame = _input("frame", _flatfield_config())
    frame.file_info.update(half=2, split_x=0.5, gutter_thickness=0.0)

    BatchAutoCropWorker(_PreviewService()).process(_task(frame))

    assert crops[0] is not None
    assert crops[0](np.zeros((8, 12, 3), dtype=np.float32)).shape == (8, 6, 3)


def test_batch_autocrop_skips_the_flatfield_on_a_stitch(qapp, monkeypatch) -> None:
    _stub_detection(monkeypatch)
    calls: list = []
    monkeypatch.setattr(lens_module, "apply_flatfield", lambda image, *_args, **_kwargs: calls.append(1) or image)
    config = _flatfield_config()
    config = replace(config, stitch=replace(config.stitch, stitch_enabled=True))

    BatchAutoCropWorker(_PreviewService()).process(_task(_input("frame", config)))

    assert calls == []


def test_batch_autocrop_per_file_failure_does_not_abort_roll(qapp, monkeypatch) -> None:
    base = WorkspaceConfig()

    class _FailFirstPreview(_PreviewService):
        def load_linear_preview(self, file_path, color_space, use_camera_wb, full_resolution, file_hash, demosaic="Auto", **kwargs):
            if file_hash == "hash-bad":
                raise RuntimeError("broken preview")
            return super().load_linear_preview(file_path, color_space, use_camera_wb, full_resolution, file_hash, demosaic, **kwargs)

    preview = _FailFirstPreview()
    worker = BatchAutoCropWorker(preview)
    detected: list[str] = []

    def _detect(key, _transformed, *, target_ratio, rebate_trim=1.0, slide=False):
        detected.append(key)
        return SimpleNamespace(key=key, canvas_shape=(8, 12))

    def _resolve(evidence):
        assert len(evidence) == 1
        return [ResolvedCrop(evidence[0].key, (0.1, 0.2, 0.8, 0.9), 1.25, 0.7, True)]

    monkeypatch.setattr(render_workers, "detect_crop_candidate", _detect)
    monkeypatch.setattr(render_workers, "resolve_roll_crops", _resolve)
    progress: list[tuple[int, int, str]] = []
    finished: list[list[BatchAutoCropResult]] = []
    errors: list[str] = []
    worker.progress.connect(lambda current, total, name: progress.append((current, total, name)))
    worker.finished.connect(finished.append)
    worker.error.connect(errors.append)

    worker.process(_task(_input("bad", base), _input("good", base, ("good-fingerprint",))))

    assert len(detected) == 1
    # Progress counts completions, so the frames may be named in either order.
    assert [count for count, _total, _name in progress] == [1, 2]
    assert sorted(name for _c, _t, name in progress) == ["bad", "good"]
    assert errors == []
    assert len(finished) == 1
    assert [result.file_info["name"] for result in finished[0]] == ["good"]


def test_batch_autocrop_cancellation_after_decode_emits_no_results(qapp, monkeypatch) -> None:
    base = WorkspaceConfig()
    preview = _PreviewService()
    worker = BatchAutoCropWorker(preview)
    original_load = preview.load_linear_preview

    def _load_and_cancel(*args, **kwargs):
        loaded = original_load(*args, **kwargs)
        worker.cancel()
        return loaded

    preview.load_linear_preview = _load_and_cancel
    detect_calls: list[bool] = []
    resolve_calls: list[bool] = []
    monkeypatch.setattr(render_workers, "detect_crop_candidate", lambda *_a, **_k: detect_calls.append(True))
    monkeypatch.setattr(render_workers, "resolve_roll_crops", lambda _e: resolve_calls.append(True))
    finished: list[list] = []
    cancelled: list[bool] = []
    worker.finished.connect(finished.append)
    worker.cancelled.connect(lambda: cancelled.append(True))

    worker.process(_task(_input("frame", base)))

    assert cancelled == [True]
    assert finished == []
    assert detect_calls == []
    assert resolve_calls == []


def test_batch_autocrop_honors_cancel_before_queued_process_starts(qapp, monkeypatch) -> None:
    _stub_detection(monkeypatch)
    preview = _PreviewService()
    worker = BatchAutoCropWorker(preview)
    finished: list[list] = []
    cancelled: list[bool] = []
    worker.finished.connect(finished.append)
    worker.cancelled.connect(lambda: cancelled.append(True))

    worker.cancel(42)
    worker.process(_task(_input("frame", WorkspaceConfig()), generation=42))

    assert cancelled == [True]
    assert finished == []
    assert preview.linear_calls == []


def test_batch_autocrop_honors_cancel_during_final_resolution(qapp, monkeypatch) -> None:
    base = WorkspaceConfig()
    worker = BatchAutoCropWorker(_PreviewService())
    monkeypatch.setattr(
        render_workers,
        "detect_crop_candidate",
        lambda key, _image, *, target_ratio, rebate_trim=1.0, slide=False: SimpleNamespace(key=key),
    )

    def _resolve(evidence):
        worker.cancel(77)
        return [ResolvedCrop(evidence[0].key, (0.1, 0.1, 0.9, 0.9), 0.0, 0.8, False)]

    monkeypatch.setattr(render_workers, "resolve_roll_crops", _resolve)
    finished: list[list] = []
    cancelled: list[bool] = []
    worker.finished.connect(finished.append)
    worker.cancelled.connect(lambda: cancelled.append(True))

    worker.process(_task(_input("frame", base), generation=77))

    assert cancelled == [True]
    assert finished == []


def test_batch_autocrop_propagates_resolved_payload_to_source_frames(qapp, monkeypatch) -> None:
    base = WorkspaceConfig()
    first = _input("first", base, ("first", 1))
    second = _input("second", base, ("second", 2))
    worker = BatchAutoCropWorker(_PreviewService())

    monkeypatch.setattr(
        render_workers,
        "detect_crop_candidate",
        lambda key, _image, *, target_ratio, rebate_trim=1.0, slide=False: SimpleNamespace(key=key, canvas_shape=(800, 1200)),
    )

    def _resolve(evidence):
        return [
            ResolvedCrop(evidence[1].key, (0.2, 0.3, 0.7, 0.8), -0.75, 0.82, True),
            ResolvedCrop(evidence[0].key, (0.1, 0.15, 0.9, 0.95), 1.5, 0.91, False),
        ]

    monkeypatch.setattr(render_workers, "resolve_roll_crops", _resolve)
    finished: list[list[BatchAutoCropResult]] = []
    worker.finished.connect(finished.append)

    worker.process(_task(first, second))

    assert len(finished) == 1
    assert finished[0] == [
        BatchAutoCropResult(second.file_info, second.fingerprint, (0.2, 0.3, 0.7, 0.8), -0.75, 0.82, True),
        BatchAutoCropResult(first.file_info, first.fingerprint, (0.1, 0.15, 0.9, 0.95), 1.5, 0.91, False),
    ]


def test_batch_autocrop_resolve_failure_emits_error_not_finished(qapp, monkeypatch) -> None:
    _stub_detection(monkeypatch)
    worker = BatchAutoCropWorker(_PreviewService())
    monkeypatch.setattr(render_workers, "resolve_roll_crops", lambda _evidence: (_ for _ in ()).throw(RuntimeError("resolve failed")))
    finished: list[list] = []
    errors: list[str] = []
    worker.finished.connect(finished.append)
    worker.error.connect(errors.append)

    worker.process(_task(_input("frame", WorkspaceConfig())))

    assert finished == []
    assert errors == ["resolve failed"]
