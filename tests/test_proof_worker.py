"""The proof view's render job: whole pictures, one by one, until a newer round takes over."""

from dataclasses import replace
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from negpy.desktop.converters import ImageConverter
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.models import ExposureConfig
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture, RgbFrame
from negpy.services.rendering import image_processor
from negpy.services.rendering.image_processor import ProofSource

EXPOSURES = tuple(replace(ExposureConfig(), density=d) for d in (1.0, 0.8, 1.2))


@pytest.fixture
def job():
    with patch("negpy.desktop.workers.render.ImageProcessor") as processor:
        from negpy.desktop.workers.render import ProofTask, RenderWorker

        processor.return_value.proof_source.return_value = None  # a photo no larger than its print
        worker = RenderWorker()
        worker.proof_request = 7
        frames: list = []
        worker.proof_frame.connect(lambda *a: frames.append(a))
        task = ProofTask(np.zeros((8, 8, 3), np.float32), WorkspaceConfig(), "f1", 512.0, EXPOSURES, 7)
        yield worker, processor.return_value.run_pipeline, task, frames


def _render(_buf, config, *_a, **_k):
    frame = np.zeros((8, 10, 4), np.float32)
    frame[1:7, 2:8, :3] = config.exposure.density
    return frame, {"content_rect": (2, 1, 6, 6)}


def test_each_version_arrives_as_the_picture_alone(job):
    worker, pipeline, task, frames = job
    pipeline.side_effect = _render
    worker.build_proof(task)
    assert [(request, exposure) for request, exposure, _ in frames] == [(7, e) for e in EXPOSURES]
    for _, exposure, pictures in frames:
        whole = ImageConverter.to_qimage(np.full((6, 6, 3), exposure.density, np.float32), *task.display)
        assert pictures == [whole]


def test_a_picture_comes_in_the_displays_colors(job):
    worker, pipeline, task, frames = job
    pipeline.side_effect = lambda *a, **k: (np.full((4, 4, 3), (0.8, 0.2, 0.2), np.float32), {})
    worker.build_proof(task)
    worker.build_proof(replace(task, display=("sRGB", None, None)))
    [adobe], [srgb] = frames[0][2], frames[-1][2]
    assert srgb.pixelColor(1, 1).getRgb()[:3] == (204, 51, 51) != adobe.pixelColor(1, 1).getRgb()[:3]


def test_metrics_never_leave_a_proof(job):
    worker, pipeline, task, _ = job
    pipeline.side_effect = _render
    leaked: list = []
    worker.finished.connect(lambda *a: leaked.append(a))
    worker.metrics_updated.connect(leaked.append)
    worker.build_proof(task)
    assert not leaked and not any(call.kwargs["readback_metrics"] for call in pipeline.call_args_list)


def test_a_newer_round_ends_this_one(job):
    worker, pipeline, task, frames = job

    def render(*args, **kwargs):
        worker.proof_request = 8
        return _render(*args, **kwargs)

    pipeline.side_effect = render
    worker.build_proof(task)
    assert pipeline.call_count == 1 and len(frames) == 1


def test_a_failed_render_says_which_round_failed(job):
    worker, pipeline, task, _ = job
    pipeline.side_effect = RuntimeError("no")
    failed: list = []
    worker.proof_failed.connect(failed.append)
    worker.build_proof(task)
    assert failed == [7]


def test_a_large_photo_is_made_small_once_and_every_version_prints_from_it(job):
    worker, pipeline, task, frames = job
    small, window = np.zeros((4, 4, 3), np.float32), object()
    config = replace(task.config, lab=replace(task.config.lab, sharpen_radius=0.3))
    worker.processor.proof_source.return_value = ProofSource(small, "f1 small", config, window)
    pipeline.side_effect = _render
    worker.build_proof(replace(task, ir_buffer=np.zeros((8, 8), np.float32), gain_slices=((1, 0.5, None, 0.0, "x"),)))
    assert worker.processor.proof_source.call_count == 1 and len(frames) == 3
    assert worker.processor.proof_source.call_args.kwargs["gain_slices"] == ((1, 0.5, None, 0.0, "x"),)
    for call in pipeline.call_args_list:
        assert call.args[0] is small and call.kwargs["window"] is window
        # The small photo is corrected and repaired already, and a drag's stand-in can have its size.
        assert call.kwargs["skip_flatfield"] and call.kwargs["source_baked"] and "ir_buffer" not in call.kwargs
        assert call.args[1].lab.sharpen_radius == 0.3 and call.args[2] == "f1 small"
    assert [call.args[1].exposure for call in pipeline.call_args_list] == list(EXPOSURES)


def test_a_small_photo_prints_as_the_canvas_renders_it(job):
    worker, pipeline, task, _ = job
    pipeline.side_effect = _render
    ir = np.zeros((8, 8), np.float32)
    worker.build_proof(replace(task, ir_buffer=ir, gain_slices=((2, 0.5, None, 0.0, "x"),)))
    for call in pipeline.call_args_list:
        assert call.args[0] is task.buffer and call.args[2] == task.source_hash
        assert call.kwargs["ir_buffer"] is ir and call.kwargs["gain_slices"] == ((2, 0.5, None, 0.0, "x"),)
        assert not call.kwargs.get("source_baked")


def test_a_round_that_is_over_makes_nothing_small(job):
    worker, pipeline, task, _ = job
    worker.proof_request = 8
    worker.build_proof(task)
    assert not worker.processor.proof_source.called and not pipeline.called


class _Reader:
    """Stands in for the DisplayReader: notes what is asked of it, and shows a print as its number."""

    def __init__(self, notes: list) -> None:
        self.notes, self.waiting = notes, []

    def start(self, tex, rect) -> None:
        self.notes.append(("start", tex.number, rect))
        self.waiting.append(tex.number)

    @contextmanager
    def take(self):
        number = self.waiting.pop(0)
        self.notes.append(("take", number))
        yield [np.full((4, 6), 0xFF000000 | number, np.uint32), np.full((2, 3), 0xFF000000 | number, np.uint32)]

    def close(self) -> None:
        self.notes.append(("close",))


@pytest.fixture
def gpu_job(job):
    """The same job with prints on the GPU, numbered in their order."""
    worker, pipeline, task, frames = job
    notes: list = []

    def render(*_a, **_k):
        tex = MagicMock(spec=GPUTexture, width=8, height=5)
        tex.number = pipeline.call_count
        notes.append(("print", tex.number))
        return tex, {"content_rect": (1, 0, 6, 4)} if tex.number > 1 else {}

    pipeline.side_effect = render
    with patch("negpy.desktop.workers.render.DisplayReader", side_effect=lambda *_a: _Reader(notes)) as reader:
        yield worker, task, frames, notes, reader


def test_the_gpu_prints_the_next_version_while_one_is_read_back(gpu_job):
    worker, task, frames, notes, reader = gpu_job
    worker.build_proof(task)
    assert reader.call_count == 1
    assert [(note[0], *note[1:2]) for note in notes] == [
        *(("print", 1), ("start", 1), ("take", 1)),  # the view opens on it
        *(("print", 2), ("start", 2), ("print", 3), ("start", 3), ("take", 2), ("take", 3), ("close",)),
    ]
    assert [note[2] for note in notes if note[0] == "start"] == [(0, 0, 8, 5), (1, 0, 6, 4), (1, 0, 6, 4)]
    assert [exposure for _, exposure, _ in frames] == list(EXPOSURES)
    for number, (_, _, (whole, half)) in enumerate(frames, 1):
        assert (whole.width(), whole.height(), half.width(), half.height()) == (6, 4, 3, 2)
        assert whole.pixelColor(5, 3).blue() == half.pixelColor(2, 1).blue() == number


@pytest.mark.parametrize("over", ["a newer round", "a failure"])
def test_a_round_that_ends_early_frees_what_the_gpu_holds(gpu_job, over):
    worker, task, frames, notes, _ = gpu_job
    render = worker.processor.run_pipeline.side_effect

    def stop(*args, **kwargs):
        if worker.processor.run_pipeline.call_count == 3:
            if over == "a failure":
                raise RuntimeError("no")
            worker.proof_request = 8
        return render(*args, **kwargs)

    worker.processor.run_pipeline.side_effect = stop
    worker.build_proof(task)
    assert notes[-1] == ("close",) and len(frames) < 3


def _then_cpu(gpu_job, fails) -> None:
    """From here on the pipeline prints on the CPU, once `fails` says so or it is asked to."""
    pipeline = gpu_job[0].processor.run_pipeline
    gpu = pipeline.side_effect
    pipeline.side_effect = lambda *a, **k: gpu(*a, **k) if k["prefer_gpu"] and not fails() else _render(*a, **k)


@pytest.mark.parametrize("step, lost", [("start", 1), ("start", 3), ("take", 2), ("take", 3)])
def test_prints_that_the_gpu_loses_are_printed_again_on_the_cpu(gpu_job, step, lost):
    """As the canvas does when the device is gone. A picture too large for one buffer fails at the start."""
    worker, task, frames, notes, _ = gpu_job
    failed: list = []
    worker.proof_failed.connect(failed.append)
    real = getattr(_Reader, step)

    def broken(self, *args):
        if (args[0].number if args else self.waiting[0]) == lost:
            raise RuntimeError("Parent device is lost")
        return real(self, *args)

    _then_cpu(gpu_job, lambda: False)
    with patch.object(_Reader, step, broken):
        worker.build_proof(replace(task, gpu_enabled=True))
    assert not failed and notes[-1] == ("close",)
    # Each once and in order: the lost ones have a single size, as every print of the CPU.
    first_lost = 2 if (step, lost) == ("start", 3) else lost
    assert [exposure for _, exposure, _ in frames] == list(EXPOSURES)
    assert [len(pictures) for _, _, pictures in frames] == [2] * (first_lost - 1) + [1] * (4 - first_lost)


def test_a_print_of_the_cpu_waits_for_the_one_that_the_gpu_finished(gpu_job):
    worker, task, frames, _, _ = gpu_job
    _then_cpu(gpu_job, lambda: worker.processor.run_pipeline.call_count >= 3)
    versions = (*EXPOSURES, replace(ExposureConfig(), density=1.4))
    worker.build_proof(replace(task, gpu_enabled=True, exposures=versions))
    assert [exposure for _, exposure, _ in frames] == list(versions)


def test_a_tiled_print_comes_through_the_host(job):
    worker, pipeline, task, frames = job
    pixels = np.full((4, 4, 3), 0.5, np.float32)
    pipeline.side_effect = lambda *a, **k: (MagicMock(spec=RgbFrame, read_rgb=lambda: pixels), {})
    worker.build_proof(task)
    assert [pictures for _, _, pictures in frames] == [[ImageConverter.to_qimage(pixels)]] * 3


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")
@pytest.mark.parametrize("hold", [True, False], ids=["drag", "edit"])
@pytest.mark.parametrize("print_size", [200.0, 450.0], ids=["small copy", "the photo itself"])
def test_a_round_leaves_the_readings_of_the_canvas(hold, print_size):
    """A drag of Tilt can start while the view is open, and holds what the photo on the canvas was metered with."""
    from negpy.desktop.workers.render import ProofTask, RenderWorker

    y, x = np.mgrid[0:300, 0:450].astype(np.float32)
    photo = np.stack([0.05 + 0.3 * (x / 450) ** 2 * k + 0.02 * np.sin(y / 9) for k in (1.0, 0.7, 0.5)], axis=2).astype(np.float32)
    photo[:60] = 0.9  # bare light, which a tilt moves in and out of what the meters read
    config = WorkspaceConfig()
    tilted = replace(config, geometry=replace(config.geometry, converge_v=8.0))

    def shown(proof: bool) -> tuple:
        worker = RenderWorker()
        run, render = worker.processor.run_pipeline, dict(render_size_ref=450.0)
        _, metrics = run(photo, config, "f", **render)
        if proof:
            # By then the canvas has stored its readings, and a drag drops them.
            box, bounds = metrics["meter_resolved"], metrics["log_bounds"]
            found = dict(meter_rect=box.rect, meter_key=box.key, local_floors=bounds.floors, local_ceils=bounds.ceils)
            stored = replace(config, process=replace(config.process, **found))
            pictures: list = []
            worker.proof_frame.connect(lambda *a: pictures.append(a))
            worker.proof_request = 7
            worker.build_proof(ProofTask(photo, stored, "f", print_size, EXPOSURES, 7))
            assert len(pictures) == 3
        result, metrics = run(photo, tilted, "f", hold_meter=hold, **render)
        pixels = np.asarray(result.readback())
        worker.processor.destroy_all()
        return pixels, metrics["scan_clip_fractions"]

    def picture_box(_img, geometry, _size):
        return (0.1, 0.1, 0.6, 0.9) if geometry.converge_v else (0.3, 0.25, 0.95, 0.95)

    with patch.object(image_processor, "resolve_meter_rect", side_effect=picture_box):
        (after, clipped), (alone, clipped_alone) = shown(proof=True), shown(proof=False)
    assert np.array_equal(after, alone) and clipped == clipped_alone is not None


def test_the_grain_goes_from_the_photo_or_from_its_small_copy(job):
    """Once: the small copy comes without it."""
    worker, pipeline, task, _ = job
    pipeline.side_effect, source = _render, worker.processor.proof_source
    worker.build_proof(replace(task, full_size=True))
    assert source.call_args.kwargs["full_size"] and all(call.kwargs["full_size"] for call in pipeline.call_args_list)
    pipeline.reset_mock()
    source.return_value = ProofSource(task.buffer, "f1 small", task.config, None)
    worker.build_proof(replace(task, full_size=True))
    assert pipeline.call_count == 3 and not any(call.kwargs.get("full_size") for call in pipeline.call_args_list)
