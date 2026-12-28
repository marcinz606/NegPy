"""The proof view's render job: whole pictures, one by one, until a newer round takes over."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.models import ExposureConfig

EXPOSURES = tuple(replace(ExposureConfig(), density=d) for d in (1.0, 0.8, 1.2))


@pytest.fixture
def job():
    with patch("negpy.desktop.workers.render.ImageProcessor") as processor:
        from negpy.desktop.workers.render import ProofTask, RenderWorker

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
    for _, exposure, frame in frames:
        assert frame.shape == (6, 6, 3) and frame.flags.c_contiguous
        assert np.all(frame == np.float32(exposure.density))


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
