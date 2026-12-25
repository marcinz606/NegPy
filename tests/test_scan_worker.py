from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import pytest
from PyQt6.QtCore import Qt

from negpy.desktop.workers.scan_worker import BatchRequest, MeterRequest, RollPreviewRequest, ScanRequest, ScanWorker
from negpy.infrastructure.scanners.base import ScannerCapabilities, ScannerDevice, ScannerUnavailable
from negpy.infrastructure.scanners.params import ScanMode, ScanParams
from negpy.infrastructure.scanners.roll import RollPreview


class _EjectService:
    def __init__(self, result: bool = True, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[str] = []

    def eject(self, device_id: str) -> bool:
        self.calls.append(device_id)
        if self.error is not None:
            raise self.error
        return self.result


class _ScanService:
    def __init__(
        self,
        *,
        cancel_during_acquisition: bool = False,
        acquisition_error: Exception | None = None,
        cancel_during_write: bool = False,
        write_error: Exception | None = None,
    ) -> None:
        self.cancel_during_acquisition = cancel_during_acquisition
        self.acquisition_error = acquisition_error
        self.cancel_during_write = cancel_during_write
        self.write_error = write_error
        self.cancel_at_acquisition_start: bool | None = None
        self.cancel_event: threading.Event | None = None
        self.run_calls = 0
        self.write_calls = 0

    def run_scan(self, *, device_id, params, progress, cancel):
        self.run_calls += 1
        self.cancel_event = cancel
        self.cancel_at_acquisition_start = cancel.is_set()
        if self.cancel_during_acquisition:
            cancel.set()
        if self.acquisition_error is not None:
            raise self.acquisition_error
        return object()

    def write_result(self, **_kwargs) -> str:
        self.write_calls += 1
        if self.cancel_during_write:
            assert self.cancel_event is not None
            self.cancel_event.set()
        if self.write_error is not None:
            raise self.write_error
        return "/tmp/scan.tif"


class _BatchService:
    """Records per-frame scans; returns a frame-numbered path from write_result."""

    def __init__(
        self, *, fail_on: int | None = None, fail_write_on: int | None = None, cancel_before: int | None = None, detected: int = 0
    ) -> None:
        self.fail_on = fail_on
        self.fail_write_on = fail_write_on
        self.cancel_before = cancel_before
        self.detected = detected
        self.detect_calls: list[str | None] = []
        self.frames: list[int] = []
        self.written_seqs: list[int] = []
        self.windows: list = []
        self.offsets: list[float] = []
        self.eject_calls: list[str] = []

    def eject(self, device_id: str) -> bool:
        self.eject_calls.append(device_id)
        return True

    def detect_frames(self, device_id: str, *, film_format: str | None = None, film_type: str = "negative") -> int:
        self.detect_calls.append(film_format)
        return self.detected

    def run_scan(self, device_id, params, progress, cancel):
        if self.cancel_before is not None and params.frame == self.cancel_before:
            cancel.set()
        self.frames.append(params.frame)
        self.windows.append(params.window)
        self.offsets.append(params.frame_offset_mm)
        if self.fail_on is not None and params.frame == self.fail_on:
            raise RuntimeError("frame failed")
        if progress:
            progress(1.0)
        return object()

    def write_result(self, *, result, output_folder, filename_pattern, output_format, seq) -> str:
        self.written_seqs.append(seq)
        if self.fail_write_on is not None and seq == self.fail_write_on:
            raise RuntimeError("write failed")
        return f"/tmp/frame_{seq:03d}.tif"


def _scan_request() -> ScanRequest:
    return ScanRequest(
        device_id="coolscan3:test",
        params=ScanParams(dpi=4_000, depth=16, capture_ir=False),
        output_folder="/tmp",
        filename_pattern='scan-{{ "%03d" % seq }}',
        output_format="TIFF",
    )


def _batch_request(frames=(2, 3, 4), frame_windows=None, film_format=None) -> BatchRequest:
    return BatchRequest(
        device_id="coolscan3:test",
        params=ScanParams(dpi=4_000, depth=16, capture_ir=False, film_format=film_format),
        output_folder="/tmp",
        filename_pattern='scan-{{ "%03d" % seq }}',
        output_format="TIFF",
        frames=tuple(frames),
        frame_windows=frame_windows or {},
    )


def _terminal_outcomes(worker: ScanWorker) -> tuple[list[str], list[None], list[str]]:
    finished: list[str] = []
    cancelled: list[None] = []
    errors: list[str] = []
    worker.finished.connect(finished.append)
    worker.cancelled.connect(lambda: cancelled.append(None))
    worker.error.connect(errors.append)
    return finished, cancelled, errors


def test_batch_applies_progressive_offset_per_frame_position() -> None:
    worker = ScanWorker()
    service = _BatchService()
    worker._service = service  # type: ignore[assignment]
    req = BatchRequest(
        device_id="coolscan3:test",
        params=ScanParams(dpi=4_000, depth=16, capture_ir=False, frame_offset_mm=1.0),
        output_folder="/tmp",
        filename_pattern='scan-{{ "%03d" % seq }}',
        output_format="TIFF",
        frames=(2, 3, 4),
        frame_offset_modifier_mm=0.2,
    )

    worker.run_batch(req)

    # Drift follows the physical frame position (N-1), not the enumeration order.
    assert service.offsets == pytest.approx([1.2, 1.4, 1.6])


def test_batch_adds_a_per_frame_correction_on_top_of_the_ramp() -> None:
    worker = ScanWorker()
    service = _BatchService()
    worker._service = service  # type: ignore[assignment]
    req = BatchRequest(
        device_id="coolscan3:test",
        params=ScanParams(dpi=4_000, depth=16, capture_ir=False, frame_offset_mm=1.0),
        output_folder="/tmp",
        filename_pattern='scan-{{ "%03d" % seq }}',
        output_format="TIFF",
        frames=(2, 3, 4),
        frame_offset_modifier_mm=0.2,
        frame_offsets={3: -0.5},
    )

    worker.run_batch(req)

    # Only frame 3 moves; a frame with no entry keeps base + drift.
    assert service.offsets == pytest.approx([1.2, 0.9, 1.6])


def test_batch_passes_a_negative_drift_through_to_the_backend() -> None:
    worker = ScanWorker()
    service = _BatchService()
    worker._service = service  # type: ignore[assignment]
    req = BatchRequest(
        device_id="coolscan3:test",
        params=ScanParams(dpi=4_000, depth=16, capture_ir=False, frame_offset_mm=0.3),
        output_folder="/tmp",
        filename_pattern='scan-{{ "%03d" % seq }}',
        output_format="TIFF",
        frames=(1, 2, 3),
        frame_offset_modifier_mm=-0.25,
    )

    worker.run_batch(req)

    # The floor belongs to the transport: a feeder clamps in its own backend
    # (clamp_frame_offset_mm), and one that re-addresses an absolute frame may go negative.
    assert service.offsets == pytest.approx([0.3, 0.05, -0.2])


def test_list_devices_failure_emits_the_empty_list_before_the_error() -> None:
    """Order matters: the sidebar's devices_ready handler rewrites the status label,
    so an error emitted first would lose the backend's install hint."""

    class _FailingService:
        def refresh_devices(self):
            raise ScannerUnavailable("python-sane not importable. pip install python-sane")

    worker = ScanWorker()
    worker._service = _FailingService()  # type: ignore[assignment]
    order: list[str] = []
    worker.devices_ready.connect(lambda devices: order.append(f"devices:{len(devices)}"))
    worker.error.connect(lambda msg: order.append(f"error:{msg}"))

    worker.list_devices()

    assert order == ["devices:0", "error:python-sane not importable. pip install python-sane"]


def test_scan_worker_emits_eject_result() -> None:
    worker = ScanWorker()
    service = _EjectService()
    worker._service = service  # type: ignore[assignment]
    results: list[bool] = []
    worker.ejected.connect(results.append)

    worker.eject("coolscan3:test")

    assert service.calls == ["coolscan3:test"]
    assert results == [True]


def test_scan_worker_reports_eject_failure() -> None:
    worker = ScanWorker()
    service = _EjectService(error=RuntimeError("transport refused"))
    worker._service = service  # type: ignore[assignment]
    errors: list[str] = []
    worker.eject_error.connect(errors.append)

    worker.eject("coolscan3:test")

    assert service.calls == ["coolscan3:test"]
    assert errors == ["transport refused"]


class _PollService:
    def __init__(self, loaded: bool | None = True, error: Exception | None = None) -> None:
        self.loaded = loaded
        self.error = error

    def media_loaded(self, device_id: str) -> bool | None:
        if self.error is not None:
            raise self.error
        return self.loaded


def test_the_film_poll_reports_the_state() -> None:
    worker = ScanWorker()
    worker._service = _PollService(loaded=False)  # type: ignore[assignment]
    polled: list[tuple[str, bool | None]] = []
    worker.media_polled.connect(lambda device_id, loaded: polled.append((device_id, loaded)))

    worker.poll_media("nkscan:test")

    assert polled == [("nkscan:test", False)]


def test_a_failed_film_poll_reports_no_state() -> None:
    worker = ScanWorker()
    worker._service = _PollService(error=RuntimeError("transport refused"))  # type: ignore[assignment]
    polled: list[tuple[str, bool | None]] = []
    worker.media_polled.connect(lambda device_id, loaded: polled.append((device_id, loaded)))

    worker.poll_media("nkscan:test")

    assert polled == [("nkscan:test", None)]


def test_progress_without_a_phase_is_reported_as_scanning() -> None:
    """A backend with one phase calls progress(fraction); the signal needs both.

    SANE does exactly this, so passing `self.progress.emit` straight to the
    backend would raise on every update.
    """

    class _ProgressService(_ScanService):
        def run_scan(self, *, device_id, params, progress, cancel):
            progress(0.25)  # no phase — the SANE shape
            progress(0.5, "Calibrating")  # a backend that names its phases
            return object()

    worker = ScanWorker()
    worker._service = _ProgressService()  # type: ignore[assignment]
    seen: list[tuple[float, str]] = []
    worker.progress.connect(lambda fraction, phase: seen.append((fraction, phase)))

    worker.run_scan(_scan_request())

    assert seen == [(0.25, "Scanning"), (0.5, "Calibrating")]


def test_scan_worker_emits_cancelled_when_acquisition_returns_after_cancel() -> None:
    worker = ScanWorker()
    service = _ScanService(cancel_during_acquisition=True)
    worker._service = service  # type: ignore[assignment]
    finished, cancelled, errors = _terminal_outcomes(worker)

    worker.run_scan(_scan_request())

    assert finished == []
    assert cancelled == [None]
    assert errors == []
    assert service.write_calls == 0
    assert worker._scanning is False


def test_scan_worker_emits_cancelled_when_acquisition_raises_after_cancel() -> None:
    worker = ScanWorker()
    service = _ScanService(
        cancel_during_acquisition=True,
        acquisition_error=RuntimeError("Scan cancelled"),
    )
    worker._service = service  # type: ignore[assignment]
    finished, cancelled, errors = _terminal_outcomes(worker)

    worker.run_scan(_scan_request())

    assert finished == []
    assert cancelled == [None]
    assert errors == []
    assert service.write_calls == 0
    assert worker._scanning is False


def test_prepare_scan_preserves_cancel_pressed_before_queued_run_starts() -> None:
    worker = ScanWorker()
    service = _ScanService()
    worker._service = service  # type: ignore[assignment]
    finished, cancelled, errors = _terminal_outcomes(worker)
    ensure_calls = 0
    original_ensure_service = worker._ensure_service

    def ensure_service():
        nonlocal ensure_calls
        ensure_calls += 1
        return original_ensure_service()

    worker._ensure_service = ensure_service  # type: ignore[method-assign]

    worker.prepare_scan()
    worker.cancel()
    worker.run_scan(_scan_request())

    assert ensure_calls == 0
    assert service.run_calls == 0
    assert service.cancel_at_acquisition_start is None
    assert finished == []
    assert cancelled == [None]
    assert errors == []


def test_cancel_during_write_does_not_hide_write_failure() -> None:
    worker = ScanWorker()
    service = _ScanService(
        cancel_during_write=True,
        write_error=OSError("scratch disk full"),
    )
    worker._service = service  # type: ignore[assignment]
    finished, cancelled, errors = _terminal_outcomes(worker)

    worker.run_scan(_scan_request())

    assert service.write_calls == 1
    assert finished == []
    assert cancelled == []
    assert errors == ["scratch disk full"]
    assert worker._scanning is False


class _PowerAssertion:
    def __init__(self, events: list[str]) -> None:
        self._events = events

    def release(self) -> None:
        self._events.append("release")


def _record_power_assertions(monkeypatch: pytest.MonkeyPatch, service: Any) -> list[str]:
    """Events in order: each acquire, each scan the service runs, each release."""
    events: list[str] = []

    def acquire(reason: str) -> _PowerAssertion:
        events.append(f"acquire:{reason}")
        return _PowerAssertion(events)

    monkeypatch.setattr("negpy.desktop.workers.scan_worker.acquire_unattended_power_assertion", acquire)
    run_scan = service.run_scan

    def spy(*args: Any, **kwargs: Any) -> Any:
        events.append("scan")
        return run_scan(*args, **kwargs)

    service.run_scan = spy
    return events


def test_run_scan_holds_a_power_assertion_for_the_whole_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = ScanWorker()
    service = _ScanService()
    worker._service = service  # type: ignore[assignment]
    events = _record_power_assertions(monkeypatch, service)

    worker.run_scan(_scan_request())

    assert events == ["acquire:NegPy film scan", "scan", "release"]


def test_run_scan_releases_the_power_assertion_after_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = ScanWorker()
    service = _ScanService(write_error=OSError("scratch disk full"))
    worker._service = service  # type: ignore[assignment]
    events = _record_power_assertions(monkeypatch, service)

    worker.run_scan(_scan_request())

    assert events == ["acquire:NegPy film scan", "scan", "release"]


def test_run_batch_holds_a_power_assertion_for_the_whole_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = ScanWorker()
    service = _BatchService()
    worker._service = service  # type: ignore[assignment]
    events = _record_power_assertions(monkeypatch, service)

    worker.run_batch(_batch_request((2, 3)))

    assert events == ["acquire:NegPy film scan batch", "scan", "scan", "release"]


def test_run_batch_scans_each_frame_and_reports_paths() -> None:
    worker = ScanWorker()
    service = _BatchService()
    worker._service = service  # type: ignore[assignment]
    frame_done: list[int] = []
    batch_finished: list[list[str]] = []
    worker.frame_done.connect(lambda frame, _path: frame_done.append(frame))
    worker.batch_finished.connect(batch_finished.append)

    worker.run_batch(_batch_request((2, 3, 4)))

    assert service.frames == [2, 3, 4]
    assert service.written_seqs == [2, 3, 4]  # frame-numbered, not 1,2,3
    assert frame_done == [2, 3, 4]
    assert batch_finished == [["/tmp/frame_002.tif", "/tmp/frame_003.tif", "/tmp/frame_004.tif"]]
    assert worker._scanning is False


def test_run_batch_stop_between_frames_keeps_completed_frames() -> None:
    worker = ScanWorker()
    service = _BatchService(cancel_before=3)
    worker._service = service  # type: ignore[assignment]
    frame_done: list[int] = []
    batch_finished: list[list[str]] = []
    cancelled: list[None] = []
    worker.frame_done.connect(lambda frame, _path: frame_done.append(frame))
    worker.batch_finished.connect(batch_finished.append)
    worker.cancelled.connect(lambda: cancelled.append(None))

    worker.run_batch(_batch_request((2, 3, 4)))

    assert service.written_seqs == [2]
    assert frame_done == [2]
    assert batch_finished == [["/tmp/frame_002.tif"]]
    assert cancelled == [None]


def test_run_batch_error_reports_error_and_keeps_prior_frames() -> None:
    worker = ScanWorker()
    service = _BatchService(fail_on=3)
    worker._service = service  # type: ignore[assignment]
    frame_done: list[int] = []
    batch_finished: list[list[str]] = []
    errors: list[str] = []
    worker.frame_done.connect(lambda frame, _path: frame_done.append(frame))
    worker.batch_finished.connect(batch_finished.append)
    worker.error.connect(errors.append)

    worker.run_batch(_batch_request((2, 3, 4)))

    assert frame_done == [2]
    assert batch_finished == [["/tmp/frame_002.tif"]]
    assert errors == ["frame failed"]


class _PipelineService(_BatchService):
    """Scans and writes that hold on events, so a test can see the pipeline's shape."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.scan_started: list[int] = []
        self.write_started: list[int] = []
        self.block_scan: int | None = None
        self.block_write: int | None = None
        self.scan_gate = threading.Event()
        self.scan_gate.set()
        self.write_gate = threading.Event()
        self.write_gate.set()

    def run_scan(self, device_id, params, progress, cancel):
        self.scan_started.append(params.frame)
        if params.frame == self.block_scan:
            for _ in range(5000):
                if progress:
                    progress(0.5)
                if self.scan_gate.wait(0.01):
                    break
        return super().run_scan(device_id, params, progress, cancel)

    def write_result(self, **kwargs) -> str:
        self.write_started.append(kwargs["seq"])
        if kwargs["seq"] == self.block_write:
            self.write_gate.wait(5)
        return super().write_result(**kwargs)


def _wait_for(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def test_run_batch_writes_one_frame_while_the_next_scans() -> None:
    worker = ScanWorker()
    service = _PipelineService()
    worker._service = service  # type: ignore[assignment]
    service.block_scan = 3
    service.block_write = 2
    service.scan_gate.clear()
    service.write_gate.clear()
    frame_done: list[int] = []
    worker.frame_done.connect(lambda frame, _path: frame_done.append(frame), Qt.ConnectionType.DirectConnection)

    thread = threading.Thread(target=lambda: worker.run_batch(_batch_request((2, 3, 4))))
    thread.start()
    try:
        # Frame 3 scans while frame 2's file is still writing.
        assert _wait_for(lambda: service.scan_started == [2, 3])
        assert _wait_for(lambda: service.write_started == [2])
        assert service.written_seqs == []
        assert frame_done == []
    finally:
        service.write_gate.set()
        service.scan_gate.set()
        thread.join(5)

    assert not thread.is_alive()
    assert service.written_seqs == [2, 3, 4]
    assert frame_done == [2, 3, 4]


def test_a_finished_write_reports_while_the_next_frame_still_scans() -> None:
    worker = ScanWorker()
    service = _PipelineService()
    worker._service = service  # type: ignore[assignment]
    service.block_scan = 3
    service.block_write = 2
    service.scan_gate.clear()
    service.write_gate.clear()
    frame_done: list[int] = []
    worker.frame_done.connect(lambda frame, _path: frame_done.append(frame), Qt.ConnectionType.DirectConnection)

    thread = threading.Thread(target=lambda: worker.run_batch(_batch_request((2, 3))))
    thread.start()
    try:
        assert _wait_for(lambda: service.scan_started == [2, 3])
        service.write_gate.set()  # frame 2's file lands mid-scan
        assert _wait_for(lambda: frame_done == [2])
        assert service.frames == [2], "frame 3 is still scanning when its predecessor reports"
    finally:
        service.scan_gate.set()
        thread.join(5)

    assert not thread.is_alive()
    assert frame_done == [2, 3]


def test_a_write_error_stops_the_batch_and_keeps_written_frames() -> None:
    worker = ScanWorker()
    service = _BatchService(fail_write_on=3)
    worker._service = service  # type: ignore[assignment]
    frame_done: list[int] = []
    batch_finished: list[list[str]] = []
    errors: list[str] = []
    worker.frame_done.connect(lambda frame, _path: frame_done.append(frame))
    worker.batch_finished.connect(batch_finished.append)
    worker.error.connect(errors.append)

    worker.run_batch(_batch_request((2, 3, 4, 5)))

    assert 5 not in service.frames, "the batch stops at the failed write"
    assert 2 in frame_done, "the frames written before the failure are kept"
    assert set(frame_done) <= {2, 4}, "frame 4 appears only when it scanned before the failure surfaced"
    assert errors == ["write failed"]


def test_a_stop_does_not_hide_a_failed_write_in_a_batch() -> None:
    worker = ScanWorker()
    service = _PipelineService(fail_write_on=3)
    worker._service = service  # type: ignore[assignment]
    service.block_scan = 4
    service.scan_gate.clear()
    batch_finished: list[list[str]] = []
    cancelled: list[None] = []
    errors: list[str] = []
    worker.batch_finished.connect(batch_finished.append, Qt.ConnectionType.DirectConnection)
    worker.cancelled.connect(lambda: cancelled.append(None), Qt.ConnectionType.DirectConnection)
    worker.error.connect(errors.append, Qt.ConnectionType.DirectConnection)

    thread = threading.Thread(target=lambda: worker.run_batch(_batch_request((2, 3, 4))))
    thread.start()
    try:
        assert _wait_for(lambda: service.scan_started == [2, 3, 4])
        worker.cancel()
    finally:
        service.scan_gate.set()
        thread.join(5)

    assert not thread.is_alive()
    assert errors == ["write failed"]
    assert cancelled == []
    assert batch_finished == [["/tmp/frame_002.tif"]]


def test_a_write_that_fails_mid_scan_still_writes_the_scanned_frame() -> None:
    worker = ScanWorker()
    service = _PipelineService(fail_write_on=3)
    worker._service = service  # type: ignore[assignment]
    service.block_scan = 4
    service.block_write = 3
    service.scan_gate.clear()
    service.write_gate.clear()
    frame_done: list[int] = []
    batch_finished: list[list[str]] = []
    errors: list[str] = []
    worker.frame_done.connect(lambda frame, _path: frame_done.append(frame), Qt.ConnectionType.DirectConnection)
    worker.batch_finished.connect(batch_finished.append, Qt.ConnectionType.DirectConnection)
    worker.error.connect(errors.append, Qt.ConnectionType.DirectConnection)

    thread = threading.Thread(target=lambda: worker.run_batch(_batch_request((2, 3, 4))))
    thread.start()
    try:
        # Frame 4 scans while frame 3's write is open; that write then fails mid-scan.
        assert _wait_for(lambda: service.scan_started == [2, 3, 4])
        assert _wait_for(lambda: 3 in service.write_started)
        service.write_gate.set()
    finally:
        service.scan_gate.set()
        thread.join(5)

    assert not thread.is_alive()
    assert errors == ["write failed"]
    assert frame_done == [2, 4], "the frame scanned during the failure is written, not dropped"
    assert batch_finished == [["/tmp/frame_002.tif", "/tmp/frame_004.tif"]]


def test_run_batch_auto_returns_film_after_a_clean_batch() -> None:
    worker = ScanWorker()
    service = _BatchService()
    worker._service = service  # type: ignore[assignment]

    worker.run_batch(_batch_request((2, 3, 4)))

    assert service.eject_calls == ["coolscan3:test"]


def test_run_batch_keeps_film_loaded_when_asked() -> None:
    worker = ScanWorker()
    service = _BatchService()
    worker._service = service  # type: ignore[assignment]

    worker.run_batch(dataclasses.replace(_batch_request((2, 3, 4)), eject_when_done=False))

    assert service.eject_calls == []


class _ReturnedService(_BatchService):
    def run_scan(self, device_id, params, progress, cancel):
        from negpy.infrastructure.scanners.base import StripReturned

        self.frames.append(params.frame)
        raise StripReturned(loaded=False)


def test_run_batch_reports_a_returned_strip_after_its_error_and_scans_nothing_more() -> None:
    worker = ScanWorker()
    service = _ReturnedService()
    worker._service = service  # type: ignore[assignment]
    events: list[str] = []
    worker.error.connect(lambda _msg: events.append("error"))
    worker.strip_returned.connect(lambda loaded: events.append(f"returned loaded={loaded}"))

    worker.run_batch(_batch_request((2, 3, 4)))

    assert events == ["error", "returned loaded=False"]
    assert service.frames == [2]
    assert service.eject_calls == []


def test_run_batch_failure_is_not_a_returned_strip() -> None:
    worker = ScanWorker()
    worker._service = _BatchService(fail_on=3)  # type: ignore[assignment]
    returned: list[None] = []
    worker.strip_returned.connect(lambda _loaded: returned.append(None))

    worker.run_batch(_batch_request((2, 3, 4)))

    assert returned == []


def test_run_batch_does_not_eject_when_stopped() -> None:
    worker = ScanWorker()
    service = _BatchService(cancel_before=3)
    worker._service = service  # type: ignore[assignment]

    worker.run_batch(_batch_request((2, 3, 4)))

    assert service.eject_calls == []


def test_run_batch_does_not_eject_on_error() -> None:
    worker = ScanWorker()
    service = _BatchService(fail_on=3)
    worker._service = service  # type: ignore[assignment]

    worker.run_batch(_batch_request((2, 3, 4)))

    assert service.eject_calls == []


def test_run_batch_scans_an_explicit_frame_subset() -> None:
    worker = ScanWorker()
    service = _BatchService()
    worker._service = service  # type: ignore[assignment]

    worker.run_batch(_batch_request((1, 2, 4, 6)))

    assert service.frames == [1, 2, 4, 6]
    assert service.written_seqs == [1, 2, 4, 6]


def test_run_batch_applies_per_frame_windows_falling_back_to_base() -> None:
    worker = ScanWorker()
    service = _BatchService()
    worker._service = service  # type: ignore[assignment]
    w2 = (0.1, 0.1, 0.5, 0.5)
    w4 = (0.2, 0.2, 0.6, 0.6)

    worker.run_batch(_batch_request((2, 3, 4), frame_windows={2: w2, 4: w4}))

    assert service.windows == [w2, None, w4]  # frame 3 has no window → base (None)


class _FakeRollSession:
    def __init__(self, *, slots_seen: list, open_error: Exception | None = None, cancel_at: int | None = None) -> None:
        self.slots_seen = slots_seen
        self.offsets: dict[int, float] = {}
        self.closed = False
        self._cancel_at = cancel_at
        self._open_error = open_error

    def set_offset(self, slot: int, offset: float) -> None:
        self.offsets[slot] = offset

    def preview(
        self, slots: Iterable[int], *, cancel: threading.Event, progress: Callable[..., None] | None = None
    ) -> Iterator[RollPreview]:
        for slot in slots:
            if self._cancel_at == slot:
                cancel.set()
                return
            self.slots_seen.append(slot)
            yield RollPreview(slot=slot, rgb=object(), offset=self.offsets.get(slot, 0.0))

    def close(self) -> None:
        self.closed = True


class _RollService:
    def __init__(self, *, session: _FakeRollSession | None = None, open_error: Exception | None = None) -> None:
        self.session = session or _FakeRollSession(slots_seen=[])
        self._open_error = open_error

    def open_roll(self, device, *, dpi, film_format=None, film_type="negative"):
        if self._open_error is not None:
            raise self._open_error
        self.dpi = dpi
        self.film_format = film_format
        return self.session


def _roll_request(slots=(1, 2, 3), offsets=None) -> RollPreviewRequest:
    caps = ScannerCapabilities(
        ir_channel=False,
        supported_dpi=(1000,),
        supported_depths=(8,),
        sources=(ScanMode.NEGATIVE,),
        max_area_mm=(25.0, 38.0),
        adapter_frame_capacity=len(slots),
    )
    device = ScannerDevice(id="coolscan3:test", vendor="Nikon", model="LS-50", capabilities=caps)
    return RollPreviewRequest(device=device, slots=tuple(slots), dpi=1000, offsets=offsets or {})


def test_run_roll_preview_emits_one_result_per_slot_then_finishes() -> None:
    worker = ScanWorker()
    service = _RollService()
    worker._service = service  # type: ignore[assignment]
    previews: list = []
    done: list = []
    _finished, cancelled, errors = _terminal_outcomes(worker)
    worker.roll_preview_ready.connect(previews.append)
    worker.roll_preview_finished.connect(lambda: done.append(True))

    worker.run_roll_preview(_roll_request())

    assert [p.slot for p in previews] == [1, 2, 3]
    assert done == [True]
    assert cancelled == [] and errors == []
    assert service.session.closed is True
    assert worker._scanning is False


def test_run_roll_preview_applies_offsets_before_previewing() -> None:
    worker = ScanWorker()
    service = _RollService()
    worker._service = service  # type: ignore[assignment]

    worker.run_roll_preview(_roll_request(offsets={2: 0.25}))

    assert service.session.offsets == {2: 0.25}


def test_run_roll_preview_cancel_stops_the_strip() -> None:
    worker = ScanWorker()
    session = _FakeRollSession(slots_seen=[], cancel_at=3)
    service = _RollService(session=session)
    worker._service = service  # type: ignore[assignment]
    done: list = []
    _finished, cancelled, errors = _terminal_outcomes(worker)
    worker.roll_preview_finished.connect(lambda: done.append(True))

    worker.run_roll_preview(_roll_request())

    assert session.slots_seen == [1, 2]
    assert cancelled == [None]
    assert done == [] and errors == []


def test_run_roll_preview_reports_a_failure_to_open_the_strip() -> None:
    worker = ScanWorker()
    worker._service = _RollService(open_error=RuntimeError("no film"))  # type: ignore[assignment]
    done: list = []
    _finished, cancelled, errors = _terminal_outcomes(worker)
    worker.roll_preview_finished.connect(lambda: done.append(True))

    worker.run_roll_preview(_roll_request())

    assert errors == ["no film"]
    assert done == [] and cancelled == []


def test_run_roll_preview_closes_the_session_when_a_slot_raises() -> None:
    class _Exploding(_FakeRollSession):
        def preview(
            self, slots: Iterable[int], *, cancel: threading.Event, progress: Callable[..., None] | None = None
        ) -> Iterator[RollPreview]:
            yield RollPreview(slot=1, rgb=object())
            raise RuntimeError("transport died")

    session = _Exploding(slots_seen=[])
    worker = ScanWorker()
    worker._service = _RollService(session=session)  # type: ignore[assignment]
    _finished, _cancelled, errors = _terminal_outcomes(worker)

    worker.run_roll_preview(_roll_request())

    assert errors == ["transport died"]
    assert session.closed is True


# ── a batch that names no frames ──────────────────────────────────────────


def test_a_batch_with_no_frames_scans_every_frame_on_the_film() -> None:
    """A transport that measures the film has no frame range, so an empty request means all."""
    worker = ScanWorker()
    service = _BatchService(detected=3)
    worker._service = service
    done: list[list] = []
    worker.batch_finished.connect(done.append)

    worker.run_batch(_batch_request(frames=(), film_format="66"))

    assert service.frames == [1, 2, 3]
    assert service.detect_calls == ["66"]
    assert len(done[0]) == 3


def test_a_batch_with_no_frames_on_bare_film_is_an_error() -> None:
    worker = ScanWorker()
    worker._service = _BatchService(detected=0)
    _finished, _cancelled, errors = _terminal_outcomes(worker)

    worker.run_batch(_batch_request(frames=()))

    assert errors and "No frames were detected" in errors[0]


def test_a_named_frame_list_never_measures_the_film() -> None:
    worker = ScanWorker()
    service = _BatchService()
    worker._service = service

    worker.run_batch(_batch_request(frames=(2, 4)))

    assert service.frames == [2, 4]
    assert service.detect_calls == []


def test_batch_progress_names_the_frame_and_its_position() -> None:
    """A global percentage says nothing about how much film is left in the run."""
    worker = ScanWorker()
    worker._service = _BatchService()  # type: ignore[assignment]
    seen: list[tuple[float, str]] = []
    worker.progress.connect(lambda fraction, phase: seen.append((fraction, phase)))

    worker.run_batch(_batch_request(frames=(2, 3, 4)))

    assert [phase for _fraction, phase in seen] == [
        "Frame 1 of 3 — Scanning",
        "Frame 2 of 3 — Scanning",
        "Frame 3 of 3 — Scanning",
    ]
    assert [fraction for fraction, _phase in seen] == pytest.approx([1 / 3, 2 / 3, 1.0])


def test_the_batch_logs_the_offset_each_frame_was_scanned_at(caplog) -> None:
    """Whether a per-frame correction reached the scan must be answerable from the log."""
    import logging

    worker = ScanWorker()
    service = _BatchService()
    worker._service = service  # type: ignore[assignment]
    req = BatchRequest(
        device_id="coolscan3:test",
        params=ScanParams(dpi=4_000, depth=16, capture_ir=False, frame_offset_mm=1.0),
        output_folder="/tmp",
        filename_pattern='scan-{{ "%03d" % seq }}',
        output_format="TIFF",
        frames=(1, 2),
        frame_offsets={2: -0.5},
    )

    with caplog.at_level(logging.INFO):
        worker.run_batch(req)

    assert "Batch frame 1 at +1.00 mm" in caplog.text
    assert "Batch frame 2 at +0.50 mm" in caplog.text


class _MeterService:
    def __init__(self, *, error: Exception | None = None, cancel: bool = False) -> None:
        self.error = error
        self.cancel = cancel
        self.calls: list[tuple[str, ScanParams]] = []

    def meter(self, device_id, params, progress, cancel):
        self.calls.append((device_id, params))
        progress(0.5, "Metering")
        if self.cancel:
            cancel.set()
        if self.error is not None:
            raise self.error
        return {"red": 11, "green": 22, "blue": 33}


def _meter_worker(service: _MeterService) -> tuple[ScanWorker, list, list, list]:
    worker = ScanWorker()
    worker._service = service  # type: ignore[assignment]
    metered: list = []
    errors: list[str] = []
    cancelled: list = []
    worker.exposure_metered.connect(lambda exposures, frame: metered.append((exposures, frame)))
    worker.meter_error.connect(errors.append)
    worker.cancelled.connect(lambda: cancelled.append(None))
    return worker, metered, errors, cancelled


def test_run_meter_meters_the_frame_where_the_batch_would_scan_it() -> None:
    service = _MeterService()
    worker, metered, errors, _ = _meter_worker(service)
    params = ScanParams(dpi=4000, depth=16, capture_ir=False, frame=3, frame_offset_mm=1.0)

    worker.run_meter(MeterRequest(device_id="nk:1", params=params, frame_offset_modifier_mm=0.5, frame_offsets={3: 0.25}))

    device_id, sent = service.calls[0]
    assert (device_id, sent.frame, sent.frame_offset_mm) == ("nk:1", 3, 1.0 + 2 * 0.5 + 0.25)
    assert metered == [({"red": 11, "green": 22, "blue": 33}, 3)]
    assert errors == []
    assert worker._scanning is False


def test_run_meter_reports_a_failure() -> None:
    worker, metered, errors, _ = _meter_worker(_MeterService(error=RuntimeError("no film")))

    worker.run_meter(MeterRequest(device_id="nk:1", params=ScanParams(dpi=4000, depth=16, capture_ir=False, frame=2)))

    assert metered == []
    assert errors == ["no film"]


def test_run_meter_cancelled_mid_run_keeps_nothing() -> None:
    worker, metered, errors, cancelled = _meter_worker(_MeterService(cancel=True))

    worker.run_meter(MeterRequest(device_id="nk:1", params=ScanParams(dpi=4000, depth=16, capture_ir=False, frame=2)))

    assert (metered, errors, cancelled) == ([], [], [None])


def test_a_refused_prescan_does_not_leave_a_request_prepared() -> None:
    from negpy.desktop.workers.scan_worker import PrescanRequest

    worker = ScanWorker()
    worker.prepare_scan()
    worker.run_prescan(PrescanRequest(device_id="dev", prescan_dpi=0))
    worker.prepare_scan()  # raises while a stale request is still prepared


def test_prescan_asks_the_backend_for_a_prescan() -> None:
    from negpy.desktop.workers.scan_worker import PrescanRequest

    seen: list[ScanParams] = []

    class _PrescanService:
        def run_scan(self, device_id, params, progress, cancel):
            seen.append(params)
            return object()

    worker = ScanWorker()
    worker._service = _PrescanService()  # type: ignore[assignment]
    worker.run_prescan(PrescanRequest(device_id="dev", prescan_dpi=900))

    assert len(seen) == 1
    assert seen[0].prescan is True
    assert seen[0].dpi == 900
    assert seen[0].window is None
    assert seen[0].capture_ir is False
