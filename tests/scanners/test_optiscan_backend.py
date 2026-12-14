"""OptiscanBackend against a stand-in for OptiScan's HTTP service (no scanner, no USB)."""

from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest
import tifffile

from negpy.infrastructure.scanners.base import ScannerUnavailable, TransientScanError
from negpy.infrastructure.scanners.optiscan_backend import DEVICE_ID, OptiscanBackend
from negpy.infrastructure.scanners.params import MultiExposureMode, ScanParams

#: Five frames found: window 6 of the holder is empty.
PLAN = {
    "name": "20261213-192955",
    "frames": [{"number": n, "advised": 3.0 + n / 10, "window": [0, 1, 0, 1]} for n in range(1, 6)],
    "mirror": True,
}


class FakeOptiscan:
    """What the adapter sees of OptiScan: a station that runs one job at a time, a plan and negatives."""

    def __init__(self) -> None:
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.connected = False
        self.holder: bool | None = None
        self.folder: str | None = None
        self.error: dict[str, str] | None = None
        self.busy_polls = 0  # snapshots that still report the job as running
        self.busy_name: str | None = None
        self.refuse_busy = False
        self.fail_job: str | None = None
        self.scans = 0

    def snapshot(self) -> dict[str, Any]:
        busy = None
        if self.busy_polls > 0:
            self.busy_polls -= 1
            busy = self.busy_name
        return {
            "connected": self.connected,
            "busy": busy,
            "holder": self.holder,
            "folder": self.folder,
            "error": None if busy else self.error,
            "message": "",
            "activity": {"text": "Scanning frame 3"} if busy else None,
            "pass": {"got": 50, "total": 100} if busy else None,
        }

    def post(self, name: str, body: dict[str, Any]) -> int:
        self.posts.append((name, body))
        if name == "new-strip":
            return 200
        if name == "cancel":
            self.busy_polls = 0
            self.error = {"kind": "stopped", "text": "Stopped."}
            return 200
        if self.refuse_busy:
            return 409
        self.error = None
        if self.fail_job == name:
            self.error = {"kind": "usb", "text": f"{name} failed"}
        elif name == "connect":
            self.connected = True
        elif name == "prepare":
            self.connected, self.holder = True, True
        elif name == "scan":
            self.folder = f"/scans/{PLAN['name']}"
        elif name == "frames":
            self.scans += 1
            self.folder = f"/scans/20261213-1930{self.scans:02d}"
        elif name == "eject":
            self.holder = False
        self.busy_name, self.busy_polls = name, 2
        return 202

    def negative(self, scan: str, frame: int) -> tuple[int, bytes]:
        if frame not in {f["number"] for f in PLAN["frames"]}:
            return 404, json.dumps({"error": f"no frame {frame}"}).encode()
        rgb = np.full((24, 36, 3), 1000 * frame, dtype=np.uint16)
        out = io.BytesIO()
        tifffile.imwrite(out, rgb)
        return 200, out.getvalue()


@pytest.fixture
def optiscan(monkeypatch: pytest.MonkeyPatch):
    fake = FakeOptiscan()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def _send(self, status: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/api/scanner":
                return self._send(200, json.dumps(fake.snapshot()).encode())
            if url.path == "/api/scanner/plan":
                return self._send(200, json.dumps(PLAN).encode())
            if url.path == "/api/scanner/negative":
                status, body = fake.negative(query["scan"], int(query["frame"]))
                return self._send(status, body, "image/tiff" if status == 200 else "application/json")
            self._send(404, b"{}")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            name = self.path.rsplit("/", 1)[-1]
            status = fake.post(name, body)
            self._send(status, json.dumps(fake.snapshot()).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr("negpy.infrastructure.scanners.optiscan_backend._POLL_INTERVAL_S", 0.0)
    try:
        backend = OptiscanBackend(base_url=f"http://127.0.0.1:{server.server_address[1]}")
        yield fake, backend
    finally:
        server.shutdown()
        server.server_close()


def _params(**kw: Any) -> ScanParams:
    return ScanParams(**{"dpi": 3600, "depth": 16, "capture_ir": False, **kw})


def test_unreachable_service_names_the_way_to_start_it() -> None:
    with pytest.raises(ScannerUnavailable, match="OptiScan"):
        OptiscanBackend(base_url="http://127.0.0.1:9")


def test_list_devices_connects_once_and_shows_the_135(optiscan) -> None:
    fake, backend = optiscan
    devices = backend.list_devices()
    assert [d.id for d in devices] == [DEVICE_ID]
    caps = devices[0].capabilities
    assert caps.adapter_frame_capacity == 6 and caps.can_eject and not caps.ir_channel
    assert caps.supported_dpi == (1800, 3600, 7200) and caps.strip_pass
    assert [name for name, _ in fake.posts] == ["connect"]


def test_roll_preview_loads_the_holder_makes_one_pass_and_cuts_six_slots(optiscan) -> None:
    fake, backend = optiscan
    roll = backend.open_roll(backend.list_devices()[0], dpi=300)
    previews = list(roll.preview(range(1, 7), cancel=threading.Event()))
    assert [p.slot for p in previews] == [1, 2, 3, 4, 5, 6]
    assert all(p.rgb is not None and p.rgb.dtype == np.uint16 for p in previews[:5])
    assert previews[5].rgb is None and previews[5].error
    assert [name for name, _ in fake.posts] == ["connect", "prepare", "new-strip", "scan"]
    assert fake.posts[-1][1] == {"dpi": 300, "exposure": 1}  # no side: OptiScan uses the side chosen there


@pytest.mark.parametrize(
    ("dpi", "mode", "ultra", "half", "colours"),
    [
        (3600, MultiExposureMode.OFF, False, False, False),
        (1800, MultiExposureMode.ADAPTIVE, False, True, True),
        (7200, MultiExposureMode.ADAPTIVE, True, False, False),  # OptiScan joins passes at 5184 px only
    ],
)
def test_scan_asks_for_one_frame_at_its_advised_exposure(optiscan, dpi, mode, ultra, half, colours) -> None:
    fake, backend = optiscan
    backend.list_devices()
    seen: list[tuple[float, str]] = []
    result = backend.scan(
        DEVICE_ID, _params(dpi=dpi, frame=3, multi_exposure_mode=mode), lambda f, p="": seen.append((f, p)), threading.Event()
    )
    name, body = fake.posts[-1]
    assert name == "frames"
    assert body["name"] == PLAN["name"] and body["ultra"] is ultra and body["half"] is half
    assert [f["exposure"] for f in body["frames"]] == [0, 0, 3.3, 0, 0]
    assert all(f["colours"] is colours for f in body["frames"])
    assert result.rgb.dtype == np.uint16 and int(result.rgb[0, 0, 0]) == 3000
    assert result.dpi == dpi and result.ir is None
    assert (0.5, "Scanning frame 3") in seen


def test_preview_is_made_once_for_a_batch(optiscan) -> None:
    fake, backend = optiscan
    backend.list_devices()
    for frame in (1, 2):
        backend.scan(DEVICE_ID, _params(frame=frame), None, threading.Event())
    assert [name for name, _ in fake.posts].count("scan") == 1
    assert backend.detect_frames(DEVICE_ID) == 5


def test_a_frame_the_preview_did_not_find_is_refused(optiscan) -> None:
    _fake, backend = optiscan
    backend.list_devices()
    with pytest.raises(RuntimeError, match="window 6"):
        backend.scan(DEVICE_ID, _params(frame=6), None, threading.Event())


def test_busy_service_is_transient(optiscan) -> None:
    fake, backend = optiscan
    backend.list_devices()
    fake.refuse_busy = True
    with pytest.raises(TransientScanError):
        backend.scan(DEVICE_ID, _params(frame=1), None, threading.Event())


def test_failed_job_reports_optiscans_text(optiscan) -> None:
    fake, backend = optiscan
    backend.list_devices()
    fake.fail_job = "frames"
    with pytest.raises(RuntimeError, match="frames failed"):
        backend.scan(DEVICE_ID, _params(frame=1), None, threading.Event())


def test_cancel_stops_the_job_in_optiscan(optiscan) -> None:
    fake, backend = optiscan
    backend.list_devices()
    backend.preview(None, threading.Event())
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RuntimeError, match="cancelled"):
        backend.scan(DEVICE_ID, _params(frame=1), None, cancel)
    assert "cancel" in [name for name, _ in fake.posts]


def test_eject_drops_the_preview(optiscan) -> None:
    fake, backend = optiscan
    backend.list_devices()
    backend.scan(DEVICE_ID, _params(frame=1), None, threading.Event())
    assert backend.eject(DEVICE_ID) is True
    fake.holder = True  # the next strip pushed in
    backend.scan(DEVICE_ID, _params(frame=2), None, threading.Event())
    assert [name for name, _ in fake.posts].count("scan") == 2
