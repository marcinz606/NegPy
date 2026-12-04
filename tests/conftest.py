import ast
import os
from pathlib import Path

import pytest

# Configure headless mode for CI/CD
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["XDG_RUNTIME_DIR"] = "/tmp/runtime-runner"


def pytest_addoption(parser: pytest.Parser) -> None:
    g = parser.getgroup("metrics", "negpy performance metrics export")
    g.addoption(
        "--metrics-out",
        action="store",
        default=None,
        help="Write session metrics to this JSON path (overrides NEGPY_METRICS_OUT if set as non-empty).",
    )


@pytest.fixture(scope="session", autouse=True)
def qapp():
    from PyQt6.QtWidgets import QApplication
    import sys

    app = QApplication.instance()
    if not app:
        # rendercanvas forces xcb at import on Wayland, which would open real windows.
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        app = QApplication(sys.argv)
    yield app
    app.quit()
    app.processEvents()


@pytest.fixture(autouse=True)
def _own_camera_files(monkeypatch, tmp_path):
    """The camera driver publishes its live frame and settings into the system temp folder, where a
    running NegPy session reads them; a test writes its own copies instead."""
    import negpy.desktop.view.sidebar.scanlight as scanlight
    import negpy.infrastructure.capture.gphoto as gphoto

    settings, jpeg = str(tmp_path / "negpy_scanlight_settings.json"), str(tmp_path / "negpy_scanlight_live.jpg")
    monkeypatch.setattr(gphoto, "default_settings_path", lambda: settings)
    monkeypatch.setattr(gphoto, "default_jpeg_path", lambda: jpeg)
    monkeypatch.setattr(scanlight, "default_settings_path", lambda: settings)


@pytest.fixture(autouse=True)
def _fresh_base_reads():
    """The base-read cache is process-wide and keyed by source hash, which tests reuse across images."""
    from negpy.services.rendering import base_read

    base_read.clear()
    yield
    base_read.clear()


# Off before any test module imports negpy, so configs built at import time (the
# default workspace) are upstream's too.
import negpy.edition as _negpy_edition  # noqa: E402

_negpy_edition.BW_ONLY = False


@pytest.fixture(autouse=True)
def _edition(request, monkeypatch):
    """B&W fork: the upstream tests still check the color and slide code the fork carries,
    so the B&W lock is off unless a test is marked bw_edition."""
    import negpy.edition

    monkeypatch.setattr(negpy.edition, "BW_ONLY", request.node.get_closest_marker("bw_edition") is not None)


@pytest.fixture(autouse=True)
def _no_update_check(monkeypatch):
    """A panel starts a GitHub release check on construction; a live socket thread outlives
    the test that built it and crashes Qt in a later one."""
    monkeypatch.setattr("negpy.desktop.view.widgets.update_dialog.find_update", lambda *a, **k: None)


@pytest.fixture
def top_level_show_spy(qapp):
    """Record widgets exposed as unowned top-level windows during construction."""
    from PyQt6.QtCore import QEvent, QObject
    from PyQt6.QtWidgets import QWidget

    class _Spy(QObject):
        def __init__(self):
            super().__init__()
            self.events: list[tuple[str, str]] = []

        def eventFilter(self, a0, a1) -> bool:
            if a1 is not None and a1.type() == QEvent.Type.Show and isinstance(a0, QWidget) and a0.isWindow() and a0.parentWidget() is None:
                self.events.append((type(a0).__name__, a0.objectName()))
            return False

    spy = _Spy()
    qapp.installEventFilter(spy)
    yield spy
    qapp.removeEventFilter(spy)


class FakeRepo:
    """Real global-setting storage; everything else a sidebar pokes (flat-field profiles,
    presets, …) falls through to a MagicMock."""

    def __init__(self, **data):
        from unittest.mock import MagicMock

        self._mock = MagicMock()
        self.data = dict(data)

    def get_global_setting(self, key, default=None):
        return self.data.get(key, default)

    def save_global_setting(self, key, value):
        self.data[key] = value

    def __getattr__(self, name):
        return getattr(self._mock, name)


class FakeController:
    """For panels too big for the plain MagicMock idiom: ControlsPanel and FileBrowser connect
    to real signals and hand real models to Qt, which a bare mock can't satisfy."""

    def __init__(self, repo=None):
        from unittest.mock import MagicMock

        from negpy.desktop.session import AppState

        self._mock = MagicMock()
        self.state = AppState()
        self.session = self._mock.session
        self.session.repo = repo if repo is not None else FakeRepo()
        self.session.state = self.state
        self.config_updated = self._mock.config_updated
        self.image_updated = self._mock.image_updated
        self.tool_sync_requested = self._mock.tool_sync_requested
        self.thumbnail_refresh_running = False

    def half_frame_mode_for_roll(self, roll_id):
        if roll_id:
            by_roll = self.session.repo.get_global_setting("half_frame_mode_by_roll", default=None) or {}
            return bool(by_roll.get(roll_id, False))
        return bool(self.session.repo.get_global_setting("half_frame_mode", False))

    def rgb_scan_mode_for_roll(self, roll_id):
        by_roll = self.session.repo.get_global_setting("rgbscan_mode_by_roll", default=None) or {}
        if roll_id and roll_id in by_roll:
            return bool(by_roll[roll_id])
        return bool(self.session.repo.get_global_setting("rgbscan_mode", False))

    def launch_recipe_for(self, path):
        return None

    def current_launch_recipe(self):
        return None

    def __getattr__(self, name):
        return getattr(self._mock, name)


def dialog_classes() -> list[tuple[Path, ast.ClassDef]]:
    view = Path(__file__).resolve().parents[1] / "negpy" / "desktop" / "view"
    found = []
    for path in sorted(view.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef) and any(
                (base.id if isinstance(base, ast.Name) else getattr(base, "attr", "")) == "QDialog" for base in node.bases
            ):
                found.append((path, node))
    return found


@pytest.hookimpl(hookwrapper=True, trylast=True)
def pytest_runtestloop(session):
    """Stop background threads before pytest-cov generates its coverage report.

    trylast=True means this wrapper's post-yield runs *before* pytest-cov's,
    giving us a window to quit Qt threads and destroy the wgpu device before
    GC destroys the Qt thread wrappers — preventing the SIGABRT on CI.
    """
    yield
    try:
        from PyQt6.QtWidgets import QApplication

        app = QApplication.instance()
        if app:
            app.quit()
            app.processEvents()
    except Exception:
        pass
    try:
        from negpy.infrastructure.gpu.device import GPUDevice

        GPUDevice.destroy_singleton()
    except Exception:
        pass
