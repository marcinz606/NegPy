import ast
import os
from pathlib import Path

import pytest

# Configure headless mode for CI/CD
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["XDG_RUNTIME_DIR"] = "/tmp/runtime-runner"

# Before any test module: PyQt adds Qt.mightBeRichText with QtGui, but not once a member of Qt has been read.
import PyQt6.QtGui  # noqa: E402, F401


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
    from PyQt6 import sip
    from PyQt6.QtCore import QThreadPool
    from PyQt6.QtWidgets import QApplication
    import sys

    app = QApplication.instance()
    if not app:
        # rendercanvas forces xcb at import on Wayland, which would open real windows.
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        app = QApplication(sys.argv)
    from negpy.desktop.view.styles.icons import load_icons

    load_icons()
    yield app
    app.quit()
    app.processEvents()
    # With the app, PyQt deletes the signals of a job that still runs in the pool. The events above can start one.
    QThreadPool.globalInstance().waitForDone()
    # As main() does on quit: PyQt's exit cleanup crashes when deleting a leftover window runs Python code.
    for widget in [w for w in app.topLevelWidgets() if w.parent() is None and sip.ispyowned(w)]:
        if not sip.isdeleted(widget):
            sip.delete(widget)
    # An interrupted run comes here after the run loop hook, and the events above can open a new device.
    from negpy.infrastructure.gpu.device import GPUDevice

    GPUDevice.destroy_singleton()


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
    """Destroys the wgpu device before pytest-cov writes its report (trylast puts this ahead of it):
    a device that is alive when GC destroys the Qt thread wrappers aborts the process on CI.
    No Qt events run here: a pending timer can reach a window that ``qapp`` has deleted."""
    yield
    try:
        from negpy.infrastructure.gpu.device import GPUDevice

        GPUDevice.destroy_singleton()
    except Exception:
        pass


def shut_window(window, controller) -> None:
    """Ends a test's MainWindow with its threads and timers."""
    from PyQt6 import sip
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication

    window.close()
    # Not `cleanup`, which destroys the GPU device for the tests after this one.
    for name, thread in vars(controller).items():
        if name.endswith("_thread") and thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()
    for owner in (controller, *QApplication.allWidgets()):
        for timer in vars(owner).values():
            if isinstance(timer, QTimer) and not sip.isdeleted(timer):
                timer.stop()
    sip.delete(window)
