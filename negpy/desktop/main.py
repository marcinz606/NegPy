from negpy.kernel.system.i18n import DARKROOM, configure, install_qt_translations, language, tr
import locale
import os
import sys

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, Qt, QThreadPool, QTimer, qInstallMessageHandler
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QAbstractButton, QAbstractSpinBox, QApplication, QComboBox, QProxyStyle, QStyle, QWidget

from negpy.features.flatfield.logic import set_gain_provider
from negpy.desktop.view.styles.theme import DEFAULT_SCHEME, use_scheme
from negpy.features.geometry.orient import use_saved_orient_model
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.services.assets.migrations.bounds import migrate_stale_frame_bounds
from negpy.services.assets.migrations.capture_labels import migrate_capture_labels
from negpy.services.assets.migrations.cast_removal import migrate_legacy_slide_cast_removal
from negpy.services.assets.crosstalk import CrosstalkProfiles
from negpy.services.assets.flatfield import FlatFieldProfiles
from negpy.services.assets.migrations.flatfield import migrate_legacy_flatfield_profiles
from negpy.services.assets.migrations.flatfield_layout import migrate_flatfield_sensor_layout
from negpy.services.assets.gear import GearProfiles
from negpy.services.assets.migrations.gear_presets import migrate_gear_presets
from negpy.services.assets.migrations.normalization_roll import migrate_legacy_normalization_rolls
from negpy.services.assets.migrations.positive_auto import migrate_auto_meter_for_positive_frames
from negpy.services.assets.migrations.roll_names import migrate_roll_names
from negpy.services.assets.migrations.source_color import migrate_bw_source_color
from negpy.services.assets.migrations.roll_fields import (
    migrate_auto_crop_roll_locks,
    migrate_baseline_card_split,
    migrate_cast_removal_to_frames,
    migrate_crop_to_frames,
    migrate_film_card_source_encoding,
    migrate_linear_raw_card_split,
    migrate_new_roll_field_locks,
    migrate_drop_section_pushes,
    migrate_points_to_frames,
)
from negpy.services.assets.migrations.white_balance_setup import migrate_white_balance_to_setup
from negpy.kernel.system.config import APP_CONFIG, BASE_USER_DIR
from negpy.kernel.system.logging import get_logger, setup_logging
from negpy.kernel.system.override import apply as apply_override
from negpy.kernel.system.override import apply_stored as apply_stored_override
from negpy.kernel.system.override import load_or_create as load_override
from negpy.kernel.system.paths import get_resource_path

logger = get_logger(__name__)

# qtawesome paints toolbar icons into a null pixmap when a button is asked to render
# before its first layout has given it valid geometry, for example while the startup
# "Restore Session" dialog spins a modal loop. The paint is harmless, but Qt emits a
# fixed cascade of QPainter warnings. Drop exactly that cascade and forward every other
# Qt message to stderr unchanged.
_PAINTER_NOISE = (
    "QPainter::begin: Paint device returned engine == 0",
    "QPainter::save: Painter not active",
    "QPainter::setPen: Painter not active",
    "QPainter::setWorldTransform: Painter not active",
    "QPainter::setOpacity: Painter not active",
    "QPainter::setFont: Painter not active",
    "QPainter::setBrush: Painter not active",
    "QPainter::setClipRect: Painter not active",
    "QPainter::translate: Painter not active",
    "QPainter::setRenderHint: Painter must be active to set rendering hints",
    "QPainter::pen: Painter not active",
    "QPainter::fillPath: Painter not active",
    "QPainter::restore: Unbalanced save/restore",
)


def _filter_qt_messages(mode, context, message: str) -> None:
    if message.startswith(_PAINTER_NOISE):
        return
    sys.stderr.write(message + "\n")


class AppEventFilter(QObject):
    """The app-wide event rules, in one filter so each event crosses into Python once. Combo and
    spin boxes never take the wheel, every tooltip is markup and shows in NegPy's own window
    (``widgets/tooltip.py``), an icon-only button takes its tooltip's first clause as its
    accessible name, and a macOS window takes the theme's background (``mac_window``)."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        from negpy.desktop.view.widgets.tooltip import Tooltips

        self._tooltips = Tooltips(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if self._tooltips.handle(kind, obj, event):
            return True
        if kind == QEvent.Type.Show and isinstance(obj, QWidget):
            from negpy.desktop.view.mac_window import paint_window_background

            paint_window_background(obj)
            return False
        if kind == QEvent.Type.Wheel and isinstance(obj, (QComboBox, QAbstractSpinBox)):
            event.ignore()
            return True
        if kind == QEvent.Type.ToolTipChange and isinstance(obj, QWidget):
            from negpy.desktop.view.styles.templates import accessible_name_from_tooltip, wrap_tooltip

            tip = obj.toolTip()
            if tip and not tip.startswith("<qt>"):
                obj.setToolTip(wrap_tooltip(tip))
            elif tip and isinstance(obj, QAbstractButton) and not obj.text():
                obj.setAccessibleName(accessible_name_from_tooltip(tip))
        return False


class _AppStyle(QProxyStyle):
    """Fusion with a longer tooltip hover delay — the default 700 ms pops tooltips
    the moment the cursor crosses a toolbar, which reads as noise — and no mnemonic
    underlines on macOS, where they mark a key that does nothing."""

    _TOOLTIP_WAKEUP_MS = 900

    def drawPrimitive(self, element, option, painter, widget=None):
        if element == QStyle.PrimitiveElement.PE_IndicatorDockWidgetResizeHandle:
            return
        super().drawPrimitive(element, option, painter, widget)

    def drawControl(self, element, option, painter, widget=None):
        if element == QStyle.ControlElement.CE_Splitter:
            return
        super().drawControl(element, option, painter, widget)

    def styleHint(self, hint, option=None, widget=None, returnData=None):
        if hint == QStyle.StyleHint.SH_ToolTip_WakeUpDelay:
            return self._TOOLTIP_WAKEUP_MS
        if hint == QStyle.StyleHint.SH_Button_FocusPolicy:
            # QAbstractButton reads this once, at construction. Click focus would leave the
            # sheet's focus border on every button the user last pressed, which reads as a
            # toggle stuck on; tabbing still reaches them.
            return int(Qt.FocusPolicy.TabFocus.value)
        if hint == QStyle.StyleHint.SH_UnderlineShortcut and sys.platform == "darwin":
            # Qt's own standard-button text carries the mnemonic ("&Yes"), but macOS has no mnemonic
            # convention, so QKeySequence::mnemonic() returns empty there and nothing is ever bound.
            # The native style answers this hint false and draws no underline, while Fusion, which we
            # force for the dark theme, answers true. The result is an underlined Y on a button no
            # key press can reach. Windows and Linux keep theirs, where Alt+letter does work.
            return 0
        return super().styleHint(hint, option, widget, returnData)


def _install_exception_hook() -> None:
    """Log every unhandled exception — especially ones raised inside a Qt slot — to the file log and
    show a non-fatal notice, instead of letting PyQt call qFatal() and abort with a native crash
    report that hides the Python traceback. This is what surfaces user-side bugs we can't reproduce
    (e.g. the Big Scanlight calibration crash): the traceback lands in negpy.log for them to attach."""

    from PyQt6.QtCore import QObject, pyqtSignal

    class _Notice(QObject):
        # Built on the GUI thread, so an emit from a worker thread queues the dialog there.
        show = pyqtSignal(str)

    notice = _Notice()
    notice.show.connect(_show_error_notice)

    def _hook(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        logger.critical("Unhandled exception", exc_info=(exc_type, exc_value, exc_tb))
        try:
            from PyQt6.QtWidgets import QApplication

            # Startup work runs before QApplication exists, and constructing a widget
            # without one makes Qt call qFatal() — an abort at the C level, with no Python
            # exception to catch, that buries the real failure under a complaint about
            # widgets. Print the traceback instead; there is no UI to notify yet.
            if QApplication.instance() is None:
                sys.__excepthook__(exc_type, exc_value, exc_tb)
                return

            notice.show.emit(f"{exc_type.__name__}: {exc_value}")
        except Exception:
            logger.warning("could not show the error dialog", exc_info=True)

    sys.excepthook = _hook


def _create_app(argv: list[str]) -> QApplication:
    """The application, with C number formatting kept at a decimal point.

    Qt adopts the desktop's region on construction, and libgphoto2 prints and parses its shutter
    and aperture labels in it. Qt's own text follows QLocale, which this leaves alone."""
    app = QApplication(argv)
    locale.setlocale(locale.LC_NUMERIC, "C")
    return app


def _show_error_notice(error: str) -> None:
    from PyQt6.QtWidgets import QMessageBox

    QMessageBox.critical(
        None,
        tr("NegPy Hit an Error"),
        tr(
            "Something went wrong and was logged:\n\n{error}\n\nThe app kept running. If it keeps happening, please attach the log file ({value}) to a bug report on GitHub.",
            error=error,
            value=os.path.join(BASE_USER_DIR, "negpy.log"),
        ),
    )


class UserDirectoryError(Exception):
    """NegPy has nowhere to keep its databases, caches and presets.

    Raised instead of the bare OSError so the startup path can say which directory it
    could not create and what to do about it, rather than aborting on a makedirs
    traceback the user cannot act on (issue #651).
    """

    def __init__(self, failed_dir: str, cause: OSError) -> None:
        self.failed_dir = failed_dir
        env_override = os.environ.get("NEGPY_USER_DIR")
        lines = [
            "NegPy could not create the directory it keeps its data in:",
            f"    {failed_dir}",
            f"    {cause.strerror or cause} (errno {cause.errno})",
        ]
        if env_override:
            lines += [
                "",
                f"NEGPY_USER_DIR is set to {env_override!r}, which is where that path comes from.",
                "It must be an absolute path on this machine that you can write to. If it came",
                "from .env.local, note that make does not expand ~ or $HOME — use $(HOME).",
            ]
        else:
            lines += [
                "",
                "Set NEGPY_USER_DIR to a directory you can write to, to start somewhere else.",
            ]
        super().__init__("\n".join(lines))


def _bootstrap_environment() -> None:
    """Ensure user directories exist."""
    dirs = [
        BASE_USER_DIR,
        APP_CONFIG.presets_dir,
        APP_CONFIG.cache_dir,
        APP_CONFIG.user_icc_dir,
        APP_CONFIG.crosstalk_dir,
        APP_CONFIG.sensor_dir,
        APP_CONFIG.gear_dir,
        APP_CONFIG.default_export_dir,
    ]
    for d in dirs:
        try:
            os.makedirs(d, exist_ok=True)
        except OSError as e:
            raise UserDirectoryError(d, e) from e
    CrosstalkProfiles.ensure_user_dir()
    GearProfiles.ensure_user_dir()


def _run_headless_render(launch, override_cfg) -> int:
    """``--render``: no window, no hand-off, no database writes. The saved performance settings
    apply when the settings database exists, as they do for a normal start."""
    from PyQt6.QtCore import QCoreApplication

    from negpy.desktop.headless import run_render

    apply_override(override_cfg, APP_CONFIG)
    if os.path.isfile(APP_CONFIG.settings_db_path) and os.path.isfile(APP_CONFIG.edits_db_path):
        from negpy.services.assets.white_model import set_white_model_gpu_enabled

        repo = StorageRepository(APP_CONFIG.edits_db_path, APP_CONFIG.settings_db_path)
        apply_stored_override(override_cfg, APP_CONFIG, repo.get_global_setting)
        use_saved_orient_model(repo.get_global_setting)
        if (saved_gpu := repo.get_global_setting("gpu_enabled")) is not None:
            set_white_model_gpu_enabled(bool(saved_gpu))
    app = QCoreApplication(sys.argv)
    app.setApplicationName("NegPy")
    try:
        return run_render(launch)
    except Exception:
        logger.critical("Render stopped on an unhandled exception", exc_info=True)
        return 1


def _ask_control_names(repo: StorageRepository) -> bool:
    """False when the user quits NegPy instead of answering."""
    from negpy.desktop.view.widgets.control_names_dialog import ControlNamesDialog

    dialog = ControlNamesDialog()
    dialog.exec()
    if dialog.quitting:
        return False
    repo.save_global_setting("ui_names", dialog.names())
    configure(language(), dialog.names())
    return True


def _saved_ui_scale(repo: StorageRepository) -> float:
    return max(0.8, min(2.0, float(repo.get_global_setting("ui_scale", 1.0) or 1.0)))


def main() -> None:
    """
    Desktop entry point.
    """
    override_cfg = load_override(APP_CONFIG.override_toml_path)
    setup_logging(level=override_cfg.log_level_int)
    _install_exception_hook()  # log unhandled slot exceptions to negpy.log instead of aborting

    from negpy.desktop.launch import LaunchArgsError, LaunchRequest, LaunchServer, hand_off, parse_launch_args, server_name

    # Before any database opens: a second launch hands its files to the open window and exits.
    try:
        launch = parse_launch_args(sys.argv[1:])
    except LaunchArgsError as error:
        logger.error("NegPy did not start: %s", error)
        print(f"NegPy: {error}", file=sys.stderr)
        sys.exit(2)
    if launch.render:
        sys.exit(_run_headless_render(launch, override_cfg))
    handoff_name = server_name(BASE_USER_DIR)
    if hand_off(handoff_name, launch):
        if launch.paths:
            logger.info("Handed the launch paths to the running NegPy: %d", len(launch.paths))
            sys.exit(0)
        logger.error(
            tr(
                "NegPy is already open. Use the open window, or set NEGPY_USER_DIR to another folder to run a second copy with its own library."
            )
        )
        sys.exit(1)

    try:
        apply_override(override_cfg, APP_CONFIG)

        try:
            _bootstrap_environment()
        except UserDirectoryError as e:
            # Nothing works without this directory, so stop here with an explanation
            # rather than carry a traceback into a startup that can only fail again on
            # the first database write. One line for the log, which may itself be
            # unwritable here; the full text to stderr, since the log handler repeats it.
            logger.critical("User directory unusable: %s", e.failed_dir)
            print(f"\n{e}\n", file=sys.stderr)
            sys.exit(1)

        # Storage (sqlite, no Qt dependency), created before QApplication so the saved UI scale
        # can be applied through QT_SCALE_FACTOR, which Qt reads only at startup.
        repo = StorageRepository(APP_CONFIG.edits_db_path, APP_CONFIG.settings_db_path)
        repo.initialize()
        names = repo.get_global_setting("ui_names", None)
        # Asked before the tour, once: a start that ended at the question asks again.
        ask_names = names is None and not repo.get_global_setting("tutorial_seen", False)
        configure(str(repo.get_global_setting("ui_language", "system") or "system"), str(names or DARKROOM))
        use_scheme(str(repo.get_global_setting("ui_color_scheme", DEFAULT_SCHEME)))

        # Preferences fills in the performance numbers override.toml left alone. After the
        # file's own apply() above, and still before QApplication reads any of them.
        apply_stored_override(override_cfg, APP_CONFIG, repo.get_global_setting)

        # Opt-in smaller-tile/no-pipelining export path: override.toml wins if set, else the
        # saved Preferences toggle, else off. Not a STORED_PERF_KEYS entry since apply_stored
        # skips bool values (see its docstring).
        if override_cfg.low_vram_export_tiling is None:
            APP_CONFIG.low_vram_export_tiling = bool(repo.get_global_setting("low_vram_export_tiling", False))
        use_saved_orient_model(repo.get_global_setting)

        # Resolve flat-field gains by profile id from the on-disk store, which keeps the numpy
        # logic layer free of any storage dependency, then migrate any legacy DB-backed profiles
        # into that store.
        set_gain_provider(FlatFieldProfiles.load_gain)
        migrate_legacy_flatfield_profiles(repo)
        migrate_flatfield_sensor_layout()
        migrate_gear_presets(repo)
        migrate_legacy_normalization_rolls(repo)
        migrate_auto_meter_for_positive_frames(repo)
        migrate_legacy_slide_cast_removal(repo)
        migrate_baseline_card_split(repo)
        migrate_drop_section_pushes(repo)
        migrate_linear_raw_card_split(repo)
        migrate_white_balance_to_setup(repo)
        migrate_new_roll_field_locks(repo)
        migrate_cast_removal_to_frames(repo)
        migrate_auto_crop_roll_locks(repo)
        migrate_crop_to_frames(repo)
        migrate_film_card_source_encoding(repo)
        migrate_points_to_frames(repo)
        migrate_stale_frame_bounds(repo)
        migrate_bw_source_color(repo)
        migrate_roll_names(repo)
        migrate_capture_labels(repo)

        scale = _saved_ui_scale(repo)
        if scale != 1.0 and "QT_SCALE_FACTOR" not in os.environ:
            os.environ["QT_SCALE_FACTOR"] = f"{scale:.2f}"

        # Global attributes for Windows stability
        if sys.platform == "win32":
            QCoreApplication = getattr(sys.modules["PyQt6.QtCore"], "QCoreApplication")
            QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_DontCreateNativeWidgetSiblings)

        qInstallMessageHandler(_filter_qt_messages)
        app = _create_app(sys.argv)

        install_qt_translations(app)
        app.setApplicationName("NegPy")
        app.setStyle(_AppStyle("Fusion"))
        app.installEventFilter(AppEventFilter(app))

        icon_path = get_resource_path("media/icons/icon.png")
        if os.path.exists(icon_path):
            app.setWindowIcon(QIcon(icon_path))

        if os.path.exists(get_resource_path("negpy/desktop/view/styles/modern_dark.qss")):
            from negpy.desktop.view.styles.templates import apply_theme

            apply_theme(app)

        # Before the question, so a second launch finds this one. What it sends waits for the window.
        launch_server = LaunchServer(handoff_name, app)
        waiting: list[LaunchRequest] = []
        keep = launch_server.received.connect(waiting.append)
        if ask_names and not _ask_control_names(repo):
            sys.exit(0)

        # After the catalogs and the colors, which fix the static parts of these modules. After QApplication
        # too: Qt chooses its platform before rendercanvas can override it at import time.
        from negpy.desktop.controller import AppController
        from negpy.desktop.session import DesktopSessionManager
        from negpy.desktop.view.main_window import MainWindow

        session_manager = DesktopSessionManager(repo)
        controller = AppController(session_manager)

        window = MainWindow(controller)
        if launch.paths:
            window.open_launch_request(launch)
        window.show()
        launch_server.received.disconnect(keep)
        launch_server.received.connect(window.open_launch_request)
        for request in waiting:
            # After the first show has opened this launch's own files.
            QTimer.singleShot(0, lambda request=request: window.open_launch_request(request))

        exit_code = app.exec()
        controller.cleanup()
        # PyQt's at-exit cleanup deletes the signals of a job that still runs in the pool.
        QThreadPool.globalInstance().waitForDone()
        # PyQt's at-exit cleanup walks sip's wrapper map while it deletes these, and the Python
        # code their destructors run (event filters, the proxy style) can reallocate the map.
        for widget in [w for w in app.topLevelWidgets() if w.parent() is None and sip.ispyowned(w)]:
            sip.delete(widget)
        sys.exit(exit_code)
    except Exception:
        logger.critical("NegPy stopped on an unhandled exception", exc_info=True)
        raise


if __name__ == "__main__":
    main()
