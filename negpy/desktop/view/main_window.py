from negpy.kernel.system.i18n import tr
import os
from dataclasses import replace
from typing import Any, Callable, Optional, Tuple

import numpy as np
from PIL import Image
from PyQt6.QtCore import QByteArray, Qt, QEvent, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from negpy.kernel.system.text import count_of
from negpy.desktop.controller import AppController
from negpy.desktop.session import RETOUCH_TOOLS, ToolMode
from negpy.infrastructure.loaders.constants import SUPPORTED_RAW_EXTENSIONS
from negpy.desktop.converters import ImageConverter
from negpy.desktop.view.canvas.film_view import FilmView, film_to_texture, film_view, print_as, print_film_scale, print_view
from negpy.desktop.view.canvas.picture_place import PicturePlace, sharp_place
from negpy.desktop.view.canvas.hud import INFO_BASIC, INFO_FULL, INFO_OFF, frame_info, frame_position
from negpy.desktop.view.canvas.reference_pane import ReferencePane
from negpy.desktop.view.canvas.toolbar import ActionToolbar
from negpy.desktop.view.canvas.widget import ImageCanvas
from negpy.desktop.view.keyboard_shortcuts import RetouchDeleteKeyFilter, SpacePanKeyFilter, setup_keyboard_shortcuts
from negpy.desktop.view.mac_menu_bar import install_mac_menus
from negpy.desktop.view.shortcut_hints import HINT_MS, ShortcutHints
from negpy.desktop.view.shortcut_registry import tooltip_with_shortcut
from negpy.desktop.view.sidebar.custom_routing_dialog import CustomRoutingDialog
from negpy.desktop.view.sidebar.right_panel import RightPanel
from negpy.desktop.view.sidebar.files import FileBrowser, table_color
from negpy.desktop.view.update_notice import UpdateNotice
from negpy.desktop.view.styles.templates import choice_label, hint_label, labeled_action
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import fit_pane
from negpy.desktop.view.widgets.edge_arrow import EDGE_WIDTH, EdgeArrow
from negpy.desktop.view.widgets.command_palette import CommandPalette
from negpy.desktop.view.widgets.loading_overlay import LoadingOverlay
from negpy.desktop.view.widgets.model_download_dialog import OrientDownloadDialog, WhiteDownloadDialog
from negpy.desktop.view.widgets.pinnable_dock import PinnableDockWidget
from negpy.domain.models import AspectRatio
from negpy.features.exposure.auto_wb import auto_wb_sets_white
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture, UploadedPicture
from negpy.kernel.image.logic import float_to_uint8
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger
from negpy.services.assets.white_model import white_model_ready
from negpy.services.export.print import PrintService
from negpy.services.rendering.gpu_engine import DIRECT_MAX_EDGE

logger = get_logger(__name__)

_DEFAULT_W, _DEFAULT_H = 1400, 900


def _clamp_geometry(
    saved: Optional[tuple[int, int, int, int]],
    avail: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Fit a window geometry inside the available screen rect.

    ``saved`` is (x, y, w, h) or None (use the default size, centered).
    ``avail`` is (x, y, w, h) of the screen work area. The result is sized no
    larger than ``avail`` and positioned fully inside it.
    """
    ax, ay, aw, ah = avail
    if saved is None:
        w, h = min(_DEFAULT_W, aw), min(_DEFAULT_H, ah)
        return ax + (aw - w) // 2, ay + (ah - h) // 2, w, h
    sx, sy, sw, sh = saved
    w, h = min(sw, aw), min(sh, ah)
    x = min(max(sx, ax), ax + aw - w)
    y = min(max(sy, ay), ay + ah - h)
    return x, y, w, h


def _read_screen_icc(screen: object) -> Optional[bytes]:
    """Monitor ICC profile bytes for a QScreen, or None (treat the display as sRGB).

    Detection is per-OS (colord / ColorSync / PIL); see ``detect_monitor_icc``.
    """
    from negpy.infrastructure.display.monitor_profile import detect_monitor_icc

    data = detect_monitor_icc(screen)
    if not data:
        logger.warning("No monitor ICC profile detected; preview will assume sRGB")
    return data


def _strip_sizes(repo) -> list[int]:
    """The saved (canvas, Film Strip) heights."""
    for key, toolbar in ((_STRIP_SIZES_KEY, 0), (_STRIP_AND_TOOLBAR_SIZES_KEY, _TOOLBAR_IN_STRIP)):
        saved = repo.get_global_setting(key)
        if isinstance(saved, list) and len(saved) == 2:
            return [int(saved[0]), max(0, int(saved[1]) - toolbar)]
    return list(_STRIP_DEFAULT_SPLIT)


class _EmptyStateOverlay(QWidget):
    """Shown on top of the canvas when no image is loaded.

    Tracks the canvas rather than the window: hiding a dock resizes the canvas
    without resizing the window.
    """

    add_files_requested = pyqtSignal()
    import_roll_requested = pyqtSignal()
    scan_requested = pyqtSignal()
    new_roll_requested = pyqtSignal()
    tour_requested = pyqtSignal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        parent.installEventFilter(self)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(THEME.space_xl)

        self.load_btn = labeled_action(
            "ph.folder-open", tr("Load Scans…"), tr("Import a folder as a roll, add single files, or scan film"), primary=True
        )
        self.load_btn.clicked.connect(self._show_load_menu)
        layout.addWidget(self.load_btn, alignment=Qt.AlignmentFlag.AlignHCenter)
        drop_hint = hint_label(tr("Or drop pictures or a folder onto the window"))
        drop_hint.setWordWrap(False)
        layout.addWidget(drop_hint, alignment=Qt.AlignmentFlag.AlignHCenter)

        self.tour_btn = labeled_action("", tr("Take the Tour"), tr("A short guided walk through the panels"))
        self.tour_btn.clicked.connect(self.tour_requested)
        layout.addWidget(self.tour_btn, alignment=Qt.AlignmentFlag.AlignHCenter)

    def _show_load_menu(self) -> None:
        menu = QMenu(self)
        menu.addAction(tr("Import Folder as a Roll…")).triggered.connect(self.import_roll_requested)
        menu.addAction(tr("Add Files…")).triggered.connect(self.add_files_requested)
        menu.addAction(tr("Scan New Roll…")).triggered.connect(self.new_roll_requested)
        menu.addAction(tr("Scan…")).triggered.connect(self.scan_requested)
        menu.exec(self.load_btn.mapToGlobal(self.load_btn.rect().bottomLeft()))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # Each render raises the canvas's own layers, which would otherwise cover these buttons.
        self.raise_()

    def eventFilter(self, obj, event) -> bool:
        if obj is self.parent() and event.type() == QEvent.Type.Resize:
            self.setGeometry(self.parent().rect())
        return False

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.parent():
            self.setGeometry(self.parent().rect())


# (canvas, Film Strip) heights until the splitter is first dragged; Qt scales them to the window.
_STRIP_DEFAULT_SPLIT = (752, 248)
_STRIP_SIZES_KEY = "film_strip_sizes"
# Older sizes, whose second height also holds the toolbar.
_STRIP_AND_TOOLBAR_SIZES_KEY = "film_strip_splitter_sizes"
_TOOLBAR_IN_STRIP = 52
_CANVAS_MIN_HEIGHT = 120
_NOTES_LONG_EDGE = 6144  # px, of the picture in a saved notes sheet
_NOTES_RETRY_MS = 50
_LOADING_MESSAGE = tr("Processing…")
# The Film Strip section's key, so a strip folded before keeps its fold.
_STRIP_EXPANDED_KEY = "section_expanded_frames"

# Saved once the panel's width counts the tab row's insets. Without them the row needed up to _TAB_ROW_GROWTH less.
_PANEL_FITS_TABS_KEY = "controls_panel_fits_tabs"
_TAB_ROW_GROWTH = 40


class MainWindow(QMainWindow):
    """
    Main application window hosting the canvas, sidebar, and asset browser.
    """

    def __init__(self, controller: AppController):
        super().__init__()
        self.controller = controller
        self.state = controller.state
        self._export_size_shape: Optional[tuple[int, ...]] = None
        self._notes_on_the_way: Optional[tuple] = None  # (photo, edit, path) of the sheet that waits for a larger print
        self._notes_photo: Optional[str] = None  # the one whose notes wait for its print
        # (buffer size, picture rect) of the last print.
        self._print_layout: Optional[tuple] = None
        # (print layout, print pixels per film pixel) of a Fine Rotation drag, or () when it began on a fitted canvas.
        self._film_layout: Optional[tuple] = None
        self._launch_request = None
        self._strip_opened_for_search = False
        controller.launch_export_done.connect(self._on_launch_export_done)

        self._restore_window_geometry()
        self.setAcceptDrops(True)

        self._init_ui()
        self._connect_signals()
        self.shortcut_manager = setup_keyboard_shortcuts(self)
        self.space_pan_filter = SpacePanKeyFilter(self)
        self.space_pan_filter.space_held_changed.connect(self.canvas.set_space_pan_held)
        self.retouch_delete_filter = RetouchDeleteKeyFilter(self)
        # macOS only: the global menu bar costs no window space, and elsewhere this is a
        # no-op. After the shortcut manager, whose actions the menu items dispatch through.
        self.mac_menus = install_mac_menus(self)
        self._update_title()

        from negpy.desktop.view.widgets.tutorial_overlay import TutorialOverlay

        self.tutorial_overlay = TutorialOverlay(self)
        self.tutorial_overlay.finished.connect(self._on_tutorial_finished)

    def _restore_window_geometry(self) -> None:
        """Restore the window state and geometry, with a legacy size/position fallback."""
        encoded = self.controller.session.repo.get_global_setting("window_geometry_qt")
        if isinstance(encoded, str) and self.restoreGeometry(QByteArray.fromBase64(encoded.encode("utf-8"))):
            return
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(_DEFAULT_W, _DEFAULT_H)
            return
        raw = self.controller.session.repo.get_global_setting("window_geometry")
        saved = None
        if isinstance(raw, list) and len(raw) == 4 and raw[2] > 0 and raw[3] > 0:
            saved = tuple(int(v) for v in raw)
        rect = screen.availableGeometry()
        x, y, w, h = _clamp_geometry(saved, (rect.x(), rect.y(), rect.width(), rect.height()))
        self.resize(w, h)
        self.move(x, y)
        if self.controller.session.repo.get_global_setting("window_maximized", False):
            self.setWindowState(Qt.WindowState.WindowMaximized)

    def closeEvent(self, event) -> None:
        self._write_waiting_notes()
        space_pan_filter = getattr(self, "space_pan_filter", None)
        if space_pan_filter is not None:
            space_pan_filter.uninstall()
        retouch_delete_filter = self.retouch_delete_filter
        if retouch_delete_filter is not None:
            retouch_delete_filter.uninstall()
        try:
            geo = self.normalGeometry() if self.isMaximized() or self.isFullScreen() else self.geometry()
            self.controller.session.repo.save_global_settings(
                {
                    "window_geometry_qt": bytes(self.saveGeometry().toBase64()).decode("ascii"),
                    "window_geometry": [geo.x(), geo.y(), geo.width(), geo.height()],
                    "window_maximized": self.isMaximized(),
                    "dock_state": bytes(self.saveState().toBase64()).decode("ascii"),
                    _PANEL_FITS_TABS_KEY: not self._panel_needs_fit or (self.drawer.isVisible() and not self.drawer.isFloating()),
                }
            )
        except Exception:
            logger.exception("Failed to persist window layout")
        super().closeEvent(event)

    def eventFilter(self, obj, event) -> bool:
        if obj is self.drawer and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            if QApplication.mouseButtons():
                self._panel_needs_fit = False  # The user sizes it.
            else:
                # Qt restores a dock's width late, and again when a maximized window gets its size.
                QTimer.singleShot(0, self._fit_panel_to_tabs)
        return False

    def _fit_panel_to_tabs(self) -> None:
        """A panel that showed every Frame tab before the row got its insets still shows them all."""
        if not self._panel_needs_fit or self.drawer.isHidden() or self.drawer.isFloating():
            return
        width = self.right_panel.sizeHint().width()
        if width - _TAB_ROW_GROWTH <= self.drawer.width() < width:
            self.resizeDocks([self.drawer], [width], Qt.Orientation.Horizontal)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # The window handle, and so its screen, only exists once shown. Wire monitor-profile
        # detection once, then track screen changes.
        if not getattr(self, "_monitor_wired", False):
            self._monitor_wired = True
            handle = self.windowHandle()
            if handle is not None:
                handle.screenChanged.connect(lambda _screen: self._refresh_monitor_profile())
            # force=True so a persisted override is resolved even when detection is None.
            self._refresh_monitor_profile(force=True)

        if not getattr(self, "_session_restore_checked", False):
            self._session_restore_checked = True
            QTimer.singleShot(0, self._maybe_restore_session)

    def open_launch_request(self, request) -> None:
        """Open the files of a command-line launch. Before the first show they replace the restore
        question; later, from a second launch, the window comes to the front."""
        if not getattr(self, "_session_restore_checked", False):
            self._launch_request = replace(request, recipe=replace(request.recipe, started_app=True))
            return
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()
        self.controller.open_launch_request(list(request.paths), request.recipe)

    def _on_launch_export_done(self, started_app: bool) -> None:
        """``--quit-after-export``: NegPy closes when that launch started it, else steps back."""
        if started_app:
            self.close()
        else:
            self.showMinimized()

    def _maybe_restore_session(self) -> None:
        """Offers to reopen the previous session's files on first show, and otherwise
        opens the library — with nothing loaded, a list of rolls beats a blank panel."""
        if self._launch_request is not None:
            request, self._launch_request = self._launch_request, None
            self.file_browser.restore_hot_folder(False)
            self.controller.open_launch_request(list(request.paths), request.recipe)
            self._schedule_onboarding()
            return
        paths = self.controller.saved_session_paths()
        if paths:
            reply = QMessageBox.question(
                self,
                tr("Restore Session"),
                tr("Reopen your last session ({value})?", value=count_of(len(paths), "file")),
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.controller.restore_session()
                self.file_browser.restore_hot_folder(True)
                self._schedule_onboarding()
                return
        self.file_browser.restore_hot_folder(False)
        self.show_library(ask_if_unset=False)
        self._schedule_onboarding()

    def _schedule_onboarding(self) -> None:
        """Runs after the restore question, so the first-run tour never opens under a message box."""
        repo = self.controller.session.repo
        if not repo.get_global_setting("tutorial_seen", False):
            QTimer.singleShot(600, self.show_tutorial)

    def _refresh_monitor_profile(self, force: bool = False) -> None:
        """Detect the active screen's ICC profile and hand it to the controller, which
        resolves it against any manual override and pushes it to the display paths."""
        handle = self.windowHandle()
        screen = handle.screen() if handle is not None else self.screen()
        data = _read_screen_icc(screen) if screen is not None else None
        if not force and data == self.state.monitor_icc_detected_bytes:
            return
        if data is None and not self.state.monitor_profile_override and not getattr(self, "_icc_miss_notified", False):
            self._icc_miss_notified = True
            self.canvas.hud.showMessage(tr("No monitor ICC profile found. The preview assumes sRGB."), 6000, kind="warning")
        self.controller.set_monitor_detected(data)

    def _init_ui(self) -> None:
        """Setup widgets and layout."""
        self.setContentsMargins(0, 0, 0, 0)

        self.central_widget = QWidget()
        self.central_layout = QVBoxLayout(self.central_widget)
        self.central_layout.setContentsMargins(0, 0, 0, 0)
        self.central_layout.setSpacing(0)

        self.canvas = ImageCanvas(self.state)

        self.controller.register_canvas(self.canvas)
        self.canvas.set_controller(self.controller)
        self.toolbar = ActionToolbar(self.controller)

        self.empty_state = _EmptyStateOverlay(self.canvas)
        self.empty_state.tour_requested.connect(self.show_tutorial)
        # The browser and the right panel are built further down; resolve them lazily.
        self.empty_state.add_files_requested.connect(lambda: self.file_browser.prompt_add_files())
        self.empty_state.import_roll_requested.connect(lambda: self.right_panel.library_tree.prompt_import_folder())
        self.empty_state.scan_requested.connect(self._show_scan_tab)
        self.empty_state.new_roll_requested.connect(self.open_new_roll)
        self.empty_state.raise_()

        self.loading_overlay = LoadingOverlay(self.canvas)
        self.loading_overlay.raise_()

        if self.state.gpu_viewport_failed:
            QTimer.singleShot(
                0,
                lambda: self.canvas.hud.showMessage(
                    tr(
                        "GPU viewport failed to start, so the display runs on the CPU ({gpu_viewport_failed})",
                        gpu_viewport_failed=self.state.gpu_viewport_failed,
                    ),
                    8000,
                    kind="warning",
                ),
            )

        self.central_stack = QStackedWidget()
        self.central_stack.addWidget(self.canvas)
        self.reference_pane = ReferencePane(self.canvas.background_color)
        self.reference_pane.closed.connect(self.close_reference)
        self.reference_pane.hide()
        # The info line spans both pages, so a job started on the Light Table reports there too.
        self.central_column = QWidget()
        column = QVBoxLayout(self.central_column)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.central_stack, 1)
        column.addWidget(self.canvas.hud)
        self.central_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.central_splitter.setHandleWidth(1)
        self.central_splitter.addWidget(self.reference_pane)
        self.central_splitter.addWidget(self.central_column)
        self.central_splitter.setCollapsible(1, False)
        # The toolbar above the canvas and the reference, the Film Strip at the window's bottom: the
        # splitter sets the strip's height, the arrow on its handle collapses it.
        self.file_browser = FileBrowser(self.controller)
        self.toolbar.set_roll_row(self.file_browser.roll_row)
        self.strip_pane = QWidget()
        pane_layout = QVBoxLayout(self.strip_pane)
        pane_layout.setContentsMargins(0, 0, 0, 0)
        pane_layout.setSpacing(0)
        pane_layout.addWidget(self.file_browser, 1)
        self.strip_splitter = QSplitter(Qt.Orientation.Vertical)
        self.strip_splitter.setObjectName("strip_splitter")
        self.strip_splitter.setHandleWidth(EDGE_WIDTH)
        self.strip_splitter.addWidget(self.central_splitter)
        self.strip_splitter.addWidget(self.strip_pane)
        self.strip_splitter.setCollapsible(0, False)
        self.strip_splitter.setCollapsible(1, False)
        self.strip_splitter.setStretchFactor(0, 1)
        self.strip_splitter.setStretchFactor(1, 0)
        self.central_layout.addWidget(self.toolbar)
        self.strip_arrow = EdgeArrow(tr("Collapse or expand the Film Strip"), "toggle_film_strip", upright=False)
        handle_layout = QHBoxLayout(self.strip_splitter.handle(1))
        handle_layout.setContentsMargins(0, 0, 0, 0)
        handle_layout.addWidget(self.strip_arrow, 0, Qt.AlignmentFlag.AlignCenter)
        # The controls panel's edge is beside the dock, not in it, so its arrow stays when the panel hides.
        self.panel_arrow = EdgeArrow(tr("Toggle Controls Panel"), "toggle_right_panel", upright=True)
        self.panel_edge = QWidget()
        self.panel_edge.setObjectName("panel_edge")
        self.panel_edge.setFixedWidth(EDGE_WIDTH)
        edge_layout = QVBoxLayout(self.panel_edge)
        edge_layout.setContentsMargins(0, 0, 0, 0)
        edge_layout.addWidget(self.panel_arrow, 0, Qt.AlignmentFlag.AlignCenter)
        self.photo_row = QHBoxLayout()
        self.photo_row.addWidget(self.strip_splitter, 1)
        self.photo_row.addWidget(self.panel_edge)
        self.central_layout.addLayout(self.photo_row, stretch=1)
        self._sync_canvas_ground()
        self._strip_open_before_light_table = True

        self.setCentralWidget(self.central_widget)

        self.drawer = PinnableDockWidget(
            tr("Controls"),
            self,
            pin_tooltip=tooltip_with_shortcut(tr("Dock controls panel to right"), "toggle_right_panel"),
            on_pin=self.dock_controls_panel,
        )
        self.drawer.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)

        self.right_panel = RightPanel(self.controller, library_tree=self.file_browser.library_tree)
        # Back-compat alias: tutorial, keyboard shortcuts, and _sync_tool_buttons reach feature sidebars here.
        self.controls_panel = self.right_panel.controls_panel
        geo = self.controls_panel.geometry_sidebar
        geo.rot_l_btn.clicked.connect(lambda: self.toolbar.rotate(1))
        geo.rot_r_btn.clicked.connect(lambda: self.toolbar.rotate(-1))
        geo.flip_h_btn.clicked.connect(lambda: self.toolbar.flip("horizontal"))
        geo.flip_v_btn.clicked.connect(lambda: self.toolbar.flip("vertical"))
        export = self.right_panel.export_sidebar
        self.toolbar.mirror_export(export.export_main_btn, export._export_menu)

        # Object names are required for saveState/restoreState to identify the docks.
        self.drawer.setObjectName("controls_dock")
        self.drawer.setWidget(self.right_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.drawer)

        self.central_stack.addWidget(self.file_browser.light_table_view)
        self.update_notice = UpdateNotice(self, self.controller.session.repo)

        # Snapshot the pristine layout, with both docked at their home edges at default widths,
        # so the pin and Reset Panel Layout restore the true original position and size rather
        # than re-adding the dock where it currently sits.
        self._default_dock_state = self.saveState()

        repo = self.controller.session.repo
        saved_docks = repo.get_global_setting("dock_state")
        self._panel_needs_fit = bool(saved_docks) and not repo.get_global_setting(_PANEL_FITS_TABS_KEY, False)
        if isinstance(saved_docks, str) and saved_docks:
            self.restoreState(QByteArray.fromBase64(saved_docks.encode("ascii")))
        self.drawer.installEventFilter(self)
        # The visibility keys are what the toggles write, so they win over the dock snapshot.
        self.drawer.setVisible(repo.get_global_setting("panel_right_visible", True))
        self.strip_splitter.setSizes(_strip_sizes(repo))
        self._strip_open_height = self.strip_splitter.sizes()[1]
        self.strip_splitter.splitterMoved.connect(self._on_strip_splitter_moved)
        expanded = bool(repo.get_global_setting(_STRIP_EXPANDED_KEY, True))
        self.file_browser.setVisible(expanded)
        self._apply_strip_constraints(expanded)

    TOOL_LABELS: dict[ToolMode, str] = {
        ToolMode.WB_PICK: tr("WB Picker"),
        ToolMode.CROP_MANUAL: tr("Crop"),
        ToolMode.DUST_PICK: tr("Heal"),
        ToolMode.SCRATCH_PICK: tr("Scratch"),
        ToolMode.SCRATCH_LINE: tr("Line"),
        ToolMode.CLONE: tr("Clone"),
    }

    def _update_title(self) -> None:
        state = self.controller.session.state
        if state.current_file_path:
            filename = os.path.basename(state.current_file_path)
            prefix = "● " if state.is_dirty else ""
            tool = self.TOOL_LABELS.get(state.active_tool)
            tool_prefix = f"[{tool}] " if tool else ""
            self.setWindowTitle(tr("{prefix}NegPy — {tool_prefix}{filename}", prefix=prefix, tool_prefix=tool_prefix, filename=filename))
        else:
            self.setWindowTitle(tr("NegPy"))

    def _show_scan_tab(self) -> None:
        if not self.drawer.isVisible():
            self.toggle_controls_dock()
        self.right_panel.show_tab_by_key("scan")

    def _show_frame_tab(self) -> None:
        """Turn the controls panel to Frame, at the page it last showed. A hidden panel keeps its tab:
        Frame could turn a waiting canvas tool on with no panel in view to show it."""
        if self.drawer.isVisible() and self.right_panel.active_group_key() != "frame":
            self.right_panel.show_tab_by_key("frame")

    def open_new_roll(self) -> None:
        if not self.drawer.isVisible():
            self.toggle_controls_dock()
        self.right_panel.open_new_roll()

    def show_library(self, ask_if_unset: bool = True) -> None:
        """Open the Library tab, offering an import when there is no roll yet."""
        if not self.drawer.isVisible():
            self.toggle_controls_dock()
        self.right_panel.show_tab_by_key("library")
        # After the tab: a first import shows the Roll tab.
        if ask_if_unset and not self.controller.has_rolls():
            self.right_panel.library_tree.prompt_import_folder()

    def show_tutorial(self) -> None:
        from negpy.desktop.view.widgets.tutorial_steps import build

        self.tutorial_overlay.start(build(self))

    def _on_tutorial_finished(self, completed: bool) -> None:
        repo = self.controller.session.repo
        repo.save_global_setting("tutorial_seen", True)
        repo.save_global_setting("tutorial_resume", 0 if completed else self.tutorial_overlay.index)
        if self._orient_offer_waits:
            self._orient_offer_waits = False
            QTimer.singleShot(0, lambda: self._offer_orient_model(None))
        self._resume_white_offer()

    def show_about(self) -> None:
        from negpy.kernel.system.version import GITHUB_REPO, get_app_version

        box = QMessageBox(self)
        box.setWindowTitle(tr("About NegPy"))
        box.setIconPixmap(self.windowIcon().pixmap(64, 64))
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(
            tr(
                '<b>NegPy</b> {value}<br>Film negatives printed through a virtual darkroom.<br><a href="https://github.com/{GITHUB_REPO}">github.com/{value1}</a>',
                value=get_app_version(),
                GITHUB_REPO=GITHUB_REPO,
                value1=GITHUB_REPO,
            )
        )
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        label = box.findChild(QLabel, "qt_msgbox_label")
        if label is not None:
            label.setOpenExternalLinks(True)
        box.setStandardButtons(QMessageBox.StandardButton.Close)
        box.exec()

    def show_command_palette(self) -> None:
        # Not exec(): on macOS a modal session drops the clicks outside that close a popup.
        palette = CommandPalette(self)
        palette.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        palette.show()

    def _restore_default_dock_state(self) -> None:
        """Restore the controls dock to the snapshot taken at startup (home edge + width)."""
        if self._default_dock_state is not None:
            self.restoreState(self._default_dock_state)

    def dock_controls_panel(self) -> None:
        self._restore_default_dock_state()
        self.drawer.setVisible(True)
        self.controller.session.repo.save_global_setting("panel_right_visible", True)

    def _apply_strip_constraints(self, expanded: bool) -> None:
        """A collapsed Film Strip leaves only the arrow on its edge, and no drag can open an empty pane;
        expanding gives back the height it had open."""
        self.strip_splitter.handle(1).setCursor(Qt.CursorShape.SplitVCursor if expanded else Qt.CursorShape.ArrowCursor)
        self.strip_arrow.point("down" if expanded else "up")
        self.toolbar.film_strip_action.setChecked(expanded)
        fit_pane(self.strip_splitter, 1, expanded, self._strip_open_height, 0, _CANVAS_MIN_HEIGHT)

    def _sync_canvas_ground(self) -> None:
        """The info line, the panels' edges and the toolbar take the canvas background, so no line shows between them."""
        color = table_color(self.state.canvas_bg_index)
        self.strip_splitter.setStyleSheet(f"QSplitter#strip_splitter::handle {{ background: {color}; }}")
        self.panel_edge.setStyleSheet(f"QWidget#panel_edge {{ background: {color}; }}")
        for part in (self.canvas.hud, self.file_browser, self.toolbar, self.strip_arrow, self.panel_arrow):
            part.set_ground(color)

    def _sync_panel_edge(self, *_args) -> None:
        """The controls panel's arrow is on the side where the panel docks, the right one while it floats."""
        docked = not self.drawer.isFloating()
        shown = docked and not self.drawer.isHidden()
        left = docked and self.dockWidgetArea(self.drawer) == Qt.DockWidgetArea.LeftDockWidgetArea
        self.photo_row.setDirection(QBoxLayout.Direction.RightToLeft if left else QBoxLayout.Direction.LeftToRight)
        self.panel_arrow.point("left" if left == shown else "right")
        # The edge already holds the info line's text off the panel, in line with the toolbar's end.
        self.canvas.hud.set_right_inset(THEME.space_xl if left else THEME.space_xl - EDGE_WIDTH)
        self.toolbar.controls_action.setChecked(not self.drawer.isHidden())

    def _on_strip_splitter_moved(self, *_args) -> None:
        if not self.film_strip_expanded():
            return
        self._strip_open_height = self.strip_splitter.sizes()[1]
        self.controller.session.repo.save_global_setting(_STRIP_SIZES_KEY, self.strip_splitter.sizes())

    def film_strip_expanded(self) -> bool:
        return not self.file_browser.isHidden()

    def set_film_strip_expanded(self, expanded: bool, persist: bool = True) -> None:
        self._strip_opened_for_search = False
        if not expanded and self.film_strip_expanded():
            self._strip_open_height = self.strip_pane.height()
        self.file_browser.setVisible(expanded)
        if persist:
            self.controller.session.repo.save_global_setting(_STRIP_EXPANDED_KEY, expanded)
        self._apply_strip_constraints(expanded)

    def toggle_film_strip(self) -> None:
        self.set_film_strip_expanded(not self.film_strip_expanded())

    def focus_search(self) -> None:
        """Focus the Library roll filter when the Library tab is active, else open and focus the Film Strip filter."""
        right_panel = getattr(self, "right_panel", None)
        drawer = getattr(self, "drawer", None)
        if right_panel is not None and drawer is not None and drawer.isVisible() and right_panel.active_group_key() == "library":
            focus_widget = QApplication.focusWidget()
            frames = (self.file_browser, self.file_browser.light_table_view, self.toolbar)
            on_frames = focus_widget is not None and any(area.isAncestorOf(focus_widget) for area in frames)
            if not on_frames and right_panel.library_tree.focus_filter_bar():
                return
        # The filter sits on the toolbar's Roll row and filters the strip, which opens for it.
        self.toolbar.set_mode("roll", for_search=True)
        if not self.film_strip_expanded():
            # The Light Table hides the strip only while it is up, so nothing is saved then.
            self.set_film_strip_expanded(True, persist=not self.light_table_active())
            self._strip_opened_for_search = True
        self.file_browser.focus_search()

    def _keep_search_open(self, found: int) -> None:
        """A library search put its results in the strip, so ending the search must not hide them."""
        if found:
            self._strip_opened_for_search = False
            self.toolbar.keep_search_mode()

    def leave_search(self) -> None:
        """Show every frame again, and put back the toolbar row and the strip that focus_search changed."""
        self.file_browser.clear_search()
        self.toolbar.leave_search_mode()
        if self._strip_opened_for_search:
            self.set_film_strip_expanded(False, persist=not self.light_table_active())

    def reveal_strip_widget(self, target: QWidget) -> None:
        """Bring a toolbar or Film Strip control into view, for the tour."""
        self.toolbar.reveal(target)
        if self.file_browser.isAncestorOf(target) and not self.film_strip_expanded():
            self.set_film_strip_expanded(True)

    def toggle_controls_dock(self) -> None:
        if self.drawer.isFloating():
            self.dock_controls_panel()
            return
        visible = not self.drawer.isVisible()
        self.drawer.setVisible(visible)
        self.controller.session.repo.save_global_setting("panel_right_visible", visible)

    def toggle_side_panels(self) -> None:
        """Hide the controls panel and collapse the Film Strip together, or bring both back."""
        show = not (self.film_strip_expanded() or self.drawer.isVisible())
        if not self.drawer.isFloating():
            self.drawer.setVisible(show)
            self.controller.session.repo.save_global_setting("panel_right_visible", show)
        self.set_film_strip_expanded(show)

    def toggle_reference(self) -> None:
        if self.reference_pane.isVisible():
            self.close_reference()
            return
        image = self._reference_snapshot()
        if image is None:
            self.canvas.hud.showMessage(tr("Open a frame to pin it as the reference"), 3000)
            return
        self.reference_pane.set_reference(image, os.path.basename(self.state.current_file_path))
        self.reference_pane.show()
        half = self.central_splitter.width() // 2
        self.central_splitter.setSizes([half, self.central_splitter.width() - half])

    def close_reference(self) -> None:
        self.reference_pane.hide()
        self.reference_pane.set_reference(None)

    def _reference_snapshot(self):
        """The frame on the canvas as displayed now; the pane keeps it until pinned again."""
        shown = self.state.canvas_value
        buffer = shown("base_positive")
        if self.state.peek_frame is None:
            if self.canvas._compare_awaiting_edit:
                return None
            if isinstance(self.canvas._last_buffer, GPUTexture):
                buffer = self.canvas._last_buffer
        if not self.state.current_file_path or buffer is None or shown("splash"):
            return None
        if self.canvas.film is not None and buffer is self.canvas._last_buffer:
            buffer = self.canvas.overlay.shown_frame()
            if buffer is None:
                return None
        if isinstance(buffer, GPUTexture):
            buffer = buffer.read_rgb()
        display_cs, monitor, proof = self.controller.display_transform_params(proofed=bool(shown("proof", True)))
        return ImageConverter.to_qimage(np.ascontiguousarray(buffer, dtype=np.float32), display_cs, monitor, proof)

    def light_table_active(self) -> bool:
        return self.central_stack.currentIndex() == 1

    def _leave_empty_light_table(self, *_args) -> None:
        if self.light_table_active() and self.controller.session.asset_model.rowCount() == 0:
            self.set_light_table(False)

    def set_light_table(self, on: bool) -> None:
        """The grid takes the place of the canvas and the Film Strip, under the toolbar; the controls panel
        stays as it is. Esc, Shift+G, the toolbar's grid button or opening a frame leaves it."""
        if on and self.controller.session.asset_model.rowCount() == 0:
            on = False
            self.controller.set_status(tr("No frames match the filter") if self.state.uploaded_files else tr("No frames loaded"), 3000)
        button = self.toolbar.btn_light_table
        button.blockSignals(True)
        button.setChecked(on)
        button.blockSignals(False)
        if on == self.light_table_active():
            return
        self.toolbar.set_light_table(on)
        view = self.file_browser.light_table_view
        if on:
            panel = self.right_panel
            if panel is not None:
                panel._suspended_tool = None
            self.controller.cancel_active_tool()
            self.controller.keep_proof()
            self.controller.reset_all_peeks()
            self._strip_open_before_light_table = self.film_strip_expanded()
            self.set_film_strip_expanded(False, persist=False)
            self.central_stack.setCurrentIndex(1)
            row = self.controller.session.asset_model.actual_to_display(self.state.selected_file_idx)
            if row >= 0:
                view.scrollTo(self.controller.session.asset_model.index(row, 0))
            view.setFocus()
        else:
            self.central_stack.setCurrentIndex(0)
            self.set_film_strip_expanded(self._strip_open_before_light_table, persist=False)

    def _leave_light_table_for_canvas(self) -> None:
        if self.light_table_active() and self.state.active_tool != ToolMode.NONE:
            self.set_light_table(False)

    def _sync_frames_per_row(self) -> None:
        table = self.file_browser.light_table_view
        self.toolbar.set_frames_per_row(table.columns(), *table.column_range())

    def reset_panel_layout(self) -> None:
        """Restore the controls panel to its original edge and width, show it and expand the Film Strip."""
        self._restore_default_dock_state()
        self.drawer.setVisible(True)
        self.set_film_strip_expanded(True)
        self.controller.session.repo.save_global_setting("panel_right_visible", True)
        self.canvas.hud.showMessage(tr("Panel layout reset"), timeout=1500)

    def _sync_analysis_plate(self) -> None:
        """One set of charts serves the Analysis card and the canvas plate: it moves to the one in view."""
        plate = self.canvas.analysis_plate
        wanted = self.right_panel.analysis_overlay_wanted()
        if wanted == plate.holds_charts():
            return
        if wanted:
            plate.hold(self.right_panel.chart_row)
        else:
            plate.release()
            self.right_panel.chart_well.take_back()

    def _connect_signals(self) -> None:
        """Wire controller and view."""
        browser = self.file_browser
        self.controller.session.canvas_bg_changed.connect(self._sync_canvas_ground)
        self.controller.session.active_file_changing.connect(self._write_waiting_notes)
        browser.light_table_opened.connect(lambda: self.set_light_table(False))
        browser.frame_opened.connect(self._show_frame_tab)
        # A canvas tool or peek acts on the photo, so turning one on shows the canvas.
        self.controller.tool_sync_requested.connect(self._leave_light_table_for_canvas)
        for peek in (
            self.controller.flat_peek_changed,
            self.controller.negative_peek_changed,
            self.controller.average_peek_changed,
            self.controller.embedded_peek_changed,
            self.controller.flatfield_peek_changed,
        ):
            peek.connect(lambda on: on and self.set_light_table(False))
            peek.connect(lambda _on: self.canvas.overlay.sync_retouch_hover())
        table = browser.light_table_view
        self.toolbar.frames_per_row.valueChanged.connect(lambda columns: table.set_columns(round(columns)))
        table.columns_changed.connect(self._sync_frames_per_row)
        self._sync_frames_per_row()
        browser.library_requested.connect(self.show_library)
        library = self.right_panel.library_tree
        # An imported, renamed or deleted roll leaves the cached search walk describing a library
        # that no longer exists.
        library.rolls_changed.connect(self.controller.invalidate_library_walk)
        # A new roll starts at Setup, which is on the Roll tab.
        library.folder_roll_created.connect(lambda _path: self.right_panel.show_tab_by_key("roll"))
        self.controller.library_cleared.connect(library.reload)
        self.controller.library_cleared.connect(self.controller.invalidate_library_walk)
        self.controller.library_search_finished.connect(self._keep_search_open)
        # Found scenes are reviewed on the Light Table, where Scene sort shows each as one block.
        self.controller.scenes_detected.connect(lambda: self.set_light_table(True))
        self.update_notice.update_found.connect(self.toolbar.set_update_available)
        self.controller.session.state_changed.connect(self._update_title)

        self.strip_arrow.clicked.connect(self.toggle_film_strip)
        self.toolbar.film_strip_action.triggered.connect(self.toggle_film_strip)
        self.panel_arrow.clicked.connect(self.toggle_controls_dock)
        self.toolbar.controls_action.triggered.connect(self.toggle_controls_dock)
        # visibilityChanged also fires on close and minimize, so it only turns the arrow, and the
        # toggle methods save the state.
        for changed in (self.drawer.visibilityChanged, self.drawer.topLevelChanged, self.drawer.dockLocationChanged):
            changed.connect(self._sync_panel_edge)
        self._sync_panel_edge()
        self.controller.image_updated.connect(self._on_image_updated)
        self.controller.display_transform_changed.connect(self._on_display_transform_changed)
        self.controller.rotation_live.connect(self._on_rotation_live)
        self.controller.rotation_live_ended.connect(self.canvas.gpu_widget.end_turn)
        self.controller.render_starting.connect(self._on_render_starting)
        self.canvas.overlay.level_line_held.connect(self._keep_canvas_ready)
        self.controller.film_moved.connect(self._place_film)
        self.controller.preview_loaded.connect(self._refresh_image_info)
        self.controller.loading_started.connect(self._on_loading_started)
        self.controller.gpu_textures_released.connect(self.canvas.release_gpu_texture)
        self.controller.image_updated.connect(self._stop_loading)
        # The recipe shows the metered values, which settle with each render.
        self.controller.image_updated.connect(lambda *_: self._refresh_image_info())
        self.controller.load_failed.connect(self._on_load_failed)
        self.controller.zoom_changed.connect(self._on_zoom_info_changed)
        self.controller.zoom_changed.connect(self._refit_film)

        # Metadata updates only on persistent history changes or file selection
        self.controller.session.history_changed.connect(self._refresh_image_info)
        self.controller.session.file_selected.connect(lambda _: self._refresh_image_info())
        self.controller.session.file_selected.connect(lambda _: self.canvas.overlay.on_file_changed())
        self.controller.preview_load_requested.connect(lambda _: self.canvas.overlay.sync_retouch_hover())
        self.controller.session.asset_model.layoutChanged.connect(lambda *_: self._refresh_image_info())
        # A filter that shows the open frame again selects it after the layout change.
        self.controller.session.state_changed.connect(self._refresh_image_info)
        self.central_stack.currentChanged.connect(lambda _: self._refresh_image_info())
        self.controller.session.session_emptied.connect(self._on_session_emptied)

        self.canvas.clicked.connect(self.controller.handle_canvas_clicked)
        self.canvas.crop_rect_changed.connect(self.controller.handle_crop_rect_changed)
        self.canvas.crop_rotation_changed.connect(self.controller.handle_crop_rotation_changed)
        self.canvas.crop_confirmed.connect(self.controller.confirm_manual_crop)
        self.canvas.analysis_rect_changed.connect(self.controller.handle_analysis_rect_changed)
        self.canvas.analysis_confirmed.connect(self.controller.confirm_analysis_region)
        self.canvas.local_mask_created.connect(self.controller.handle_local_mask_created)
        self.canvas.scratch_completed.connect(self.controller.handle_heal_stroke_completed)
        self.canvas.clone_stroke_completed.connect(self.controller.handle_clone_stroke_completed)
        self.canvas.clone_source_picked.connect(self.controller.set_clone_source)
        self.canvas.dust_exclusion_painted.connect(self.controller.handle_dust_exclusion_painted)
        self.canvas.straighten_completed.connect(self.controller.handle_straighten_completed)
        self.canvas.keystone_line_marked.connect(self.controller.handle_keystone_line_marked)
        self.controller.keystone_lines_cleared.connect(self.canvas.clear_keystone_lines)
        self.canvas.zone_pin_moved.connect(self.controller.move_zone_pin)
        self.canvas.zone_placement_confirmed.connect(self.controller.apply_zone_placement)
        self.canvas.local_mask_selected.connect(self.controller.select_local_mask)
        self.canvas.local_mask_edited.connect(self.controller.handle_local_mask_edited)
        self.canvas.local_vertex_deleted.connect(self.controller.delete_local_vertex)

        self.controller.export_finished.connect(self._on_export_finished)
        self.controller.session.settings_copied.connect(lambda: self.canvas.hud.showMessage(tr("Settings copied"), timeout=1500))
        self.controller.session.settings_pasted.connect(lambda: self.canvas.hud.showMessage(tr("Settings pasted"), timeout=1500))
        self.controller.session.color_vision_changed.connect(self.canvas.overlay.update)
        self.controller.session.canvas_outline_changed.connect(self.canvas.overlay.update)
        model = self.controller.session.asset_model
        for signal in (model.layoutChanged, model.modelReset, model.rowsRemoved):
            signal.connect(self._leave_empty_light_table)
        self.controller.session.settings_synced.connect(lambda msg: self.canvas.hud.showMessage(msg, timeout=2500))
        self.controller.tool_sync_requested.connect(self._sync_tool_buttons)
        self.controller.config_updated.connect(self.canvas.overlay.on_config_updated)
        self.controller.analysis_buffer_preview_requested.connect(self.canvas.overlay.show_analysis_buffer)
        self.controller.analysis_buffer_drag_changed.connect(self.canvas.overlay.set_analysis_buffer_dragging)
        self.controller.rotation_guide_requested.connect(self.canvas.overlay.show_rotation_grid)
        self.controller.rotation_guide_requested.connect(self.canvas.overlay.show_crop_preview)
        self.controller.rotation_guide_dropped.connect(self.canvas.overlay.hide_rotation_guides)
        self.controller.crop_guide_changed.connect(self.canvas.overlay.update)
        self.controller.dust_overlay_changed.connect(self.canvas.overlay.update)
        self.controller.zones_overlay_changed.connect(lambda _on: self.canvas.overlay.update())
        self.controller.zones_style_changed.connect(lambda _style: self.canvas.overlay.update())
        self.canvas.overlay.zone_shares_changed.connect(self.toolbar.set_zone_shares)
        self.canvas.overlay.zone_pointer_changed.connect(self.toolbar.set_zone_pointer)
        self.controller.clipping_overlay_changed.connect(lambda _on: self.canvas.overlay.update())
        self.right_panel.analysis_overlay_changed.connect(self._sync_analysis_plate)
        self.canvas.analysis_plate.cycle_requested.connect(self.right_panel.cycle_analysis_view)
        self._sync_analysis_plate()
        self.controller.zone_highlight_changed.connect(self.canvas.overlay.update)
        self.controller.grain_focuser_changed.connect(lambda _on: self.canvas.overlay.update())
        self.controller.export_view_ready.connect(self.canvas.overlay.update)
        self.controller.export_size_view_changed.connect(self._on_export_size_view_changed)
        self.controller.printing_notes_changed.connect(lambda _on: self.canvas.overlay.update())
        self.controller.cursor_probe_changed.connect(lambda _on: self.canvas.overlay.update())
        self.controller.densitometer_readout.connect(self.canvas.overlay.set_probe_reading)
        self.controller.canvas_info_changed.connect(lambda _level: self._refresh_image_info())
        self.controller.printing_notes_requested.connect(self._save_printing_notes)
        self.controller.compare_frame_ready.connect(self.canvas.refresh_compare)
        self.controller.compare_render_starting.connect(self.canvas.preserve_gpu_edit)
        self.controller.compare_before_staged.connect(self.canvas.stage_compare_before)
        self.controller.compare_changed.connect(lambda _on: self.canvas.refresh_compare())
        self.controller.sharp_viewer.failed_changed.connect(lambda: self._on_zoom_info_changed(self.canvas.zoom_level))
        self.controller.compare_hold_changed.connect(lambda _on: self.canvas.overlay.on_compare_hold_changed())
        self.controller.compare_hold_changed.connect(lambda _on: self.canvas.refresh_compare())
        # After the canvas has taken the change.
        c = self.controller
        for changed in (c.compare_changed, c.compare_hold_changed, c.compare_before_staged, c.compare_frame_ready):
            changed.connect(lambda *_: self.controller.sharp_viewer.refresh())
        self.controller.proof_changed.connect(self.canvas.proof_view.sync)
        self.controller.proof_changed.connect(self._refresh_image_info)
        self.canvas.proof_picked.connect(self.controller.pick_proof_cell)
        self.canvas.proof_kept.connect(self.controller.keep_proof)
        self.toolbar.custom_routing_requested.connect(self._on_custom_routing_clicked)
        self.controller.local_drag_changed.connect(self.canvas.overlay.set_local_slider_drag)
        self.controller.zone_pins_changed.connect(self.canvas.overlay.update)
        self.controller.zone_arm_changed.connect(self._on_zone_armed)

        self.controller.status_message_requested.connect(self.canvas.hud.showMessage)
        self.controller.session.batch_recorded.connect(self.canvas.hud.offer_undo)
        self.canvas.hud.undo_requested.connect(self.controller.undo_last_batch)
        self.controller.status_progress_requested.connect(self.canvas.hud.set_progress)
        # Parented to the window, so Qt drops the app-wide filter when the window goes.
        self.shortcut_hints = ShortcutHints(
            self.controller.session.state, lambda text: self.canvas.hud.showMessage(text, HINT_MS), parent=self
        )
        QApplication.instance().installEventFilter(self.shortcut_hints)

        self._batch_title = ""
        self._batch_message = ""
        self._batch_quiet = False
        self.controller.batch_started.connect(self._on_batch_started)
        self.controller.batch_progress.connect(self._on_batch_progress)
        self.controller.batch_finished.connect(self._on_batch_finished)
        self.canvas.hud.abort_requested.connect(self.controller.abort_active_batch)
        self._offering_orient_model = False
        self._orient_offer_waits = False
        # Later, so a roll that is still opening finishes first.
        self.controller.orient_model_needed.connect(lambda then: QTimer.singleShot(0, lambda: self._offer_orient_model(then)))
        self._offering_white_model = False
        self._white_offer_waits = False
        self.controller.white_model_needed.connect(lambda then: QTimer.singleShot(0, lambda: self._offer_white_model(then)))

    def _offer_orient_model(self, then: Optional[Callable[[], Any]]) -> None:
        """Offer Auto Orient's download, then run *then*, or turn the new photos that wait when it is
        None. Declining for new photos turns their preference off, so the question comes once."""
        if self._offering_orient_model:
            return
        if then is None and self.tutorial_overlay.isVisible():
            self._orient_offer_waits = True  # the tour loads a new photo of its own
            return
        session = self.controller.session
        self._offering_orient_model = True
        try:
            accepted = OrientDownloadDialog(self, repo=session.repo).exec() == QDialog.DialogCode.Accepted
        finally:
            self._offering_orient_model = False
        if accepted:
            if then is not None:
                then()
            self.controller.look_at_new_frames()
        elif then is None:
            session.set_auto_orient_new(False)
            self.controller.set_status(tr("Auto Orient New Photos is off. Turn it on in Preferences › ML Models."), 6000)
        self._resume_white_offer()

    def _resume_white_offer(self) -> None:
        if self._white_offer_waits:
            self._white_offer_waits = False
            QTimer.singleShot(0, lambda: self._offer_white_model(None))

    def _offer_white_model(self, then: Optional[Callable[[], Any]]) -> None:
        """_offer_orient_model for ML AWB. New photos can wait for both models, so this offer comes second."""
        if self._offering_white_model:
            return
        if then is None and (self._offering_orient_model or self.tutorial_overlay.isVisible()):
            self._white_offer_waits = True
            return
        session = self.controller.session
        self._offering_white_model = True
        try:
            accepted = WhiteDownloadDialog(self, repo=session.repo).exec() == QDialog.DialogCode.Accepted
        finally:
            self._offering_white_model = False
        if accepted:
            if then is not None:
                then()
            self.controller.white_balance_new_frames()
        if accepted or white_model_ready():
            self.controller.white_model_arrived()
        if not accepted and then is None:
            session.set_auto_wb_new(False)
            self.controller.set_status(tr("ML AWB New Photos is off. Turn it on in Preferences › ML Models."), 6000)

    def _on_custom_routing_clicked(self) -> None:
        """Open the Custom Routing window seeded with the current route; on Apply, commit it."""
        order, randomize = self.controller.pick_better_route()
        dialog = CustomRoutingDialog(self, order, randomize, repo=self.controller.session.repo)
        if dialog.exec():
            self.controller.pick_better_set_route(dialog.route(), dialog.randomize_on())

    def _on_batch_started(self, title: str, abortable: bool) -> None:
        """Hot Folder polls every 2 s, so its per-frame import batches (the only
        non-abortable ones) keep their bar but post no message on every capture.
        Suppression keys off which sequence owns this batch (`hot_folder_sequence_active`),
        not the toggle: a manual Add Files while Hot Folder is on still reports."""
        self._batch_title = title
        self._batch_quiet = not abortable and self.controller.hot_folder_sequence_active
        self.canvas.hud.set_abortable(abortable)
        if not self._batch_quiet:
            self._show_batch_message(tr("{title}…", title=title))

    def _on_batch_progress(self, current: int, total: int, name: str) -> None:
        self.canvas.hud.set_progress(current, total)
        if not self._batch_quiet:
            self._show_batch_message(
                tr("{title}: {name} ({current}/{total})", title=self._batch_title, name=name, current=current, total=total)
            )

    def _show_batch_message(self, text: str) -> None:
        self._batch_message = text
        self.canvas.hud.showMessage(text, -1)

    def _on_batch_finished(self) -> None:
        self.canvas.hud.set_abortable(False)
        self.canvas.hud.hide_progress()
        self.canvas.hud.clear_message(self._batch_message)

    def _save_printing_notes(self, photo: Optional[str] = None, now: bool = False) -> None:
        """Write the marked-up work print. The annotated pixels are the canvas's own
        render, so the composing happens here rather than in an export worker. A preview gets the
        photo's pixels from a larger print of it, once its last edit is on the canvas. `photo`: the one that was asked
        for, while that takes a moment. `now`: from what the canvas shows, as the app quits or another photo opens."""
        shown, edit = self.state.current_file_hash, self.state.config
        if self._notes_photo != photo and (photo is not None or self._notes_photo == shown):
            return  # written by now, or a second click
        if not now and photo in (None, shown) and self.controller.is_rendering_or_loading():
            self._notes_photo = shown
            QTimer.singleShot(_NOTES_RETRY_MS, lambda: self._save_printing_notes(shown))
            return
        self._notes_photo = None
        compose = self.canvas.overlay.printing_notes() if photo in (None, shown) else None
        if compose is None:
            self.controller.set_status(tr("Printing notes need a rendered frame"), 4000)
            return
        coming = self._notes_on_the_way
        if coming is not None and coming[:2] == (shown, edit):
            return
        path = self.controller.printing_notes_target_path(taken=coming and coming[2])
        if not path:
            return
        quality = self.controller.state.config.export.jpeg_quality

        def write(larger: Optional[np.ndarray]) -> None:
            if compose(larger).save(path, "JPEG", quality):
                self.controller.set_status(tr("Printing notes saved: {value}", value=os.path.basename(path)), 4000)
            else:
                self.controller.set_status(tr("Could not write {path}", path=path), 4000, kind="error")

        def write_printed(larger: Optional[np.ndarray]) -> None:
            self._notes_on_the_way = None
            write(larger)

        if not now and self.controller.sharp_viewer.print_whole(_NOTES_LONG_EDGE, write_printed):
            self._notes_on_the_way = shown, edit, path
        else:
            write(None)

    def _write_waiting_notes(self) -> None:
        if self._notes_photo is not None:
            self._save_printing_notes(self._notes_photo, now=True)

    def _on_loading_started(self) -> None:
        """Keep the previous frame visible (dimmed) instead of blanking."""
        self.empty_state.setVisible(False)
        self.loading_overlay.start()
        self.canvas.hud.showMessage(_LOADING_MESSAGE, LoadingOverlay.MAX_VISIBLE_MS)

    def _stop_loading(self, *_args) -> None:
        self.loading_overlay.stop()
        self.canvas.hud.clear_message(_LOADING_MESSAGE)

    def _on_load_failed(self) -> None:
        self._stop_loading()
        self.canvas.clear()
        self.controller.sharp_viewer.release()
        # With nothing else open, a black canvas after the toast expires is a dead end.
        self.empty_state.setVisible(not self.state.uploaded_files)

    def _on_session_emptied(self) -> None:
        """Last file was unloaded/cleared: blank the viewer (the removed image must
        not linger with no way to dismiss it) and bring the empty-state hint back."""
        self._stop_loading()
        self.canvas.clear()
        self.controller.sharp_viewer.release()
        self.empty_state.setVisible(True)
        self._refresh_image_info()

    def _on_export_size_view_changed(self, on: bool) -> None:
        self._export_size_shape = None

    def _on_image_updated(self) -> None:
        """Refreshes canvas when a new render pass completes."""
        if not self.state.uploaded_files:
            # A render that was in flight when the session emptied. The frame belongs to a removed
            # file, so keep the viewer blank.
            return
        self.empty_state.setVisible(False)
        shown = self.state.canvas_value
        # Passed on as it is: the GPU display path samples the texture and applies the
        # working-to-display LUT in its shader.
        buffer = shown("base_positive")
        if buffer is None:
            logger.warning("Render completed but 'base_positive' not found in metrics")
            return
        if shown("rotation_view") and self.state.preview_raw is None:
            return  # the source loads again, and a render follows
        content_rect = shown("content_rect")

        # The export render carries its own mat.
        if isinstance(buffer, np.ndarray) and not self.state.gpu_enabled and not shown("export_view"):
            finish_conf = self.state.config.finish
            export_conf = self.state.config.export
            # No padding for a crop_preview_full buffer (the uncropped frame), as on the GPU: it would misalign
            # the tool rect. The buffer's flag decides, not the live tool: a render can land after the tool changes.
            should_preview = (finish_conf.border_size > 0 or export_conf.paper_aspect_ratio != AspectRatio.ORIGINAL) and not shown(
                "crop_preview_full"
            )

            if should_preview:
                pil_img = Image.fromarray(float_to_uint8(buffer))
                try:
                    pil_img, content_rect = PrintService.apply_preview_layout_to_pil(
                        pil_img,
                        export_conf.paper_aspect_ratio,
                        finish_conf.border_size,
                        export_conf.export_print_size,
                        PrintService.effective_border_color(finish_conf, self.state.config.toning),
                        # Capped at what this frame holds: the CPU layout resamples the
                        # content to the preview long edge, and a smaller buffer must not
                        # be upscaled into it (see GPUEngine.layout_dims).
                        min(APP_CONFIG.preview_render_size, max(buffer.shape[:2])),
                        finish=finish_conf,
                    )
                    buffer = np.array(pil_img).astype(np.float32) / 255.0
                except Exception as e:
                    logger.error(f"Border preview failure: {e}")

        viewer = self.controller.sharp_viewer
        if isinstance(buffer, np.ndarray) and viewer.on_cpu_view() and viewer.whole_shape() is not None:
            if max(buffer.shape[:2]) <= GPUDevice.get().limits.get("max-texture-dimension-2d", DIRECT_MAX_EDGE):
                buffer = UploadedPicture(buffer)  # its sharp parts are laid over it on the GPU

        # Shared with the filmstrip thumbnail, so the same frame cannot render two different
        # colors in the two places (see display_transform_params).
        display_cs, monitor_bytes, proof = self.controller.display_transform_params(
            splash=bool(shown("splash")), proofed=bool(shown("proof", True))
        )
        film, place = None, self._sharp_place(buffer, content_rect)
        if shown("rotation_view") and hasattr(buffer, "width"):
            film = self._film_now()
        elif not shown("crop_preview_full"):
            size = (buffer.width, buffer.height) if hasattr(buffer, "width") else buffer.shape[1::-1]
            self._print_layout = (size, content_rect or (0, 0, *size)) if place is None else (place.size, place.rect)
            self._film_layout = None
        self.canvas.gpu_widget.set_shown_rotation(*self._shown_rotation(buffer, content_rect))
        if film is None and shown("render_identity") and self._is_outdated():
            film = self._print_now()
        printed = viewer.print_key(None if shown("interactive") else shown("render_identity") or shown("override_identity"))
        self.canvas.drop_sharp(unless=printed, repaired=viewer.repaired_since(self.canvas.sharp_key(), printed))
        self.canvas.update_buffer(
            buffer,
            display_cs,
            content_rect=content_rect,
            monitor_icc_bytes=monitor_bytes,
            proof=proof,
            film=film,
            place=place if film is None else None,
        )
        # An export frame of a new size opens at 100%: Export Size is for judging pixels. An edit
        # that keeps the size keeps the zoom and pan.
        # The export frame stays the peek until the next render lands, so the view must be on too.
        if shown("export_view") and self.state.export_size_view and buffer.shape[:2] != self._export_size_shape:
            self._export_size_shape = buffer.shape[:2]
            self.canvas.zoom_to_percent(100.0)
        if not self.controller.is_rendering_or_loading():
            self.canvas.limit_zoom()
        self.controller.sharp_viewer.refresh()

    def _on_display_transform_changed(self) -> None:
        """Repaint the frame on screen through the new display LUT, before the render the
        controller also starts. The loading spinner is not touched: no new frame came in."""
        # A cleared canvas (a failed load) stays clear, although last_metrics keeps the old frame.
        if self.canvas.display_size() is None or self.state.canvas_value("base_positive") is None:
            return
        self._on_image_updated()
        self._refresh_image_info()

    def _zoomed_in(self) -> bool:
        """Wheel steps in and back out end next to 1.0, not on it."""
        return self.canvas.zoom_level > 1.001

    def _film_view(self, geometry) -> FilmView:
        """The whole film under `geometry`. A zoomed-in canvas keeps the crop where the print has it, because the
        user zoomed to a detail there. With the print on its way, the film is laid out as that print."""
        layout = self._print_layout
        if self.controller.print_awaited and self.controller.hand_geometry is None:
            self._film_layout = None
            return self._coming_print(geometry)
        shape, scale = self._print_source()
        fitted = film_view(geometry, shape).scaled(scale)
        if self.state.active_tool == ToolMode.CROP_MANUAL:
            held = self.canvas.film
            stays = self._zoomed_in() and held is not None and held.paper is None
            # Zoomed in on a detail, the film turns in place until the canvas fits it again.
            stays = stays and np.allclose(held.placement[4:], fitted.placement[4:])
            return replace(fitted, placement=held.placement) if stays else fitted
        if self._film_layout is None:
            film = self.canvas.film
            if film is not None and film.paper is not None:
                layout = film.layout  # the drag begins before the last one's print is there
            # Held for the drag: a crop that shrinks with the angle shrinks on screen, and the film keeps its size.
            zoomed = self._zoomed_in() and layout is not None
            self._film_layout = (layout, print_film_scale(fitted, layout)) if zoomed else ()
        if not self._film_layout:
            return fitted
        layout, film_scale = self._film_layout
        return film_view(geometry, shape, layout, film_scale * scale)

    def _print_source(self) -> Tuple[Tuple[int, ...], float]:
        """The size of the source whose crop the settled print has, and a pixel of the preview in pixels of it."""
        raw = self.state.preview_raw
        whole = self.controller.sharp_viewer.whole_shape()
        return (raw.shape, 1.0) if whole is None else (whole, max(raw.shape[:2]) / max(whole))

    def _coming_print(self, geometry) -> FilmView:
        shape, scale = self._print_source()
        long_edge = self.controller.preview_long_edge(self.state.preview_raw) if scale == 1.0 else float(max(shape))
        return print_view(replace(self.state.config, geometry=geometry), shape, long_edge).scaled(scale)

    def _film_now(self) -> FilmView:
        """The film as the edit has it, on a texture that may be from before a quarter turn or flip."""
        geometry, rendered = self.controller.film_geometry(), self.state.canvas_value("rotation_view")
        finish = self.state.config.finish
        vignette = finish.vignette_stops, finish.vignette_size, finish.vignette_roundness
        return replace(self._film_view(geometry), to_texture=film_to_texture(geometry, rendered), vignette=vignette)

    def _print_now(self) -> Optional[FilmView]:
        """The print on screen as the edit has it, until the render that shows this lands. The crop tool has it as a
        part of the whole film. None where it cannot stand in: a border or a carrier, which stay upright, a quarter
        turn or flip on its way, or a crop that it lacks much of."""
        raw, identity = self.state.preview_raw, self.state.canvas_value("render_identity")
        if self.canvas.gpu_widget.displayed_angle() is None or raw is None or not identity:
            return None
        geometry, rendered = self.controller.film_geometry(), identity[1].geometry
        if self.state.config.finish.carrier_width > 0.0 or not np.allclose(film_to_texture(geometry, rendered), np.eye(3)):
            return None
        if self.state.active_tool == ToolMode.CROP_MANUAL:
            shape, scale = self._print_source()
            coming = film_view(geometry, shape).scaled(scale)
        else:
            coming = self._coming_print(geometry)
            if coming.paper is None:
                return None
        return print_as(film_view(rendered, raw.shape), coming)

    def _is_outdated(self) -> bool:
        """Whether the print on screen is from before the last turn, or the crop tool waits for the whole film. The
        retouch tools work on the print only, so it stays for them."""
        st, printed = self.state, self.state.canvas_value("render_identity")[1].geometry
        if st.compare_mode or st.compare_hold or st.active_tool in RETOUCH_TOOLS or self.controller.hand_geometry is not None:
            return False
        return self.controller._shows_film(interactive=False) or printed.fine_rotation != st.config.geometry.fine_rotation

    def _on_rotation_live(self, geometry) -> None:
        """Turn the picture on screen now, ahead of any render."""
        if self.state.compare_mode:
            self.canvas.gpu_widget.end_turn()  # the other half of the split turns with the render only
        else:
            self.canvas.gpu_widget.turn_to(geometry.fine_rotation)
        self._place_film()

    def _keep_canvas_ready(self) -> None:
        """While a Level line is drawn, so that the photo turns at once after it."""
        if self.controller.picture_is_whole():
            self.canvas.gpu_widget.keep_ready()

    def _on_render_starting(self) -> None:
        """Show the edit's angle, or the crop tool's view, until the render lands. Drawn at once: the render would hold
        up the GPU."""
        gpu, held = self.canvas.gpu_widget, self.canvas.film
        if not gpu._has_drawable_texture() or not self.controller.picture_is_whole() or self.controller.other_view_lands():
            return
        geometry = self.state.config.geometry
        if self.controller.print_awaited and geometry.crop_from_auto and geometry.crop_rect is None:
            return  # the render finds the crop
        if held is not None or (self.state.canvas_value("render_identity") and self._is_outdated()):
            self._place_film(ahead=True)
        if self.canvas.film is not held:
            gpu._draw_now()

    def _refit_film(self) -> None:
        if not self._zoomed_in() and self.state.active_tool == ToolMode.CROP_MANUAL:
            self._place_film()

    def _place_film(self, ahead: bool = False) -> None:
        """Turn the film on screen as the edit has it, or crop it as its print when that is on the way. A print stands
        in for the film from an edit that turns it (`ahead` of its render) until the next render lands."""
        shown = self.state.canvas_value
        if self.state.preview_raw is None or shown("source_hash") != self.state.current_file_hash:
            return
        if self.canvas.film is None and not ahead:
            return
        film = self._film_now() if shown("rotation_view") else self._print_now()
        if film is not None and not (ahead and film.same_as(self.canvas.film)):
            self.canvas.show_film(film)

    def _sharp_place(self, buffer, content_rect) -> Optional[PicturePlace]:
        """Where a soft picture goes so that nothing moves when the sharp one lands, or None for any other picture."""
        shown, raw, proxy = self.state.canvas_value, self.state.preview_raw, self.state.preview_proxy
        identity, whole = shown("render_identity") or shown("override_identity"), self.controller.sharp_viewer.whole_shape()
        if not identity or raw is None or not hasattr(buffer, "width"):
            return None
        if whole is not None:
            source = proxy if shown("interactive") and proxy is not None else raw
            soft, sharp = (source.shape, self.controller.preview_long_edge(source)), (whole, float(max(whole)))
        elif shown("interactive") and proxy is not None:
            soft, sharp = ((source.shape, self.controller.preview_long_edge(source)) for source in (proxy, raw))
        else:
            return None
        size = (buffer.width, buffer.height)
        bare = isinstance(buffer, UploadedPicture)
        return sharp_place(identity[1], soft, sharp, (size, tuple(content_rect or (0, 0, *size))), bare)

    def _shown_rotation(self, buffer, content_rect):
        """Fine Rotation of these pixels and the point the print turns about until the whole film arrives, or None
        where a plain turn is not the edit: a print border, which stays upright."""
        shown = self.state.canvas_value
        identity, raw = shown("render_identity"), self.state.preview_raw
        if raw is None or not hasattr(buffer, "width") or not identity or shown("crop_preview_full"):
            return None, (0.5, 0.5)
        if content_rect and tuple(content_rect) != (0, 0, buffer.width, buffer.height):
            return None, (0.5, 0.5)
        geometry = identity[1].geometry
        if geometry.crop_from_auto:
            return geometry.fine_rotation, (0.5, 0.5)
        x1, y1, x2, y2 = film_view(geometry, raw.shape).crop
        return geometry.fine_rotation, ((0.5 - x1) / (x2 - x1), (0.5 - y1) / (y2 - y1))

    def _refresh_image_info(self) -> None:
        """Updates the frame info in the info line."""
        st = self.state
        if self.light_table_active() and st.selected_indices != [st.selected_file_idx]:
            self._describe_selection()
            return
        if not st.current_file_path:
            self.canvas.hud.set_zoom_note("")
            self.canvas.hud.set_advisory("")
            self.canvas.hud.update_info("", "")
            return
        self.canvas.hud.set_advisory(self._canvas_advisory())
        h, w = st.original_res
        proof = ""
        if st.soft_proof_enabled:
            proof = os.path.splitext(os.path.basename(st.proof_icc_path))[0] if st.proof_icc_path else tr("Export profile")
        left, right = frame_info(
            st.canvas_info_level,
            st.config,
            os.path.basename(st.current_file_path),
            f"{w} × {h} px",
            self.canvas.overlay.recipe(brief=st.canvas_info_level == INFO_BASIC, with_frame=False),
            frame_position(self.controller.session.asset_model, st.selected_file_idx),
            proof,
            auto_wb=auto_wb_sets_white(st.config.process) and white_model_ready(),
        )
        moves = self.canvas.overlay.proof_moves()
        if moves and right:
            right = tr("From start: {value}", value=" · ".join(moves))
        self.canvas.hud.update_info(left, right, name=os.path.basename(st.current_file_path))
        self._on_zoom_info_changed(self.canvas.zoom_level)

    def _describe_selection(self) -> None:
        """The info line on the Light Table: the one selected frame, or how many there are."""
        st, session = self.state, self.controller.session
        frames = [i for i in st.selected_indices if 0 <= i < len(st.uploaded_files)]
        left = right = name = ""
        if len(frames) == 1:
            asset = st.uploaded_files[frames[0]]
            name = os.path.basename(asset["path"])
            position = frame_position(session.asset_model, frames[0])
            left, right = frame_info(st.canvas_info_level, session.config_for_asset(asset), name, "", [], position)
        elif frames and st.canvas_info_level != INFO_OFF:
            left = count_of(len(frames), "frame")
        self.canvas.hud.set_zoom_note("")
        self.canvas.hud.update_info(left, right, name=name)

    def _canvas_advisory(self) -> str:
        """A standing warning about a state that makes the whole preview misleading."""
        gray = self.controller.gray_proof_profile()
        if not gray:
            return ""
        return tr("Gray preview from the {value} profile. Choose another profile or turn off Proof on Screen.", value=choice_label(gray))

    def _on_zoom_info_changed(self, zoom: float) -> None:
        """The zoom readout: under the navigator while it is up, else at the strip's right end."""
        if not self.state.current_file_path:
            return
        viewer = self.controller.sharp_viewer
        sharpened = viewer.whole_shape() is not None and not viewer.failed and not self.state.canvas_value("crop_preview_full")
        note = self.canvas.zoom_note(sharp_view=sharpened)
        percent = f"{self.canvas.current_zoom_percent()}%"
        if not self.canvas.navigator.isHidden():
            self.canvas.navigator.set_caption(" · ".join(s for s in (percent, note) if s))
            self.canvas.hud.set_zoom_note("")
            return
        full = self.state.canvas_info_level == INFO_FULL
        self.canvas.hud.set_zoom_note(" · ".join(s for s in (percent if full else "", note) if s))

    def _on_export_finished(self, elapsed: float, errors: list, folder: str = "") -> None:
        self.canvas.hud.hide_progress()
        if errors:
            msg = tr("Export complete in {value:.2f}s, {failed} failed", value=elapsed, failed=count_of(len(errors), "file"))
        elif folder:
            msg = tr("Exported to {folder} in {value:.2f}s", folder=folder, value=elapsed)
        else:
            msg = tr("Export complete in {value:.2f}s", value=elapsed)
        self.canvas.hud.showMessage(msg, timeout=6000 if errors or folder else 3000, kind="warning" if errors else "info")
        if errors:
            # A toast holds one line and the next one replaces it; the box keeps every file.
            box = QMessageBox(
                QMessageBox.Icon.Warning,
                tr("Export"),
                tr("{value} could not be exported.", value=count_of(len(errors), "file")),
                parent=self,
            )
            box.setDetailedText("\n".join(errors))
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            box.open()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "empty_state"):
            self.empty_state.setGeometry(self.canvas.rect())
        if hasattr(self, "loading_overlay"):
            self.loading_overlay.setGeometry(self.canvas.rect())

    def _on_zone_armed(self, zone) -> None:
        """Name the armed zone on the canvas: the strip highlight is in the sidebar,
        away from the click it is waiting for."""
        if zone is None:
            return
        from negpy.features.exposure.densitometer import zone_roman

        self.canvas.hud.showMessage(tr("Click the photo to place zone {value}", value=zone_roman(float(zone))), timeout=3000)

    def _sync_tool_buttons(self) -> None:
        """Updates toggle button states to match active_tool."""
        mode = self.state.active_tool
        self.canvas.set_tool_mode(mode)
        if mode == ToolMode.CROP_MANUAL:
            self._place_film()  # the box is the film's, which can be behind the edit

        self.controls_panel.color_sidebar.pick_wb_btn.setChecked(mode == ToolMode.WB_PICK)
        self.controls_panel.autocrop_sidebar.manual_crop_btn.setChecked(mode == ToolMode.CROP_MANUAL)
        self.controls_panel.retouch_sidebar.pick_dust_btn.setChecked(mode == ToolMode.DUST_PICK)
        self.controls_panel.retouch_sidebar.clone_btn.setChecked(mode == ToolMode.CLONE)

        self._update_title()

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            paths = [u.toLocalFile() for u in event.mimeData().urls()]
            if any(os.path.splitext(p)[1].lower() in SUPPORTED_RAW_EXTENSIONS or os.path.isdir(p) for p in paths):
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls()]
        if len(paths) == 1 and os.path.isdir(paths[0]):
            # The same courtesy as Add folder: a dropped folder that only holds subfolders shows
            # them rather than reporting that it found nothing.
            self.file_browser.open_or_browse(paths[0])
        elif paths:
            self.controller.request_asset_discovery(paths, auto_open=True, user_add=True)
        event.acceptProposedAction()
