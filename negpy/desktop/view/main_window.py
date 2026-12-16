from negpy.kernel.system.i18n import tr
import os
from dataclasses import replace
from typing import Optional

import numpy as np
from PIL import Image
from PyQt6.QtCore import QByteArray, QPoint, Qt, QEvent, QTimer, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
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
from negpy.desktop.session import ToolMode
from negpy.infrastructure.loaders.constants import SUPPORTED_RAW_EXTENSIONS
from negpy.desktop.view.albums.page import AlbumPage
from negpy.desktop.converters import ImageConverter
from negpy.desktop.view.canvas.hud import INFO_BASIC, INFO_FULL, frame_info
from negpy.desktop.view.canvas.reference_pane import ReferencePane
from negpy.desktop.view.canvas.toolbar import ActionToolbar, frame_position
from negpy.desktop.view.canvas.widget import ImageCanvas
from negpy.desktop.view.keyboard_shortcuts import SpacePanKeyFilter, setup_keyboard_shortcuts
from negpy.desktop.view.mac_menu_bar import install_mac_menus
from negpy.desktop.view.shortcut_hints import HINT_MS, ShortcutHints
from negpy.desktop.view.shortcut_registry import tooltip_with_shortcut
from negpy.desktop.view.sidebar.custom_routing_dialog import CustomRoutingDialog
from negpy.desktop.view.sidebar.pick_better_window import PickBetterWindow
from negpy.desktop.view.sidebar.right_panel import RightPanel
from negpy.desktop.view.sidebar.files import FileBrowser, table_color
from negpy.desktop.view.sidebar.modified_panel import ModifiedPanel
from negpy.desktop.view.update_notice import UpdateNotice
from negpy.desktop.view.styles.templates import choice_label, hint_label, labeled_action
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import fit_pane
from negpy.desktop.view.widgets.command_palette import CommandPalette, FindField
from negpy.desktop.view.widgets.loading_overlay import LoadingOverlay
from negpy.desktop.workers.album_cover import AlbumCoverPreview
from negpy.desktop.view.widgets.pinnable_dock import PinnableDockWidget
from negpy.domain.models import AspectRatio
from negpy.infrastructure.gpu.resources import GPUTexture
from negpy.kernel.image.logic import float_to_uint8
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger
from negpy.services.export.print import PrintService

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


class _EmptyStateOverlay(QWidget):
    """Shown on top of the canvas when no image is loaded.

    Tracks the canvas rather than the window: hiding a dock resizes the canvas
    without resizing the window.
    """

    add_files_requested = pyqtSignal()
    import_roll_requested = pyqtSignal()
    scan_requested = pyqtSignal()
    tour_requested = pyqtSignal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        parent.installEventFilter(self)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(THEME.space_xl)

        self.load_btn = labeled_action(
            "fa5s.folder-open", tr("Load Scans…"), tr("Import a folder as a roll, add single files, or scan film"), primary=True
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
_STRIP_DEFAULT_SPLIT = (700, 300)
_CANVAS_MIN_HEIGHT = 120
_LOADING_MESSAGE = tr("Processing…")
# The Film Strip section's key, so a strip folded before keeps its fold.
_STRIP_EXPANDED_KEY = "section_expanded_frames"


class MainWindow(QMainWindow):
    """
    Main application window hosting the canvas, sidebar, and asset browser.
    """

    def __init__(self, controller: AppController):
        super().__init__()
        self.controller = controller
        self.state = controller.state
        self._export_size_shape: Optional[tuple[int, ...]] = None
        self._launch_request = None
        # Open the Light Table once the album's frames have arrived.
        self._light_table_after_load = False
        controller.launch_export_done.connect(self._on_launch_export_done)

        self._restore_window_geometry()
        self.setAcceptDrops(True)

        self._init_ui()
        self._pick_better_window = PickBetterWindow(self)
        self._connect_signals()
        self.shortcut_manager = setup_keyboard_shortcuts(self)
        self.space_pan_filter = SpacePanKeyFilter(self)
        self.space_pan_filter.space_held_changed.connect(self.canvas.set_space_pan_held)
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
        space_pan_filter = getattr(self, "space_pan_filter", None)
        if space_pan_filter is not None:
            space_pan_filter.uninstall()
        if hasattr(self, "album_covers"):
            self.album_covers.shutdown()
        try:
            geo = self.normalGeometry() if self.isMaximized() or self.isFullScreen() else self.geometry()
            self.controller.session.repo.save_global_settings(
                {
                    "window_geometry_qt": bytes(self.saveGeometry().toBase64()).decode("ascii"),
                    "window_geometry": [geo.x(), geo.y(), geo.width(), geo.height()],
                    "window_maximized": self.isMaximized(),
                    "dock_state": bytes(self.saveState().toBase64()).decode("ascii"),
                }
            )
        except Exception:
            logger.exception("Failed to persist window layout")
        super().closeEvent(event)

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
        # The album page covers the canvas, so the files the launch names need the work area.
        self._show_work_area()
        self.controller.open_launch_request(list(request.paths), request.recipe)

    def _on_launch_export_done(self, started_app: bool) -> None:
        """``--quit-after-export``: NegPy closes when that launch started it, else steps back."""
        if started_app:
            self.close()
        else:
            self.showMinimized()

    def _maybe_restore_session(self) -> None:
        """Opens the album page on first show: the app's front door, one card per roll.

        A command-line launch opens its files instead, and the user can leave the
        page for the last session's frames from the album page itself.
        """
        if self._launch_request is not None:
            request, self._launch_request = self._launch_request, None
            self.file_browser.restore_hot_folder(False)
            # The launch names the files to work on, so the work area is the front door here.
            self._show_work_area()
            self.controller.open_launch_request(list(request.paths), request.recipe)
            self._schedule_onboarding()
            return
        self.file_browser.restore_hot_folder(False)
        self.show_albums()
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
        self.setContentsMargins(THEME.space_lg, THEME.space_lg, THEME.space_lg, THEME.space_lg)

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
        # The strip spans both pages, so a job started on the Light Table reports there too.
        self.central_column = QWidget()
        column = QVBoxLayout(self.central_column)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.central_stack, 1)
        self.central_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.modified_panel = ModifiedPanel(self.controller, None, None, parent=self)
        self.modified_panel.hide()
        self.modified_panel.setMinimumWidth(ModifiedPanel.MIN_WIDTH)
        self.modified_panel.setMaximumWidth(ModifiedPanel.MAX_WIDTH)
        self.central_splitter.addWidget(self.modified_panel)
        self.central_splitter.addWidget(self.reference_pane)
        self.central_splitter.addWidget(self.central_column)
        self.central_splitter.setCollapsible(0, False)
        self.central_splitter.setCollapsible(1, False)
        self.central_splitter.setCollapsible(2, False)
        # The Film Strip under the canvas, the toolbar at the window's bottom: the splitter sets the
        # strip's height, the toolbar's chevron collapses it.
        self.file_browser = FileBrowser(self.controller)
        self.toolbar.set_roll_row(self.file_browser.roll_row)
        self.strip_pane = QWidget()
        pane_layout = QVBoxLayout(self.strip_pane)
        pane_layout.setContentsMargins(0, 0, 0, 0)
        pane_layout.setSpacing(0)
        pane_layout.addWidget(self.file_browser, 1)
        pane_layout.addWidget(self.toolbar)
        self.strip_splitter = QSplitter(Qt.Orientation.Vertical)
        self.strip_splitter.setObjectName("strip_splitter")
        self._strip_handle_width = self.strip_splitter.handleWidth()
        self._sync_strip_handle()
        self.strip_splitter.addWidget(self.central_splitter)
        self.strip_splitter.addWidget(self.strip_pane)
        self.strip_splitter.setCollapsible(0, False)
        self.strip_splitter.setCollapsible(1, False)
        self.strip_splitter.setStretchFactor(0, 1)
        self.strip_splitter.setStretchFactor(1, 0)
        # The album page and the work area share the window's center: the page is the
        # front door, the work area holds the canvas, the Light Table and the Film Strip.
        self.album_page = AlbumPage()
        self.album_page.open_requested.connect(self._on_album_open)
        self.album_page.create_requested.connect(self._create_album)
        self.album_covers = AlbumCoverPreview(self)
        self.album_covers.cover_ready.connect(self._on_album_cover_ready)
        self._album_cover_done: set[str] = set()
        self.album_stack = QStackedWidget()
        self.album_stack.addWidget(self.album_page)
        self.album_stack.addWidget(self.strip_splitter)
        self.central_layout.addWidget(self.canvas.hud)
        self.central_layout.addWidget(self.album_stack, stretch=1)
        self._strip_open_before_light_table = True

        self.setCentralWidget(self.central_widget)

        self.drawer = PinnableDockWidget(
            tr("Controls"),
            self,
            pin_tooltip=tooltip_with_shortcut(tr("Dock controls panel to right"), "toggle_right_panel"),
            on_pin=self.dock_controls_panel,
            docked_title=FindField(self.show_command_palette),
        )
        self.drawer.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)

        self.right_panel = RightPanel(self.controller, library_tree=self.file_browser.library_tree)
        # Back-compat alias: tutorial, keyboard shortcuts, and _sync_tool_buttons reach feature sidebars here.
        self.controls_panel = self.right_panel.controls_panel
        self.modified_panel.controls = self.controls_panel
        self.modified_panel.right_panel = self.right_panel
        self.modified_panel._refresh_timer.start()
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
        if isinstance(saved_docks, str) and saved_docks:
            self.restoreState(QByteArray.fromBase64(saved_docks.encode("ascii")))
        # The visibility keys are what the toggles write, so they win over the dock snapshot.
        self.drawer.setVisible(repo.get_global_setting("panel_right_visible", True))
        self.modified_panel.setVisible(bool(repo.get_global_setting("panel_modified_visible", False)))
        saved_modified = repo.get_global_setting("modified_splitter_sizes")
        if isinstance(saved_modified, list) and len(saved_modified) == 3:
            self.central_splitter.setSizes([int(size) for size in saved_modified])
        saved_strip = repo.get_global_setting("film_strip_splitter_sizes")
        if isinstance(saved_strip, list) and len(saved_strip) == 2:
            self.strip_splitter.setSizes([int(s) for s in saved_strip])
        else:
            self.strip_splitter.setSizes(list(_STRIP_DEFAULT_SPLIT))
        self._strip_open_height = self.strip_splitter.sizes()[1]
        self.strip_splitter.splitterMoved.connect(self._on_strip_splitter_moved)
        expanded = bool(repo.get_global_setting(_STRIP_EXPANDED_KEY, True))
        self.file_browser.setVisible(expanded)
        self.toolbar.set_strip_expanded(expanded)
        self._apply_strip_constraints(expanded)

    TOOL_LABELS: dict[ToolMode, str] = {
        ToolMode.WB_PICK: tr("WB Picker"),
        ToolMode.CROP_MANUAL: tr("Crop"),
        ToolMode.DUST_PICK: tr("Heal"),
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

    def show_library(self, ask_if_unset: bool = True) -> None:
        """Open the album page, offering an import when there is no roll yet."""
        self.show_albums()
        # After the page: a first import shows the Roll tab.
        if ask_if_unset and not self.controller.has_rolls():
            self.right_panel.library_tree.prompt_import_folder()

    def show_albums(self) -> None:
        """Show the album page: the app's front door, one card per roll."""
        self.set_light_table(False)
        # The controls panel edits a frame, which the album page does not show.
        self.drawer.setVisible(False)
        self.refresh_albums()
        self.album_stack.setCurrentWidget(self.album_page)

    def _show_work_area(self) -> None:
        """Leave the album page for the canvas and the Film Strip."""
        self.drawer.setVisible(bool(self.controller.session.repo.get_global_setting("panel_right_visible", True)))
        self.album_stack.setCurrentWidget(self.strip_splitter)

    def album_page_active(self) -> bool:
        return self.album_stack.currentWidget() is self.album_page

    def refresh_albums(self) -> None:
        """Re-read the rolls and draw their album cards."""
        self.album_page.set_summaries(self.controller.album_summaries())
        self._request_album_covers()

    def _request_album_covers(self) -> None:
        """Ask for the cover of every album that has no picture yet."""
        for summary in self.controller.album_summaries():
            card = self.album_page.card(summary.roll_id)
            if card is None:
                continue
            paths = self.controller.album_cover_paths(summary.roll_id)
            self.album_page.set_cover_paths(summary.roll_id, paths)
            for path in paths:
                if path not in self._album_cover_done:
                    self._album_cover_done.add(path)
                    self.album_covers.request(summary.roll_id, path)

    def _on_album_cover_ready(self, roll_id: str, path: str, image) -> None:
        self.album_page.set_cover_image(roll_id, path, image)

    def _import_subfolders(self) -> None:
        """Import a parent of scan folders as one roll per subfolder."""
        if self.right_panel.library_tree.prompt_import_subfolders():
            self.refresh_albums()

    def _refresh_albums(self) -> None:
        """Find new rolls in the imported folders, then redraw the cards."""
        self.right_panel.library_tree.refresh()
        self.refresh_albums()

    def _show_album_roll_menu(self, roll_id: str, pos: QPoint) -> None:
        """The actions on one album card, the same ones the roll list offers."""
        from PyQt6.QtWidgets import QMenu

        summary = next((s for s in self.controller.album_summaries() if s.roll_id == roll_id), None)
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        self.right_panel.library_tree.add_roll_actions(menu, roll_id, summary.name if summary else "")
        menu.exec(pos)

    def _edit_album(self, roll_id: str) -> None:
        """Ask for the album's new name and gear, then save them."""
        from negpy.desktop.view.albums.edit_dialog import EditAlbumDialog
        from negpy.services.assets import rolls

        repo = self.controller.session.repo
        entry = rolls.roll_for_id(repo, roll_id)
        if entry is None:
            return
        try:
            library = self.controller.load_gear_library()
        except Exception:
            library = None
        dialog = EditAlbumDialog(
            self,
            repo=repo,
            library=library,
            name=str(entry.get("name") or ""),
            defaults=rolls.roll_defaults(repo, roll_id),
            ai_recognition=rolls.roll_ai_recognition(repo, roll_id),
            ai_metering=bool(rolls.roll_defaults(repo, roll_id).get("ai_metering_region")),
            ai_face_priority=bool(rolls.roll_defaults(repo, roll_id).get("ai_face_priority")),
            black_compensation=rolls.roll_defaults(repo, roll_id).get("black_compensation") == "film_base",
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if self.controller.update_album(
            roll_id,
            dialog.album_name(),
            dialog.album_metadata(),
            ai_recognition=dialog.ai_recognition_enabled(),
            ai_metering=dialog.ai_metering_enabled(),
            ai_face_priority=dialog.ai_face_priority_enabled(),
            black_compensation=dialog.black_compensation_enabled(),
        ):
            self.refresh_albums()

    def _on_album_open(self, roll_id: str) -> None:
        """Open an album in the Light Table."""
        self._show_work_area()
        # The Light Table needs the roll's frames, which arrive with the discovery.
        self._light_table_after_load = True
        self.controller.open_roll(roll_id)

    def _open_pending_light_table(self, *_args) -> None:
        """Open the Light Table once the album's frames have arrived."""
        if not self._light_table_after_load:
            return
        self._light_table_after_load = False
        self.set_light_table(True)

    def _create_album(self) -> None:
        """Ask for the scans and the name of a new album, then make it."""
        from negpy.desktop.view.albums.create_dialog import CreateAlbumDialog

        try:
            library = self.controller.load_gear_library()
        except Exception:
            library = None
        dialog = CreateAlbumDialog(self, repo=self.controller.session.repo, library=library)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        roll_id = self.controller.create_album(
            dialog.album_name(),
            dialog.folder(),
            dialog.files(),
            dialog.album_metadata(),
            ai_recognition=dialog.ai_recognition_enabled(),
            ai_metering=dialog.ai_metering_enabled(),
            ai_face_priority=dialog.ai_face_priority_enabled(),
            black_compensation=dialog.black_compensation_enabled(),
            scan_setup=dialog.scan_setup(),
        )
        if roll_id is None:
            return
        self.refresh_albums()
        self._on_album_open(roll_id)

    def show_tutorial(self) -> None:
        from negpy.desktop.view.widgets.tutorial_steps import build

        self.tutorial_overlay.start(build(self))

    def _on_tutorial_finished(self, completed: bool) -> None:
        repo = self.controller.session.repo
        repo.save_global_setting("tutorial_seen", True)
        repo.save_global_setting("tutorial_resume", 0 if completed else self.tutorial_overlay.index)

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
        """A collapsed Film Strip is exactly its toolbar tall, so no drag can open an empty pane;
        expanding gives back the height it had open."""
        # Collapsed, the canvas sits on the toolbar with no handle between.
        self.strip_splitter.setHandleWidth(self._strip_handle_width if expanded else 0)
        fit_pane(self.strip_splitter, 1, expanded, self._strip_open_height, self.toolbar.sizeHint().height(), _CANVAS_MIN_HEIGHT)

    def _sync_strip_handle(self) -> None:
        """The handle above the strip takes the table's color and no grip, so it reads as the strip's top edge."""
        color = table_color(self.state.canvas_bg_index)
        self.strip_splitter.setStyleSheet(f"QSplitter#strip_splitter::handle {{ background: {color}; }}")

    def _on_strip_splitter_moved(self, *_args) -> None:
        if not self.film_strip_expanded():
            return
        self._strip_open_height = self.strip_splitter.sizes()[1]
        self.controller.session.repo.save_global_setting("film_strip_splitter_sizes", self.strip_splitter.sizes())

    def film_strip_expanded(self) -> bool:
        return not self.file_browser.isHidden()

    def set_film_strip_expanded(self, expanded: bool, persist: bool = True) -> None:
        if not expanded and self.film_strip_expanded():
            self._strip_open_height = self.strip_pane.height()
        self.file_browser.setVisible(expanded)
        self.toolbar.set_strip_expanded(expanded)
        if persist:
            self.controller.session.repo.save_global_setting(_STRIP_EXPANDED_KEY, expanded)
        self._apply_strip_constraints(expanded)

    def toggle_film_strip(self) -> None:
        self.set_film_strip_expanded(not self.film_strip_expanded())

    def focus_search(self) -> None:
        """The filter sits on the toolbar's Roll row and filters the strip, which opens for it."""
        self.toolbar.set_mode("roll")
        if not self.film_strip_expanded():
            self.set_film_strip_expanded(True)
        self.file_browser.focus_search()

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

    def toggle_modified_panel(self) -> None:
        visible = not self.modified_panel.isVisible()
        self.modified_panel.setVisible(visible)
        if visible:
            width = max(self.modified_panel.minimumWidth(), min(ModifiedPanel.DEFAULT_WIDTH, self.modified_panel.maximumWidth()))
            self.central_splitter.setSizes([width, self.reference_pane.width(), self.central_splitter.width() - width])
        self.controller.session.repo.save_global_setting("panel_modified_visible", visible)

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
        left = self.modified_panel.width() if self.modified_panel.isVisible() else 0
        self.central_splitter.setSizes([left, half, self.central_splitter.width() - half])

    def close_reference(self) -> None:
        self.reference_pane.hide()
        self.reference_pane.set_reference(None)

    def _reference_snapshot(self):
        """The frame on the canvas as displayed now; the pane keeps it until pinned again."""
        shown = self.state.canvas_value
        buffer = shown("base_positive")
        if not self.state.current_file_path or buffer is None or shown("splash"):
            return None
        if isinstance(buffer, GPUTexture):
            buffer = buffer.readback()[:, :, :3]
        display_cs, monitor, proof = self.controller.display_transform_params(proofed=bool(shown("proof", True)))
        return ImageConverter.to_qimage(np.ascontiguousarray(buffer, dtype=np.float32), display_cs, monitor, proof)

    def light_table_active(self) -> bool:
        return self.central_stack.currentIndex() == 1

    def _leave_empty_light_table(self, *_args) -> None:
        if self.light_table_active() and self.controller.session.asset_model.rowCount() == 0:
            self.set_light_table(False)

    def set_light_table(self, on: bool) -> None:
        """The grid takes the place of the canvas and the Film Strip, over the toolbar; the controls panel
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
            self.controller.cancel_active_tool()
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
        """One chart stack serves the Analysis card and the canvas plate: it moves to the one in view."""
        plate = self.canvas.analysis_plate
        wanted = self.right_panel.analysis_overlay_wanted()
        if wanted == plate.holds_charts():
            return
        if wanted:
            plate.hold(self.right_panel.chart_stack)
        else:
            plate.release()
            self.right_panel.chart_well.take_back()

    def _connect_signals(self) -> None:
        """Wire controller and view."""
        browser = self.file_browser
        self.controller.session.canvas_bg_changed.connect(self._sync_strip_handle)
        browser.light_table_opened.connect(lambda: self.set_light_table(False))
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
        table = browser.light_table_view
        self.toolbar.frames_per_row.valueChanged.connect(lambda columns: table.set_columns(round(columns)))
        table.columns_changed.connect(self._sync_frames_per_row)
        self._sync_frames_per_row()
        browser.library_requested.connect(self.show_library)
        library = self.right_panel.library_tree
        # The album page manages the rolls: it imports them, refreshes them and offers the
        # actions on each one.
        self.album_page.import_subfolders_requested.connect(self._import_subfolders)
        self.album_page.refresh_requested.connect(self._refresh_albums)
        self.album_page.discovery_filters_requested.connect(library.edit_discovery_filters)
        self.album_page.roll_menu_requested.connect(self._show_album_roll_menu)
        library.roll_edit_requested.connect(self._edit_album)
        # An imported, renamed or deleted roll leaves the cached search walk describing a library
        # that no longer exists.
        library.rolls_changed.connect(self.controller.invalidate_library_walk)
        # A renamed or deleted roll changes the album page's cards, so they are drawn again.
        library.rolls_changed.connect(self.refresh_albums)
        # A new roll starts at Setup, which is on the Roll tab.
        library.folder_roll_created.connect(lambda _path: self.right_panel.show_tab_by_key("roll"))
        self.controller.library_cleared.connect(library.reload)
        self.controller.library_cleared.connect(self.controller.invalidate_library_walk)
        # Found scenes are reviewed on the Light Table, where Scene sort shows each as one block.
        self.controller.scenes_detected.connect(lambda: self.set_light_table(True))
        self.update_notice.update_found.connect(self.toolbar.set_update_available)
        self.controller.session.state_changed.connect(self._update_title)

        # visibilityChanged only mirrors the button, and it also fires on close and minimize, so
        # persist in the toggle methods instead and the saved state survives exit.
        self.toolbar.btn_toggle_strip.clicked.connect(self.toggle_film_strip)
        self.toolbar.btn_toggle_right.clicked.connect(self.toggle_controls_dock)
        self.toolbar.btn_toggle_left.clicked.connect(self.toggle_modified_panel)
        self.central_splitter.splitterMoved.connect(
            lambda *_args: self.controller.session.repo.save_global_setting("modified_splitter_sizes", self.central_splitter.sizes())
        )
        self.controller.image_updated.connect(self._on_image_updated)
        self.controller.preview_loaded.connect(self._refresh_image_info)
        self.controller.loading_started.connect(self._on_loading_started)
        self.controller.gpu_textures_released.connect(self.canvas.release_gpu_texture)
        self.controller.image_updated.connect(self._stop_loading)
        # The recipe shows the metered values, which settle with each render.
        self.controller.image_updated.connect(lambda *_: self._refresh_image_info())
        self.controller.load_failed.connect(self._on_load_failed)
        self.controller.zoom_changed.connect(self._on_zoom_info_changed)

        # Metadata updates only on persistent history changes or file selection
        self.controller.session.history_changed.connect(self._refresh_image_info)
        self.controller.session.file_selected.connect(lambda _: self._refresh_image_info())
        self.controller.session.file_selected.connect(self._open_pending_light_table)
        self.controller.session.asset_model.layoutChanged.connect(lambda *_: self._refresh_image_info())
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
        model = self.controller.session.asset_model
        for signal in (model.layoutChanged, model.modelReset, model.rowsRemoved):
            signal.connect(self._leave_empty_light_table)
        self.controller.session.settings_synced.connect(lambda msg: self.canvas.hud.showMessage(msg, timeout=2500))
        self.controller.tool_sync_requested.connect(self._sync_tool_buttons)
        self.controller.config_updated.connect(self.canvas.overlay.update)
        self.controller.analysis_buffer_preview_requested.connect(self.canvas.overlay.show_analysis_buffer)
        self.controller.analysis_buffer_drag_changed.connect(self.canvas.overlay.set_analysis_buffer_dragging)
        self.controller.rotation_guide_requested.connect(self.canvas.overlay.show_rotation_grid)
        self.controller.rotation_guide_requested.connect(self.canvas.overlay.show_crop_preview)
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
        self.controller.compare_changed.connect(lambda _on: self.canvas.refresh_compare())
        self.controller.compare_hold_changed.connect(lambda _on: self.canvas.overlay.update())
        self.controller.test_strip_changed.connect(lambda _up: self.canvas.overlay.on_test_strip_changed())
        self.canvas.test_strip_picked.connect(self.controller.apply_test_strip_pick)
        self.canvas.paper_strip_kept.connect(self.controller.keep_paper_strip)
        self.controller.pick_better_changed.connect(self._on_pick_better_changed)
        self.controller.pick_better_ready.connect(self._on_pick_better_ready)
        self._pick_better_window.picked.connect(self.controller.pick_better_select)
        self._pick_better_window.rejected.connect(self.controller.pick_better_reject)
        self._pick_better_window.undoRequested.connect(self.controller.pick_better_undo)
        self._pick_better_window.closed.connect(self.controller.pick_better_finish)
        self.controller.pick_better_param.connect(self._pick_better_window.set_param_name)
        self.controller.pick_better_moved.connect(self._pick_better_window.show_move)
        self._pick_better_window.diffChanged.connect(self.controller.pick_better_set_diff)
        self._pick_better_window.customRoutingClicked.connect(self._on_custom_routing_clicked)
        self.controller.local_drag_changed.connect(self.canvas.overlay.set_local_slider_drag)
        self.controller.zone_pins_changed.connect(self.canvas.overlay.update)
        self.controller.zone_arm_changed.connect(self._on_zone_armed)

        self.controller.status_message_requested.connect(self.canvas.hud.showMessage)
        self.controller.session.batch_recorded.connect(self.canvas.hud.offer_undo)
        self.canvas.hud.undo_requested.connect(self.controller.undo_last_batch)
        self.canvas.hud.albums_requested.connect(self.show_albums)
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

    def _on_pick_better_changed(self, up: bool) -> None:
        """Show the separate Pick Better window while the mode is active; hide it when it ends."""
        if not up:
            self._pick_better_window.hide()
            return
        self._pick_better_window.show()
        self._pick_better_window.raise_()

    def _on_pick_better_ready(self, current, left, right) -> None:
        """Render the three committed frames to QPixmaps and push them onto the window's labels."""
        display_cs, monitor, proof = self.controller.display_transform_params(proofed=True)
        self._pick_better_window.set_images(
            self._to_pick_better_pixmap(current, display_cs, monitor, proof),
            self._to_pick_better_pixmap(left, display_cs, monitor, proof),
            self._to_pick_better_pixmap(right, display_cs, monitor, proof),
        )

    def _on_custom_routing_clicked(self) -> None:
        """Open the Custom Routing window seeded with the current route; on Apply, commit it."""
        order, randomize = self.controller.pick_better_route()
        dialog = CustomRoutingDialog(self, order, randomize, repo=self.controller.session.repo)
        if dialog.exec():
            self.controller.pick_better_set_route(dialog.route(), dialog.randomize_on())

    @staticmethod
    def _to_pick_better_pixmap(arr, display_cs, monitor, proof) -> QPixmap:
        """One rendered frame (read back from the worker) through the display transform, as a QPixmap."""
        qimage = ImageConverter.to_qimage(np.ascontiguousarray(arr, dtype=np.float32), display_cs, monitor, proof)
        return QPixmap.fromImage(qimage)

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

    def _save_printing_notes(self) -> None:
        """Write the marked-up work print. The annotated pixels are the canvas's own
        render, so the composing happens here rather than in an export worker."""
        sheet = self.canvas.overlay.printing_notes_sheet()
        if sheet is None:
            self.controller.set_status(tr("Printing notes need a rendered frame"), 4000)
            return
        path = self.controller.printing_notes_target_path()
        if not path:
            return
        if sheet.save(path, "JPEG", self.controller.state.config.export.jpeg_quality):
            self.controller.set_status(tr("Printing notes saved: {value}", value=os.path.basename(path)), 4000)
        else:
            self.controller.set_status(tr("Could not write {path}", path=path), 4000, kind="error")

    def _on_loading_started(self) -> None:
        """Keep the previous frame visible (dimmed) instead of blanking. The note goes in the strip
        only while it is up: popping the strip for each load would resize the canvas every frame."""
        self.empty_state.setVisible(False)
        self.loading_overlay.start()
        if not self.canvas.hud.isHidden():
            self.canvas.hud.showMessage(_LOADING_MESSAGE, LoadingOverlay.MAX_VISIBLE_MS)

    def _stop_loading(self, *_args) -> None:
        self.loading_overlay.stop()
        self.canvas.hud.clear_message(_LOADING_MESSAGE)

    def _on_load_failed(self) -> None:
        self._stop_loading()
        self.canvas.clear()
        # With nothing else open, a black canvas after the toast expires is a dead end.
        self.empty_state.setVisible(not self.state.uploaded_files)

    def _on_session_emptied(self) -> None:
        """Last file was unloaded/cleared: blank the viewer (the removed image must
        not linger with no way to dismiss it) and bring the empty-state hint back."""
        self._stop_loading()
        self.canvas.clear()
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
                        # be upscaled into it (see GPUEngine._calculate_layout_dims).
                        min(APP_CONFIG.preview_render_size, max(buffer.shape[:2])),
                        finish=finish_conf,
                    )
                    buffer = np.array(pil_img).astype(np.float32) / 255.0
                except Exception as e:
                    logger.error(f"Border preview failure: {e}")

        # Shared with the filmstrip thumbnail, so the same frame cannot render two different
        # colors in the two places (see display_transform_params).
        display_cs, monitor_bytes, proof = self.controller.display_transform_params(
            splash=bool(shown("splash")), proofed=bool(shown("proof", True))
        )
        self.canvas.update_buffer(buffer, display_cs, content_rect=content_rect, monitor_icc_bytes=monitor_bytes, proof=proof)
        # An export frame of a new size opens at 100%: Export Size is for judging pixels. An edit
        # that keeps the size keeps the zoom and pan.
        if shown("export_view") and buffer.shape[:2] != self._export_size_shape:
            self._export_size_shape = buffer.shape[:2]
            self.canvas.zoom_to_percent(100.0)

    def _refresh_image_info(self) -> None:
        """Updates the frame info in the canvas strip."""
        st = self.state
        if not st.current_file_path:
            self.canvas.hud.set_zoom_note("")
            self.canvas.hud.set_advisory("")
            self.canvas.hud.update_info("", "")
            return
        self.canvas.hud.set_advisory(self._canvas_advisory())
        w, h = st.original_res
        proof = ""
        if st.soft_proof_enabled:
            proof = os.path.splitext(os.path.basename(st.proof_icc_path))[0] if st.proof_icc_path else tr("Export profile")
        self.canvas.hud.update_info(
            *frame_info(
                st.canvas_info_level,
                st.config,
                os.path.basename(st.current_file_path),
                f"{w} x {h} px",
                self.canvas.overlay.recipe(brief=st.canvas_info_level == INFO_BASIC, with_frame=False),
                frame_position(self.controller.session.asset_model, st.selected_file_idx),
                proof,
            )
        )
        self._on_zoom_info_changed(self.canvas.zoom_level)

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
        note = self.canvas.zoom_note()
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
