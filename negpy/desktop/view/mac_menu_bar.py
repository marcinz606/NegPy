"""The macOS menu bar: File, Edit, View, Window and Help.

Only macOS gets one. Qt hands it to the global bar there, at no cost in window space;
Windows and Linux draw a QMenuBar inside the window, and NegPy has no use for a strip of
chrome above the canvas. Nothing here is new functionality — every item runs something a
button, a window control or a keyboard shortcut already runs.

An item earns its place: most people use it often, or a Mac user looks for it here. A menu holds
about ten, so a new item replaces an old one. A job for one kind of frame or one panel stays
there, and Find Control or Action… finds everything.

An item that acts on the main window is gray while a dialog or another window is in front, but not
while a floating panel is.

**Key equivalents are only ever ⌘ combinations.** AppKit dispatches a menu key equivalent
before Qt's shortcut machinery sees the event, so a bare-key equivalent ("?" for Keyboard
Shortcuts) would fire while the user types into the film-strip search box, and an Option
combination would eat the character it composes. Items bound to those keys are listed
without a key; their QShortcut still works. ``_menu_key`` is the one place that decides.

**An item that acts on the main window has its key only while a menu is open.** The key is there to
be read. The QShortcut runs it the rest of the time, because AppKit would run ⌘C after a plain key
pressed later, and pause for a menu flash at each repeat of a held ⌘Z.

Items dispatch through ``ShortcutManager.action_for``, so a menu item and its shortcut can
never run different code, and ``sync_shortcuts`` re-reads the bindings after a rebind.
"""

from negpy.kernel.system.i18n import tr

import sys
from typing import TYPE_CHECKING, Callable, Optional

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QAction, QDesktopServices, QKeySequence
from PyQt6.QtWidgets import QApplication, QMenu, QMenuBar

from negpy.desktop.view.file_actions import TRASH_LABEL, _targets
from negpy.desktop.view.keyboard_shortcuts import _reset_selected
from negpy.desktop.view.mac_window import add_globe_full_screen_key, disable_automatic_menu_items, keep_menu_keys_as_bound
from negpy.desktop.view.shortcut_registry import key_for
from negpy.desktop.view.window_menu import MENU_KEYS, WindowMenu
from negpy.kernel.system.text import count_of
from negpy.kernel.system.version import ISSUES_PAGE

if TYPE_CHECKING:
    from negpy.desktop.view.main_window import MainWindow


def _menu_key(key: str) -> QKeySequence:
    """A menu key equivalent for ``key``, or an empty one. ⌘ combinations only — see the
    module docstring."""
    return QKeySequence(key) if key and "Ctrl+" in key else QKeySequence()


def _always() -> bool:
    return True


class MacMenuBar(QMenuBar):
    """The application-wide menu bar.

    It has no parent, which is what makes it application-wide on macOS. A bar owned by the
    main window is only shown while that window is in front — Qt syncs the active window's
    bar, and the live view, the calibration window and a floating panel have none, so the
    menus blinked out of the bar whenever one of them took focus.
    """

    def __init__(self, window: "MainWindow") -> None:
        super().__init__(None)
        self._window = window
        self._keyed: list[tuple[QAction, str]] = []
        self._gated: list[tuple[QAction, str, Callable[[], bool]]] = []
        self._toggles: list[tuple[QAction, Callable[[], bool]]] = []

        # Apple's order: the app's own menus, then Window, Help.
        self.app_menu = self._build_app()
        self.file_menu = self._build_file()
        self.edit_menu = self._build_edit()
        self.view_menu = self._build_view()
        self.window_menu = WindowMenu(window, self)
        self.addMenu(self.window_menu)
        self.help_menu = self._build_help()

        self._open: set[QMenu] = set()
        for menu in (self.file_menu, self.edit_menu, self.view_menu, self.help_menu):
            menu.aboutToShow.connect(lambda menu=menu: self._opened(menu))
            menu.aboutToHide.connect(lambda menu=menu: self._closed(menu))

        self.sync_shortcuts()

    def _menu(self, title: str) -> QMenu:
        menu = QMenu(title, self)
        self.addMenu(menu)
        return menu

    def _handler(self, text: str, action_id: str) -> Callable[[], None]:
        handler = self._window.shortcut_manager.action_for(action_id)
        if handler is None:
            raise KeyError(f"No shortcut action for menu item {text!r} ({action_id!r})")
        return handler

    def _add(
        self,
        menu: QMenu,
        text: str,
        *,
        action_id: str = "",
        slot: Optional[Callable[[], None]] = None,
        key: str = "",
        role: QAction.MenuRole = QAction.MenuRole.NoRole,
    ) -> QAction:
        run = slot or self._handler(text, action_id)
        action = QAction(text, self)
        # Window titles carry the open file's name, and Qt's macOS merge heuristic moves any
        # item whose text looks like "about", "settings" or "quit" into the application menu.
        # NoRole is the default so an item stays where it was put, whatever a frame is called;
        # only Preferences asks for a merge, by passing its own role.
        action.setMenuRole(role)
        action.triggered.connect(lambda _checked=False: run())
        if action_id:
            self._keyed.append((action, action_id))
        elif key:
            action.setShortcut(_menu_key(key))
        menu.addAction(action)
        return action

    def _add_main(
        self,
        menu: QMenu,
        text: str,
        *,
        action_id: str = "",
        slot: Optional[Callable[[], None]] = None,
        ready: Callable[[], bool] = _always,
        checked: Optional[Callable[[], bool]] = None,
    ) -> QAction:
        """An item that acts on the main window: gray unless ``ready``, with a checkmark while
        ``checked``."""
        action = self._add(menu, text, slot=slot or self._handler(text, action_id))
        self._gated.append((action, action_id, ready))
        if checked is not None:
            action.setCheckable(True)
            self._toggles.append((action, checked))
        return action

    def _main_in_front(self) -> bool:
        """Whether the main window owns the keyboard. A floating panel counts as part of it, as
        it does for a QShortcut."""
        active = QApplication.activeWindow()
        if active is not None and active.windowType() == Qt.WindowType.Tool:
            owner = active.parentWidget()
            active = owner.window() if owner is not None else active
        return active is self._window

    def _opened(self, menu: QMenu) -> None:
        self._open.add(menu)
        self.refresh()

    def _closed(self, menu: QMenu) -> None:
        """With no menu open an item has no key and is not gray, since what it needs can change before a
        menu next opens."""
        self._open.discard(menu)
        if self._open:
            return  # moving along the bar can open the next menu before this one closes
        for action, _action_id, _ready in self._gated:
            action.setShortcut(QKeySequence())
            action.setEnabled(True)
        self.act_full_screen.setEnabled(True)

    def refresh(self) -> None:
        """Match the items to the main window, just before a menu opens."""
        front = self._main_in_front()
        for action, action_id, ready in self._gated:
            action.setShortcut(_menu_key(key_for(action_id)) if action_id else QKeySequence())
            action.setEnabled(front and ready())
        for action, checked in self._toggles:
            action.setChecked(checked())
        self.act_reset.setText(tr("Reset Settings") if self._one_frame() else self._reset_selected_label())
        self.act_full_screen.setEnabled(QApplication.activeModalWidget() is None and not self._window.isMinimized())
        self.act_full_screen.setText(tr("Exit Full Screen") if self._window.isFullScreen() else tr("Enter Full Screen"))

    def _frame_open(self) -> bool:
        return bool(self._window.state.current_file_path)

    def _one_frame(self) -> bool:
        return self._window.controller.session.selection_is_open_frame()

    def _reset_selected_label(self) -> str:
        return tr("Reset {value}…", value=count_of(len(self._window.state.selected_indices), "frame").title())

    def _reset(self) -> None:
        """The same choice as in the frame's right-click menu: a selection is asked about first."""
        controller = self._window.controller
        if self._one_frame():
            controller.session.reset_settings()
        elif not controller.selection_is_hidden():
            _reset_selected(self._window, controller)

    def _frames_selected(self) -> bool:
        """Not the same as an open frame: a search that hides it leaves it on screen, selected no more."""
        return bool(_targets(self._window.state))

    def _frames_shown(self) -> bool:
        return self._window.controller.session.asset_model.rowCount() > 0

    def _canvas_ready(self) -> bool:
        """A frame is open and on screen: the Light Table takes the canvas away."""
        return self._frame_open() and not self._window.light_table_active()

    def _build_file(self) -> QMenu:
        window = self._window
        menu = self._menu(tr("File"))
        self._add_main(menu, tr("Add Files…"), slot=window.file_browser.prompt_add_files)
        self._add_main(menu, tr("Add Folder…"), slot=window.file_browser.prompt_add_folder)
        self._add_main(menu, tr("Import Folder as a Roll…"), action_id="import_roll")
        menu.addSeparator()
        self._add_main(menu, tr("Export"), action_id="export", ready=self._frame_open)
        self._add_main(menu, tr("Contact Sheet…"), action_id="contact_sheet", ready=self._frames_shown)
        menu.addSeparator()
        self._add_main(menu, tr("Show in Finder"), action_id="show_in_folder", ready=lambda: self._frames_selected() and self._one_frame())
        self._add_main(menu, TRASH_LABEL, action_id="move_to_trash", ready=self._frames_selected)
        return menu

    def _build_edit(self) -> QMenu:
        state = self._window.state

        def can_copy() -> bool:
            return self._frame_open() or self._frames_selected()

        menu = self._menu(tr("Edit"))
        self._add_main(menu, tr("Undo"), action_id="undo", ready=lambda: self._frame_open() and state.can_undo)
        self._add_main(menu, tr("Redo"), action_id="redo", ready=lambda: self._frame_open() and state.can_redo)
        menu.addSeparator()
        self._add_main(menu, tr("Copy Settings"), action_id="copy", ready=can_copy)
        self._add_main(menu, tr("Copy Settings + Bounds"), action_id="copy_with_bounds", ready=can_copy)
        self._add_main(menu, tr("Paste Settings…"), action_id="paste", ready=lambda: self._frame_open() and state.clipboard is not None)
        menu.addSeparator()
        self.act_reset = self._add_main(menu, tr("Reset Settings"), slot=self._reset, ready=lambda: state.selected_file_idx >= 0)
        menu.addSeparator()
        self._add_main(menu, tr("Find Frame or Roll"), action_id="focus_search")
        return menu

    def _build_view(self) -> QMenu:
        window = self._window
        state = window.state
        menu = self._menu(tr("View"))
        self._add_main(menu, tr("Fit to Window"), action_id="fit_view", ready=self._canvas_ready)
        self._add_main(menu, tr("Zoom 100%"), action_id="zoom_100", ready=self._canvas_ready)
        self._add_main(menu, tr("Zoom 200%"), action_id="zoom_200", ready=self._canvas_ready)
        menu.addSeparator()
        # By slot, so it never takes a key: a held key shows the comparison until it is
        # released, and a menu item has no release.
        self._add_main(
            menu,
            tr("Before / After"),
            slot=window.controller.toggle_compare,
            ready=self._canvas_ready,
            checked=lambda: state.compare_mode,
        )
        self._add_main(
            menu,
            tr("Light Table"),
            action_id="toggle_light_table",
            ready=self._frames_shown,
            checked=window.light_table_active,
        )
        self._add_main(
            menu,
            tr("Reference View"),
            action_id="toggle_reference",
            # Its pane is beside the canvas, so the Light Table leaves it, and it outlives the frame.
            ready=lambda: self._frame_open() or window.reference_pane.isVisible(),
            checked=lambda: window.reference_pane.isVisible(),
        )
        self._add_main(menu, tr("HQ Preview"), action_id="toggle_hq", checked=lambda: state.hq_preview)
        menu.addSeparator()
        self._add_main(menu, tr("Film Strip"), action_id="toggle_film_strip", checked=window.film_strip_expanded)
        self._add_main(menu, tr("Controls"), action_id="toggle_right_panel", checked=lambda: window.drawer.isVisible())
        menu.addSeparator()
        self.act_full_screen = self._add(menu, tr("Enter Full Screen"), slot=self._toggle_full_screen, key=MENU_KEYS["full_screen"])
        return menu

    def _toggle_full_screen(self) -> None:
        if QApplication.activeModalWidget() is not None or self._window.isMinimized():
            return
        self._window.setWindowState(self._window.windowState() ^ Qt.WindowState.WindowFullScreen)

    def _build_app(self) -> QMenu:
        """About and Preferences, which macOS moves into the application menu. Their roles are
        the exception to the NoRole rule above."""
        menu = self._menu(tr("NegPy"))
        self._add(menu, tr("About NegPy"), action_id="show_about", role=QAction.MenuRole.AboutRole)
        self._add(menu, tr("Preferences…"), action_id="open_preferences", role=QAction.MenuRole.PreferencesRole)
        return menu

    def _build_help(self) -> QMenu:
        menu = self._menu(tr("Help"))
        self._add_main(menu, tr("Find Control or Action…"), action_id="command_palette")
        menu.addSeparator()
        self._add(menu, tr("Take the Tour"), slot=self._window.show_tutorial)
        self._add(menu, tr("Keyboard Shortcuts…"), action_id="show_shortcuts")
        self._add(menu, tr("Customize Shortcuts…"), slot=self._open_shortcut_editor)
        self._add(menu, tr("Analysis Panel Guide…"), action_id="show_analysis_help")
        menu.addSeparator()
        # No registry entry: the item exists only in this bar, and a binding would advertise
        # it in the shortcut editor and the ? overlay on Windows and Linux, where nothing
        # can run it.
        self._add(menu, tr("Report an Issue…"), slot=self._report_an_issue)
        self._add(menu, tr("Check for Updates…"), action_id="check_for_updates")
        return menu

    def sync_shortcuts(self) -> None:
        """Re-read the keys that work with no menu open from the live bindings. Called after a rebind,
        or the retired key would keep working from the menu."""
        for action, action_id in self._keyed:
            action.setShortcut(_menu_key(key_for(action_id)))

    def _open_shortcut_editor(self) -> None:
        self._window.shortcut_manager.open_editor(self._window)

    @staticmethod
    def _report_an_issue() -> None:
        QDesktopServices.openUrl(QUrl(ISSUES_PAGE))


def install_mac_menus(window: "MainWindow") -> Optional[MacMenuBar]:
    """Give ``window`` the macOS menu bar. Returns None on every other platform, which keeps
    its menu-bar-free layout. Call after the shortcut manager exists: the items dispatch
    through it.
    """
    if sys.platform != "darwin":
        return None
    # Before the bar: AppKit reads these once.
    disable_automatic_menu_items()
    keep_menu_keys_as_bound()
    bar = MacMenuBar(window)
    add_globe_full_screen_key()
    return bar
