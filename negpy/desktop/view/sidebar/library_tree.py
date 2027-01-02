from negpy.kernel.system.i18n import language, tr
import os
from typing import Any

import qtawesome as qta
from PyQt6.QtCore import QDateTime, QLocale, QModelIndex, QObject, QPoint, QRect, QRunnable, QSize, Qt, QThreadPool, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QIcon, QKeySequence, QPainter, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QStyle,
    QStyledItemDelegate,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QTreeWidgetItemIterator,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.view.sidebar.roll import BATCH_ANALYSIS_TOOLTIP
from negpy.desktop.view.sidebar.scan_output import NEW_ROLL_TIP
from negpy.desktop.view.confirm import (
    confirm_delete_named,
    confirm_delete_several,
    confirm_load_roll,
    warn_invalid_roll_name,
)
from negpy.desktop.view.widgets.file_dialogs import last_open_folder
from negpy.desktop.view.widgets.rename_roll_dialog import RenameRollDialog
from negpy.desktop.view.keyboard_shortcuts import _unload_all, remove_missing_frames, reset_open_roll, restore_removed_frames
from negpy.desktop.view.shortcut_registry import label_with_shortcut, tooltip_with_shortcut
from negpy.desktop.view.styles.templates import (
    TOOLBAR_BUTTON_HEIGHT,
    TOOLBAR_ICON_SIZE,
    hint_label,
    labeled_action,
    wrap_tooltip,
)
from negpy.desktop.view.widgets.flat_rows import ICON, more_rect, paint_fill, paint_more, paint_pill
from negpy.desktop.view.widgets.collapsible import headless_card
from negpy.desktop.view.widgets.roll_details import RollDetails
from negpy.desktop.view.widgets.sort_button import SortButton
from negpy.desktop.view.widgets.wheel_glide import WheelGlide
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.workers.roll_photos import spread
from negpy.kernel.system.text import count_of
from negpy.services.assets import rolls
from negpy.services.assets.composites import frame_paths, saved_composites
from negpy.services.assets.library import folder_counts, folder_image_paths, folder_label
from negpy.services.assets.rehome import (
    RELINK_FOLDER_TAKEN,
    RELINK_NOT_A_FOLDER,
    RELINK_NOT_A_FOLDER_ROLL,
    entry_folder_missing,
    folder_fits_roll,
    folder_roll_missing,
    folders_moved_with,
    gone_folders_for,
    missing_member_folders,
    roll_missing,
)
from negpy.services.assets.triplets import applied_triplets
from negpy.services.assets.presets import is_valid_preset_name
from negpy.services.assets.gear import GearProfiles
from negpy.features.process.models import ProcessMode

# What Delete loses: the whole roll record. A frame's shared edit is per file and stays; an edit made
# only in the roll has no other way back. A deleted folder roll's folder is dismissed, so Refresh skips it.
_DELETE_FOLDER_ROLL = tr(
    "The files and their shared edits stay. The folder roll's settings, Roll Analysis baseline, film base, scenes, "
    "card locks and the edits made only in this roll are lost. Refresh will not add it again."
)
_DELETE_SET_ROLL = tr(
    "The files and their shared edits stay. The virtual roll's list of frames, settings, Roll Analysis baseline, film base, "
    "scenes, card locks and the edits made only in this roll are lost."
)
_DELETE_FOLDER_ROW = tr(
    "The files and their shared edits stay. Each roll's settings, Roll Analysis baseline, film base, scenes, "
    "card locks and the edits made only in that roll are lost. Refresh will not add these rolls again."
)
_DELETE_SEVERAL = tr(
    "The files and their shared edits stay. Each roll's settings, Roll Analysis baseline, film base, scenes, "
    "card locks and the edits made only in that roll are lost. Refresh will not add a deleted folder roll again."
)
_DELETE_SEVERAL_SETS = tr("A virtual roll loses its list of frames too.")

_ROLL_ID_ROLE = Qt.ItemDataRole.UserRole
_MISSING_ROLE = Qt.ItemDataRole.UserRole + 1
_NAME_ROLE = Qt.ItemDataRole.UserRole + 2
_FOLDER_ROLE = Qt.ItemDataRole.UserRole + 3
_RELINK_MESSAGES = {
    RELINK_FOLDER_TAKEN: tr("Another roll already uses that folder."),
    RELINK_NOT_A_FOLDER: tr("That folder is not available."),
    RELINK_NOT_A_FOLDER_ROLL: tr("This roll no longer exists as a folder roll."),
}
# What the details card says of a roll (count, film mode, stock, scenes, date), or a folder row's roll count.
_DETAIL_ROLE = Qt.ItemDataRole.UserRole + 4
# The film mode's (name, dot color); ("", "") for none.
_MODE_ROLE = Qt.ItemDataRole.UserRole + 5
_FRAMES_ROLE = Qt.ItemDataRole.UserRole + 6
# A folder row's roll-name prefix ("a/b"): the row's identity, since rolls from two disk trees can share it.
_PREFIX_ROLE = Qt.ItemDataRole.UserRole + 7
# What the disk check looks up: a folder roll's folder, or a virtual roll's list of member paths.
_PATH_ROLE = Qt.ItemDataRole.UserRole + 8
# A virtual roll's last disk check: (a folder of its frames is gone, count of frames not on disk), or None before one.
_GONE_ROLE = Qt.ItemDataRole.UserRole + 9
# The amber words on a roll's row when files are not on disk; "" for none.
_NOTE_ROLE = Qt.ItemDataRole.UserRole + 10
# The files the details card shows.
_PHOTOS_ROLE = Qt.ItemDataRole.UserRole + 11
_DONE_ROLE = Qt.ItemDataRole.UserRole + 12


def _gone(item: QTreeWidgetItem) -> tuple[bool, int]:
    return item.data(0, _GONE_ROLE) or (False, 0)


_ROW = 28
# Above a folder row, and between a folder's rolls and the roll after them.
_GROUP_GAP = THEME.space_lg

# The Setup card's names and the Film Strip's mode colors.
_MODES = {
    ProcessMode.C41: (tr("Color"), THEME.mode_c41),
    ProcessMode.BW: (tr("B&W"), THEME.mode_bw),
    ProcessMode.E6: (tr("Slide"), THEME.mode_e6),
}


class _DiskCheckSignals(QObject):
    done = pyqtSignal(object)


class _DiskCheck(QRunnable):
    """Looks up which folders and files are gone off the UI thread: a dead network path can block for long.
    A folder roll gets True when its folder is gone; a virtual roll gets (a folder is gone, count of gone frames).
    Keeps QRunnable's auto-delete: the pool then owns a started check, so it outlives a tree that goes away first."""

    def __init__(self, paths: dict[str, Any]) -> None:
        super().__init__()
        self.paths = paths
        self.signals = _DiskCheckSignals()

    def run(self) -> None:
        self.signals.done.emit({roll_id: (path, _disk_state(path)) for roll_id, path in self.paths.items()})


def _disk_state(path: Any) -> Any:
    if isinstance(path, str):
        return not os.path.isdir(path)
    present = {folder: os.path.isdir(folder) for folder in {os.path.dirname(p) for p in path}}
    gone = sum(not present[os.path.dirname(p)] or not os.path.exists(p) for p in path)
    return (not all(present.values()), gone)


def _name_parts(entry: dict) -> list[str]:
    """A folder roll's name as its folders and itself; a virtual roll's name is one part, whatever it holds."""
    name = entry.get("name", "")
    return name.split(rolls.ROLL_PATH_SEP) if entry.get("kind") == "folder" else [name]


def _short_date(timestamp: float) -> str:
    date = QDateTime.fromSecsSinceEpoch(int(timestamp)).date()
    same_year = date.year() == QDateTime.currentDateTime().date().year()
    # The UI's language, not the system's: the month reads in the language around it.
    return QLocale(language()).toString(date, "d MMM" if same_year else "d MMM yyyy")


class _RollDelegate(QStyledItemDelegate):
    """A roll row: its name, film mode and photo count in columns, the open roll marked with an Open
    pill, a done roll with a check and a dimmer name. A folder row heads its rolls with a line and how many it holds."""

    def __init__(self, tree: QTreeWidget, active_roll):
        super().__init__(tree)
        self._tree = tree
        self._active_roll = active_roll

    def gap(self, index) -> int:
        """The space above a row, which its fill, ⋮ and chevron leave out."""
        above = next((r for r in range(index.row() - 1, -1, -1) if not self._tree.isRowHidden(r, index.parent())), None)
        if above is None:
            return 0
        return _GROUP_GAP if None in (index.data(_ROLL_ID_ROLE), index.siblingAtRow(above).data(_ROLL_ID_ROLE)) else 0

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        return QSize(option.rect.width(), _ROW + self.gap(index))

    def paint(self, p: QPainter, option, index) -> None:
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        row = option.rect.adjusted(0, self.gap(index), 0, 0)
        rect = row.adjusted(0, 1, 0, -1)
        roll_id = index.data(_ROLL_ID_ROLE)
        is_open = roll_id is not None and roll_id == self._active_roll()
        hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        paint_fill(p, rect, current=is_open, hover=hover and roll_id is not None, selected=selected)

        font = QFont(option.font)
        font.setPixelSize(THEME.font_size_base)
        small = QFont(font)
        small.setPixelSize(THEME.font_size_small)
        name_font = QFont(font)
        name_font.setWeight(QFont.Weight(THEME.weight_semibold if is_open or roll_id is None else THEME.weight_regular))
        metrics, small_metrics = QFontMetrics(name_font), QFontMetrics(small)
        x = rect.left() + THEME.space_lg
        right = more_rect(row).left() - THEME.space_md
        name = index.data(Qt.ItemDataRole.DisplayRole) or ""

        def small_text(text: str, left: int, width: int, color: str, align=Qt.AlignmentFlag.AlignLeft) -> None:
            p.setFont(small)
            p.setPen(QColor(color))
            p.drawText(QRect(left, rect.top(), width, rect.height()), Qt.AlignmentFlag.AlignVCenter | align, text)

        def name_text(color: str, room: int) -> int:
            text = metrics.elidedText(name, Qt.TextElideMode.ElideRight, room)
            p.setFont(name_font)
            p.setPen(QColor(color))
            p.drawText(QRect(x, rect.top(), room, rect.height()), Qt.AlignmentFlag.AlignVCenter, text)
            return metrics.horizontalAdvance(text)

        if roll_id is None:
            detail = index.data(_DETAIL_ROLE) or ""
            width = small_metrics.horizontalAdvance(detail)
            small_text(detail, right - width, width, THEME.text_hint)
            end = x + name_text(THEME.text_secondary, right - width - 2 * THEME.space_lg - x)
            y = rect.center().y()
            p.setPen(QColor(THEME.border_primary))
            p.drawLine(end + THEME.space_lg, y, max(end + THEME.space_lg, right - width - THEME.space_lg), y)
            p.restore()
            return

        icon = index.data(Qt.ItemDataRole.DecorationRole)
        if icon is not None:
            icon.paint(p, QRect(x, rect.center().y() - ICON // 2, ICON, ICON))
            x += ICON + THEME.space_md
        # text_hint is too dim on the chips.
        ink = THEME.text_secondary if is_open or selected else THEME.text_hint
        if not index.data(_MISSING_ROLE):
            count = small_metrics.horizontalAdvance("0000")
            small_text(str(index.data(_FRAMES_ROLE) or 0), right - count, count, ink, Qt.AlignmentFlag.AlignRight)
            mode, dot = index.data(_MODE_ROLE) or ("", "")
            dot_width = 7 + THEME.space_md
            width = dot_width + max(small_metrics.horizontalAdvance(label) for label, _color in _MODES.values())
            right -= count + THEME.space_lg + width
            if mode:
                small_text(mode, right + dot_width, width - dot_width, ink)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(dot))
                p.drawEllipse(right, rect.center().y() - 3, 7, 7)
            right -= THEME.space_lg
        done = bool(index.data(_DONE_ROLE))
        if done:
            qta.icon("ph.check", color=ink).paint(p, QRect(right - ICON, rect.center().y() - ICON // 2, ICON, ICON))
            right -= ICON + THEME.space_lg
        note = index.data(_NOTE_ROLE)
        if note:
            width = small_metrics.horizontalAdvance(note)
            small_text(note, right - width, width, THEME.warn_amber)
            right -= width + THEME.space_lg
        if is_open:
            right = paint_pill(p, right, rect.center().y(), tr("Open"), small, accent=True) - THEME.space_lg
        name_text(THEME.text_secondary if done and not (is_open or selected) else THEME.text_primary, right - x)
        if hover or selected or is_open:
            paint_more(p, row)
        p.restore()


class _RollTree(QTreeWidget):
    """A press on a roll's ⋮, or a right click, asks for that row's menu instead of picking it."""

    menu_requested = pyqtSignal(QPoint)

    def __init__(self) -> None:
        super().__init__()
        self.setMouseTracking(True)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setIndentation(THEME.space_2xl)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self.menu_requested)

    def _gap(self, index: QModelIndex) -> int:
        delegate = self.itemDelegate()
        return delegate.gap(index) if isinstance(delegate, _RollDelegate) else 0

    def drawBranches(self, painter, rect, index) -> None:  # noqa: N802
        super().drawBranches(painter, rect.adjusted(0, self._gap(index), 0, 0), index)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = event.position().toPoint()
        index = self.indexAt(pos)
        row = self.visualRect(index).adjusted(0, self._gap(index), 0, 0) if index.isValid() else QRect()
        if index.data(_ROLL_ID_ROLE) is not None and more_rect(row).contains(pos):
            self.menu_requested.emit(pos)
            return
        super().mousePressEvent(event)


class LibraryTree(QWidget):
    """The library: every Roll imported or built, in one flat-colored tree.

    A folder is only ever an import source, never something browsed live: importing
    recognizes it (or, for a parent full of scan folders, recognizes each folder
    with images under it as its own roll in one pass), and from then on the roll -- not the path
    -- is what is opened, renamed or deleted. NegPy owns nothing on disk here.
    Refresh finds new roll folders under those parents and marks rolls whose folder is gone.

    Click selects and shows the roll in the details card, double-click or Enter opens it --
    opening is the expensive step, so it waits for the second click.
    """

    new_roll_requested = pyqtSignal()
    rolls_changed = pyqtSignal()  # a roll was imported, renamed or deleted
    folder_roll_created = pyqtSignal(str)  # a folder was recognized as a roll for the first time

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.repo = controller.session.repo
        self._sort_order, self._sort_descending = self._saved_sort()
        self._gear = None
        # True while the tree opens folders on its own, so the saved state ignores those expands.
        self._auto_expanding = False
        self._filtering = False
        self._shown_open_roll = None
        self._collapsed: set[str] = set()
        self._init_ui()
        self._pending_drop: list[str] = []
        self.setAcceptDrops(True)
        # Deferred: files_changed fires before the session saves its triplets.
        self._count_timer = QTimer(self)
        self._count_timer.setSingleShot(True)
        self._count_timer.setInterval(0)
        self._count_timer.timeout.connect(self.refresh_active_count)
        controller.session.files_changed.connect(self._count_timer.start)
        controller.roll_folder_missing.connect(self.locate_folder)
        self._checking = False
        self._recheck = False
        self._disk_check: _DiskCheck | None = None
        app = QApplication.instance()
        if app is not None:
            app.applicationStateChanged.connect(self._on_app_state_changed)
        self.reload()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(THEME.space_sm)

        self.details = RollDetails(self.controller.asset_store)
        self.details.open_requested.connect(lambda: self._on_details(self.controller.open_roll))
        self.details.locate_requested.connect(lambda: self._on_details(self.locate_folder))
        self.details.menu_requested.connect(self._show_details_menu)
        self.details_card = headless_card(self.details)
        layout.addWidget(self.details_card)

        self.filter_input = QLineEdit()
        self.filter_input.setPlaceholderText(tr("Filter rolls…"))
        self.filter_input.setClearButtonEnabled(True)
        self.filter_input.addAction(qta.icon("ph.magnifying-glass", color=THEME.text_secondary), QLineEdit.ActionPosition.LeadingPosition)
        self.filter_input.setFixedHeight(TOOLBAR_BUTTON_HEIGHT)
        self.filter_input.setMinimumWidth(40)
        self.filter_input.textChanged.connect(self._apply_filter)
        self.apply_shortcut_tooltips()

        self.sort_btn = SortButton((("name", tr("Name")), ("date", tr("Date Added"))), tr("Sort the roll list, or hide the done rolls"))
        self.sort_btn.setAccessibleName(tr("Sort the roll list, or hide the done rolls"))
        self.sort_btn.order_selected.connect(lambda order: self.set_sort(order, self._sort_descending, save=True))
        self.sort_btn.direction_selected.connect(lambda descending: self.set_sort(self._sort_order, descending, save=True))

        sort_menu = self.sort_btn.menu()
        sort_menu.addSeparator()
        self.hide_done_action = sort_menu.addAction(tr("Hide Done Rolls"))
        self.hide_done_action.setCheckable(True)
        self.hide_done_action.setChecked(bool(self.repo.get_global_setting("library_hide_done", False)))
        self.hide_done_action.toggled.connect(self._on_hide_done)

        self.new_roll_btn = QToolButton()
        self.new_roll_btn.setIcon(qta.icon("np.film-strip", color=THEME.text_primary))
        self.new_roll_btn.setText(tr("Scan New Roll…"))
        self.new_roll_btn.setToolTip(wrap_tooltip(NEW_ROLL_TIP))
        self.new_roll_btn.clicked.connect(lambda: self.new_roll_requested.emit())

        self.import_btn = QToolButton()
        self.import_btn.setIcon(qta.icon("ph.folder-plus", color=THEME.text_primary))
        self.import_btn.setText(tr("Import"))
        self.import_btn.setToolTip(wrap_tooltip(tr("Import a folder as a roll, or its subfolders as one roll each")))
        self.import_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        import_menu = QMenu(self.import_btn)
        import_menu.addAction(tr("Import Folder as a Roll…")).triggered.connect(self.prompt_import_folder)
        import_menu.addAction(tr("Import Subfolders as Rolls…")).triggered.connect(self.prompt_import_subfolders)
        self.import_btn.setMenu(import_menu)

        self.more_btn = QToolButton()
        self.more_btn.setObjectName("toolbar_overflow")
        self.more_btn.setIcon(qta.icon("np.dots-vertical", color=THEME.text_primary))
        self.more_btn.setToolTip(tr("Refresh, Discovery Filters and Index Library"))
        self.more_btn.setAccessibleName(tr("More"))
        self.more_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        more_menu = QMenu(self.more_btn)
        more_menu.setToolTipsVisible(True)
        self.refresh_action = more_menu.addAction(tr("Refresh"))
        self.refresh_action.setToolTip(tr("Find new rolls in imported folders, and recount the frames of each roll."))
        self.refresh_action.triggered.connect(self.refresh)
        self.filters_action = more_menu.addAction(tr("Discovery Filters…"))
        self.filters_action.setToolTip(tr("Discovery Filters: folder names that importing subfolders and Refresh skip"))
        self.filters_action.triggered.connect(self.edit_discovery_filters)
        # Opt-in (Preferences); hidden until then. Decodes and embeds every photo
        # under library_roots once, so search by meaning can rank the whole library,
        # not just the open roll -- an explicit action, never automatic.
        self.index_action = more_menu.addAction(tr("Index Library"))
        self.index_action.setToolTip(tr("Index the library, so search by meaning covers every roll."))
        self.index_action.triggered.connect(self.controller.index_library)
        self.index_action.setVisible(False)
        self.more_btn.setMenu(more_menu)

        for btn in (self.sort_btn, self.new_roll_btn, self.import_btn, self.more_btn):
            btn.setProperty("boxed", True)
            btn.setIconSize(QSize(TOOLBAR_ICON_SIZE, TOOLBAR_ICON_SIZE))
            btn.setFixedHeight(TOOLBAR_BUTTON_HEIGHT)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
        for btn in (self.sort_btn, self.import_btn):
            btn.setProperty("dropdown", True)
        # The search field needs the width; the menu ticks the order in use.
        self.sort_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        for btn in (self.new_roll_btn, self.import_btn):
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.set_sort(self._sort_order, self._sort_descending)

        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(THEME.space_sm)
        toolbar.addWidget(self.filter_input, 1)
        for btn in (self.sort_btn, self.new_roll_btn, self.import_btn, self.more_btn):
            toolbar.addWidget(btn)
        self._toolbar = toolbar
        layout.addLayout(toolbar)

        self.tree = _RollTree()
        self.tree.setObjectName("roll_tree")
        WheelGlide(self.tree)
        # Qt derives the step from the rows at the end of the tree, and the gaps above some of them would count.
        self.tree.verticalScrollBar().setSingleStep(_ROW)
        self.tree.setColumnCount(1)
        self.tree.setHeaderHidden(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setItemDelegate(_RollDelegate(self.tree, lambda: self.controller.state.active_roll_id))
        self.tree.itemDoubleClicked.connect(self._on_double_clicked)
        self.tree.menu_requested.connect(self._show_context_menu)
        self.tree.itemSelectionChanged.connect(self._show_details)
        self.tree.itemExpanded.connect(lambda item: self._remember_folder(item, collapsed=False))
        self.tree.itemCollapsed.connect(lambda item: self._remember_folder(item, collapsed=True))
        # A scoped shortcut rather than an event filter: a filter object that outlives the tree, or
        # is collected before it, aborts Qt during teardown.
        for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            shortcut = QShortcut(QKeySequence(key), self.tree)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(self.open_selection)
        layout.addWidget(self.tree, 1)

        self.tally_label = hint_label("")
        self.tally_label.linkActivated.connect(lambda _: self.hide_done_action.setChecked(False))
        layout.addWidget(self.tally_label)

        # An empty library is told what a roll is, with the import it needs in reach.
        self.empty_label = QWidget()
        empty_col = QVBoxLayout(self.empty_label)
        empty_col.setContentsMargins(THEME.space_2xl, THEME.space_2xl * 2, THEME.space_2xl, THEME.space_2xl * 2)
        empty_col.setSpacing(THEME.space_lg)
        icon = QLabel()
        icon.setPixmap(qta.icon("np.bookshelf", color=THEME.text_muted).pixmap(34, 34))
        title = QLabel(tr("No rolls yet"))
        title.setStyleSheet(f"color: {THEME.text_primary}; font-size: {THEME.font_size_header}px; font-weight: {THEME.weight_semibold};")
        hint = hint_label(tr("A folder roll holds a folder of scans, and a virtual roll holds frames you saved."))
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        first = labeled_action(
            "ph.folder-plus", tr("Import Folder as a Roll…"), tr("Make one folder of scans a roll and open it"), primary=True
        )
        first.clicked.connect(self.prompt_import_folder)
        many = labeled_action("", tr("Import Subfolders as Rolls…"), tr("Make each folder of scans under a parent a roll of its own"))
        many.clicked.connect(self.prompt_import_subfolders)
        drop_hint = hint_label(tr("Or drop a folder here"))
        drop_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for widget in (icon, title, hint, first, many, drop_hint):
            # An aligned item gets its size hint, which holds too few lines for a wrapped label.
            empty_col.addWidget(widget, 0, Qt.AlignmentFlag(0) if widget is hint else Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.empty_label)
        layout.addStretch(0)

    def add_toolbar_button(self, btn: QWidget) -> None:
        self._toolbar.addWidget(btn)
        QWidget.setTabOrder(self.more_btn, btn)

    def apply_shortcut_tooltips(self) -> None:
        tip = tooltip_with_shortcut(tr("Show only the rolls whose name, folder, film or other facts hold this text"), "focus_search")
        self.filter_input.setToolTip(wrap_tooltip(tip))

    def focus_filter_bar(self) -> bool:
        """Focus the roll filter and select its text."""
        if self.tree.isHidden():
            return False
        # A floating panel is a window of its own, and only the active window gets the keys.
        self.activateWindow()
        self.filter_input.setFocus()
        self.filter_input.selectAll()
        return True

    def close_filter_bar(self) -> None:
        self.filter_input.clear()

    def _details_item(self) -> QTreeWidgetItem | None:
        """The roll the details card shows: the current one of the selection, else the open roll."""
        selected = [item for item in self.tree.selectedItems() if item.data(0, _ROLL_ID_ROLE) is not None]
        if selected:
            current = self.tree.currentItem()
            return next((item for item in selected if item is current), selected[-1])
        active = self.controller.state.active_roll_id
        return next((item for item in self._roll_items() if item.data(0, _ROLL_ID_ROLE) == active), None)

    def _show_details(self) -> None:
        # A rebuild clears the selection on its way; it calls this once it is done.
        if self._auto_expanding:
            return
        item = self._details_item()
        if item is None:
            self.details.show_nothing()
            return
        roll_id = item.data(0, _ROLL_ID_ROLE)
        defaults = (rolls.roll_for_id(self.repo, roll_id) or {}).get("defaults") or {}
        self.details.show_roll(
            roll_id,
            item.text(0),
            item.data(0, _DETAIL_ROLE) or "",
            item.data(0, _PHOTOS_ROLE) or [],
            defaults.get("process_mode") or "",
            is_open=roll_id == self.controller.state.active_roll_id,
            missing=bool(item.data(0, _MISSING_ROLE)),
        )

    def _on_details(self, act) -> None:
        item = self._details_item()
        if item is not None:
            act(item.data(0, _ROLL_ID_ROLE))

    def _show_details_menu(self, pos: QPoint) -> None:
        item = self._details_item()
        if item is not None:
            self._show_menu(item, pos)

    def prompt_import_folder(self) -> bool:
        """Import Folder as a Roll: recognize one folder and open it.

        Returns whether anything was imported, so the empty-state prompt (Library
        button with nothing in the library yet) knows whether it can proceed.
        """
        start = self.repo.get_global_setting("last_open_folder", "") or ""
        path = QFileDialog.getExistingDirectory(self, tr("Import Folder as a Roll"), start)
        if not path:
            return False
        return self.import_folder(path)

    def import_folder(self, path: str) -> bool:
        """Make one folder a roll and open it; a folder with no images imports its subfolders."""
        self.repo.save_global_setting("last_open_folder", path)
        images, _ = folder_counts(path)
        if not images:
            return self.import_subfolders(path)
        if not confirm_load_roll(self, self.repo, images, folder_label(path)):
            return False
        is_new = rolls.folder_roll_id_for_path(self.repo, path) is None
        self.controller.open_library_folder(path)
        self.reload()
        self.rolls_changed.emit()
        if is_new:
            self.folder_roll_created.emit(path)
        return True

    def prompt_import_subfolders(self) -> bool:
        """Import Subfolders as Rolls: every folder with images under a chosen parent,
        at any depth, becomes its own roll without opening any of them."""
        start = self.repo.get_global_setting("last_open_folder", "") or ""
        parent = QFileDialog.getExistingDirectory(self, tr("Import Subfolders as Rolls"), start)
        if not parent:
            return False
        self.repo.save_global_setting("last_open_folder", parent)
        return self.import_subfolders(parent)

    def import_subfolders(self, parent: str) -> bool:
        """Recognize every roll folder under *parent*, without opening any of them."""
        roll_ids = self.controller.import_subfolders_as_rolls(parent)
        if not roll_ids:
            self.controller.set_status(tr("No folders with images found in “{value}”", value=folder_label(parent)), 4000)
            return False
        self.controller.set_status(
            tr("Imported {value} from “{value1}”", value=count_of(len(roll_ids), "roll"), value1=folder_label(parent)), 3000
        )
        self.reload()
        self.rolls_changed.emit()
        return True

    def import_dropped(self, folders: list[str]) -> bool:
        """One folder goes to import_folder; several become rolls and none opens."""
        if len(folders) == 1:
            return self.import_folder(folders[0])
        roll_ids: list[str] = []
        # A parent sorts before its subfolders, so it is an import source before they take their names.
        for folder in sorted(set(folders)):
            if folder_counts(folder)[0]:
                roll_ids.append(self.controller.recognize_library_folder(folder))
            else:
                roll_ids += self.controller.import_subfolders_as_rolls(folder)
        roll_ids = list(dict.fromkeys(roll_ids))
        if not roll_ids:
            self.controller.set_status(tr("No folders with images found"), 4000)
            return False
        self.controller.set_status(tr("Imported {value}", value=count_of(len(roll_ids), "roll")), 3000)
        self.reload()
        self.rolls_changed.emit()
        return True

    @staticmethod
    def _dropped_folders(mime) -> list[str]:
        """The dropped folders, or [] unless every URL is a local folder."""
        if not mime.hasUrls():
            return []
        urls = mime.urls()
        if not all(url.isLocalFile() for url in urls):
            return []
        paths = [os.path.normpath(url.toLocalFile()) for url in urls]
        return paths if paths and all(os.path.isdir(path) for path in paths) else []

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        # An ignored drag goes on to the main window, which loads files as it always has.
        if self._dropped_folders(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        folders = self._dropped_folders(event.mimeData())
        if not folders:
            event.ignore()
            return
        event.acceptProposedAction()
        # The import can walk a tree and open a modal, so it runs after the OS drag session ends.
        self._pending_drop = folders
        QTimer.singleShot(0, self._import_after_drop)

    def _import_after_drop(self) -> None:
        folders, self._pending_drop = self._pending_drop, []
        if not folders:
            return
        window = self.window()
        window.raise_()
        window.activateWindow()
        self.import_dropped(folders)

    def edit_discovery_filters(self) -> bool:
        """Edit the folder-name filters discovery skips, one per line."""
        text, ok = QInputDialog.getMultiLineText(
            self,
            tr("Discovery Filters"),
            tr(
                "One filter per line. A folder that matches is skipped, with everything in it.\n"
                "Text matches any part of the name, ignoring case: export skips old_exports.\n"
                "* is a wildcard, and the filter must match the whole name: raw_* skips raw_01."
            ),
            "\n".join(rolls.discovery_filters(self.repo)),
        )
        if ok:
            rolls.set_discovery_filters(self.repo, text.splitlines())
            self.refresh()
        return ok

    def _saved_sort(self) -> tuple[str, bool]:
        """The roll list's own sort. Before it had one it followed the Film Strip, so an
        unset one starts from the Film Strip's (Scene reads as Name: rolls have no scenes)."""
        order = self.repo.get_global_setting("library_sort_order")
        descending = self.repo.get_global_setting("library_sort_descending")
        if order is None:
            order = self.repo.get_global_setting("file_sort_order") or "name"
            descending = self.repo.get_global_setting("file_sort_descending")
        return ("date" if order == "date" else "name"), bool(descending)

    def set_sort(self, order: str, descending: bool, save: bool = False) -> None:
        """Order the roll list, independently of the Film Strip's own sort."""
        self.sort_btn.show_order(order, descending)
        self.sort_btn.setText(self.sort_btn.order_action(order).text())
        if save:
            self.repo.save_global_setting("library_sort_order", order)
            self.repo.save_global_setting("library_sort_descending", descending)
        if (order, descending) == (self._sort_order, self._sort_descending):
            return
        self._sort_order = order
        self._sort_descending = descending
        self.reload()

    def _sorted(self, entries: list, skip: int) -> list:
        """In the order picked; a name sorts without its first *skip* folders, which the list does not show."""
        if self._sort_order == "date":
            return sorted(entries, key=lambda pair: pair[1].get("created_at", 0.0), reverse=self._sort_descending)
        return sorted(
            entries,
            key=lambda pair: [part.casefold() for part in _name_parts(pair[1])[skip if pair[1].get("kind") == "folder" else 0 :]],
            reverse=self._sort_descending,
        )

    def sync_ui(self) -> None:
        """Shows Index Library only once the feature is on, and only once the model
        is actually downloaded -- clicking it before that would have nothing to run."""
        from negpy.services.assets import semantic_model

        enabled = self.controller.state.semantic_search_enabled
        self.index_action.setVisible(enabled)
        self.index_action.setEnabled(bool(enabled and semantic_model.clip_model_ready()))
        if self.controller.state.active_roll_id != self._shown_open_roll:
            # The open roll's mark follows the session, which never rebuilds the tree.
            self.tree.viewport().update()
            # Hide Done Rolls leaves the open roll in view.
            self._apply_filter()
            self._show_open_roll()
            self._show_details()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.check_folders()

    def _on_app_state_changed(self, state) -> None:
        if state == Qt.ApplicationState.ApplicationActive and self.isVisible():
            self.check_folders()

    def check_folders(self) -> None:
        """Re-checks every roll's folders on a worker thread and updates the rows in place."""
        if self._checking:
            self._recheck = True
            return
        self._recheck = False
        paths = {item.data(0, _ROLL_ID_ROLE): item.data(0, _PATH_ROLE) for item in self._roll_items() if item.data(0, _PATH_ROLE)}
        if not paths:
            return
        self._checking = True
        check = _DiskCheck(paths)
        self._disk_check = check
        check.signals.done.connect(self._apply_folder_check)
        QThreadPool.globalInstance().start(check)

    def _apply_folder_check(self, result: dict) -> None:
        self._checking = False
        changed = False
        for item in self._roll_items():
            roll_id = item.data(0, _ROLL_ID_ROLE)
            checked = result.get(roll_id)
            if checked is None or checked[0] != item.data(0, _PATH_ROLE):
                continue
            state = checked[1]
            if isinstance(state, bool):
                if state == bool(item.data(0, _MISSING_ROLE)):
                    continue
                missing = state
            else:
                state = tuple(state)
                if state == item.data(0, _GONE_ROLE):
                    continue
                missing = bool(checked[0]) and state[1] == len(checked[0])
            entry = rolls.roll_for_id(self.repo, roll_id)
            if entry is None:
                continue
            item.setData(0, _MISSING_ROLE, missing)
            if not isinstance(state, bool):
                item.setData(0, _GONE_ROLE, state)
            self._set_detail(item, roll_id, entry)
            self._set_tooltips(item, entry, missing)
            changed = True
        if changed:
            self._apply_filter()
            self._show_details()
        self.tree.viewport().update()
        if self._recheck:
            self.check_folders()

    def refresh(self) -> None:
        """Refresh: rediscover rolls under the imported parents, then re-read every count."""
        found, dropped = self.controller.rediscover_rolls()
        self.reload()
        if found or dropped:
            new, hidden = count_of(found, "roll"), count_of(dropped, "roll")
            if found and dropped:
                message = tr(
                    "Found {value}. Discovery Filters hid {value1}. A hidden roll keeps its settings and shows again when you remove its filter.",
                    value=new,
                    value1=hidden,
                )
            elif dropped:
                message = tr(
                    "Discovery Filters hid {value}. A hidden roll keeps its settings and shows again when you remove its filter.",
                    value=hidden,
                )
            else:
                message = tr("Found {value}", value=new)
            self.controller.set_status(message, 6000 if dropped else 3000)
            self.rolls_changed.emit()

    def reload(self) -> None:
        # Selecting a roll expands its folder to show it.
        self._auto_expanding = True
        try:
            self._rebuild()
        finally:
            self._auto_expanding = False
        self._show_open_roll()
        self._show_details()
        self.check_folders()

    def _show_open_roll(self) -> None:
        """Open the folders above the open roll and scroll to its row."""
        roll_id = self._shown_open_roll = self.controller.state.active_roll_id
        item = next((item for item in self._roll_items() if item.data(0, _ROLL_ID_ROLE) == roll_id), None)
        if item is None:
            return
        self._auto_expanding = True
        try:
            parent = item.parent()
            while parent is not None:
                parent.setExpanded(True)
                parent = parent.parent()
        finally:
            self._auto_expanding = False
        self.tree.scrollToItem(item)

    def _rebuild(self) -> None:
        selected = self._selected_roll_id()
        # Read each time: a rename in rolls.py carries the saved rows to their new names.
        saved = self.repo.get_global_setting(rolls.COLLAPSED_FOLDERS_KEY, [])
        self._collapsed = {key for key in saved if isinstance(key, str)} if isinstance(saved, list) else set()
        self.tree.clear()
        entries = rolls.all_rolls_sorted(self.repo)
        skip = self._shared_root([_name_parts(entry) for _roll_id, entry in entries if entry.get("kind") == "folder"])
        entries = self._sorted(entries, skip)
        self.empty_label.setVisible(not entries)
        self.tree.setVisible(bool(entries))
        self.details_card.setVisible(bool(entries))
        self.filter_input.setEnabled(bool(entries))
        if not entries:
            self.close_filter_bar()
        stock_ids = {(entry.get("defaults") or {}).get("film_stock_id") for _roll_id, entry in entries} - {None, ""}
        self._gear = GearProfiles.load_library() if stock_ids else None
        # A folder roll named "a/b/c" sits under folder rows "a" and "a/b", placed where
        # their first roll falls in the sort. One row can hold rolls from several folders
        # of one name, so it keeps every folder path under it.
        folders: dict[str, QTreeWidgetItem] = {}
        for roll_id, entry in entries:
            parts = _name_parts(entry)
            parent = self.tree.invisibleRootItem()
            for depth in range(1 + skip, len(parts)):
                key = rolls.ROLL_PATH_SEP.join(parts[:depth])
                folder_path = entry.get("folder_path", "").rstrip("/\\")
                for _ in range(len(parts) - depth):
                    folder_path = os.path.dirname(folder_path)
                if key not in folders:
                    folders[key] = self._make_folder_item(parts[depth - 1])
                    folders[key].setData(0, _PREFIX_ROLE, key)
                    parent.addChild(folders[key])
                self._add_folder_path(folders[key], folder_path)
                parent = folders[key]
            parent.addChild(self._make_item(roll_id, entry, parts[-1]))
        self._nest_parent_rolls(folders)
        self._merge_single_rolls(folders)
        for item in folders.values():
            item.setExpanded(item.data(0, _PREFIX_ROLE) not in self._collapsed)
        if not self._collapsed <= folders.keys():
            self._collapsed &= folders.keys()
            self._save_collapsed()
        # Without folder rows there is nothing to expand, so the rows start at the edge.
        self.tree.setRootIsDecorated(bool(folders))
        self._apply_filter()
        if selected:
            self._select_roll(selected)

    @staticmethod
    def _shared_root(names: list[list[str]]) -> int:
        """1 when one folder holds every folder roll and has folders in it, so its row would only indent the list; else 0.
        A lone folder of rolls keeps its row, because its name can be the only date "01" has."""
        nested = max((len(parts) for parts in names), default=0) > 2
        return int(nested and all(len(parts) > 1 for parts in names) and len({parts[0] for parts in names}) == 1)

    def _merge_single_rolls(self, folders: dict[str, QTreeWidgetItem]) -> None:
        """A folder row with one roll becomes that roll's row, named "folder / roll"."""
        for key in sorted(folders, key=lambda prefix: prefix.count(rolls.ROLL_PATH_SEP), reverse=True):
            row = folders[key]
            if row.childCount() != 1 or row.child(0).data(0, _ROLL_ID_ROLE) is None:
                continue
            parent = row.parent() or self.tree.invisibleRootItem()
            index = parent.indexOfChild(row)
            item = row.takeChild(0)
            item.setText(0, f"{row.text(0)} / {item.text(0)}")
            parent.takeChild(index)
            parent.insertChild(index, item)
            del folders[key]

    def _nest_parent_rolls(self, folders: dict[str, QTreeWidgetItem]) -> None:
        """Move each folder roll whose folder is a folder row's folder to the top of that row,
        found by path, so a roll renamed by label stays in its row. A row beside its roll
        takes the roll's place in the sort."""
        rows: dict[str, list[tuple[str, QTreeWidgetItem]]] = {}
        for prefix, row in folders.items():
            for path in row.data(0, _FOLDER_ROLE):
                rows.setdefault(os.path.normcase(os.path.normpath(path)), []).append((prefix, row))
        root = self.tree.invisibleRootItem()
        for item in self._roll_items():
            path = item.data(0, _PATH_ROLE)
            row = self._row_for(item, rows.get(os.path.normcase(os.path.normpath(path)), [])) if isinstance(path, str) and path else None
            parent = item.parent() or root
            if row is None or row is parent:
                continue
            index = parent.indexOfChild(item)
            parent.takeChild(index)
            if (row.parent() or root) is parent and parent.indexOfChild(row) > index:
                parent.insertChild(index, parent.takeChild(parent.indexOfChild(row)))
            row.insertChild(0, item)
        # A row whose only roll moved into another row holds nothing; deepest first, so its parent follows.
        for key in sorted(folders, key=lambda prefix: prefix.count(rolls.ROLL_PATH_SEP), reverse=True):
            if not folders[key].childCount():
                (folders[key].parent() or root).removeChild(folders.pop(key))

    @staticmethod
    def _row_for(item: QTreeWidgetItem, candidates: list[tuple[str, QTreeWidgetItem]]) -> QTreeWidgetItem | None:
        """Of the rows that hold the roll's folder, the one whose prefix starts the roll's name, else the deepest."""
        name = item.data(0, _NAME_ROLE) or ""
        matching = [c for c in candidates if name.startswith(c[0] + rolls.ROLL_PATH_SEP)] or candidates
        return max(matching, key=lambda c: c[0].count(rolls.ROLL_PATH_SEP))[1] if matching else None

    def _remember_folder(self, item: QTreeWidgetItem, collapsed: bool) -> None:
        key = item.data(0, _PREFIX_ROLE)
        if self._auto_expanding or not key:
            return
        # A rename in rolls.py may have carried saved rows since the last rebuild.
        saved = self.repo.get_global_setting(rolls.COLLAPSED_FOLDERS_KEY, [])
        self._collapsed |= {k for k in saved if isinstance(k, str)} if isinstance(saved, list) else set()
        if (key in self._collapsed) == collapsed:
            return
        if collapsed:
            self._collapsed.add(key)
        else:
            self._collapsed.discard(key)
        self._save_collapsed()

    def _save_collapsed(self) -> None:
        self.repo.save_global_setting(rolls.COLLAPSED_FOLDERS_KEY, sorted(self._collapsed))

    @staticmethod
    def _make_folder_item(name: str) -> QTreeWidgetItem:
        """A folder row: groups rolls, is not a roll itself, so it opens and selects nothing."""
        item = QTreeWidgetItem([name])
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        item.setData(0, _FOLDER_ROLE, [])
        return item

    @staticmethod
    def _add_folder_path(item: QTreeWidgetItem, folder_path: str) -> None:
        paths = item.data(0, _FOLDER_ROLE)
        if folder_path and os.path.normcase(os.path.normpath(folder_path)) not in {os.path.normcase(os.path.normpath(p)) for p in paths}:
            paths = [*paths, folder_path]
            item.setData(0, _FOLDER_ROLE, paths)
            item.setToolTip(0, "\n".join(paths))

    def _leaf_roll_ids(self, item: QTreeWidgetItem) -> list[str]:
        """The rolls shown under *item*: the Library filter hides the others."""
        ids = []
        for child in (item.child(i) for i in range(item.childCount())):
            if child.isHidden():
                continue
            roll_id = child.data(0, _ROLL_ID_ROLE)
            ids.extend(self._leaf_roll_ids(child) if roll_id is None else [roll_id])
        return ids

    def _leaf_count(self, item: QTreeWidgetItem) -> int:
        return sum(
            self._leaf_count(child) if child.data(0, _ROLL_ID_ROLE) is None else 1
            for child in (item.child(i) for i in range(item.childCount()))
        )

    def _all_items(self) -> list[QTreeWidgetItem]:
        items = []
        it = QTreeWidgetItemIterator(self.tree)
        while it.value():
            items.append(it.value())
            it += 1
        return items

    def _roll_items(self) -> list[QTreeWidgetItem]:
        return [item for item in self._all_items() if item.data(0, _ROLL_ID_ROLE) is not None]

    def _folder_items(self) -> list[QTreeWidgetItem]:
        return [item for item in self._all_items() if item.data(0, _FOLDER_ROLE)]

    def _make_item(self, roll_id: str, entry: dict, label: str) -> QTreeWidgetItem:
        is_folder = entry.get("kind") == "folder"
        folder_path = entry.get("folder_path", "")
        # A virtual roll's frames are looked up by the disk check, off the UI thread.
        missing = entry_folder_missing(entry)
        item = QTreeWidgetItem([label])
        item.setData(0, _ROLL_ID_ROLE, roll_id)
        item.setData(0, _NAME_ROLE, entry.get("name", ""))
        item.setData(0, _MISSING_ROLE, missing)
        item.setData(0, _PATH_ROLE, folder_path if is_folder else list(entry.get("member_paths") or ()))
        self._set_detail(item, roll_id, entry)
        self._set_tooltips(item, entry, missing)
        return item

    @staticmethod
    def _set_tooltips(item: QTreeWidgetItem, entry: dict, missing: bool) -> None:
        folder_path = entry.get("folder_path", "")
        if (_gone(item))[1]:
            item.setToolTip(0, tr("Some frames of this virtual roll are not on disk"))
            item.setToolTip(1, tr("Right-click the roll to locate a moved folder or to remove the missing frames."))
            return
        if missing:
            item.setToolTip(0, tr("Folder not found on disk: {path}", path=folder_path))
            item.setToolTip(1, tr("The folder is not on disk. Right-click the roll and choose Locate Folder…, or delete the roll."))
            return
        item.setToolTip(1, "")
        item.setToolTip(
            0,
            tr("Folder roll: {path}", path=folder_path)
            if entry.get("kind") == "folder"
            else tr("Virtual roll: a fixed list of frames that new files never join"),
        )

    def _set_detail(self, item: QTreeWidgetItem, roll_id: str, entry: dict) -> None:
        """What the row and the details card say of a roll: its photos, film mode, stock, scenes and import date."""
        missing = item.data(0, _MISSING_ROLE)
        done = bool(entry.get("done"))
        item.setData(0, _DONE_ROLE, done)
        # The delegate paints the check, which a screen reader cannot see.
        item.setData(0, Qt.ItemDataRole.AccessibleDescriptionRole, tr("done") if done else None)
        # Only what is out of the ordinary has an icon: missing files, and a virtual roll.
        if missing:
            item.setIcon(0, qta.icon("ph.warning", color=THEME.warn_amber))
        else:
            item.setIcon(0, QIcon() if entry.get("kind") == "folder" else qta.icon("np.list-search", color=THEME.text_secondary))
        if missing:
            note = tr("folder missing") if entry.get("kind") == "folder" else tr("files missing")
            detail = f"{note} · {tr('done')}" if done else note
            for role, value in ((_DETAIL_ROLE, detail), (_NOTE_ROLE, note), (_MODE_ROLE, ("", "")), (_FRAMES_ROLE, 0), (_PHOTOS_ROLE, [])):
                item.setData(0, role, value)
            return
        defaults = entry.get("defaults") or {}
        paths = self._frame_paths(roll_id, entry)
        frames = len(paths)
        item.setData(0, _FRAMES_ROLE, frames)
        item.setData(0, _PHOTOS_ROLE, spread(paths))
        parts = [count_of(frames, "photo")]
        gone = (_gone(item))[1]
        if gone:
            parts.append(count_of(gone, "missing", "missing"))
        item.setData(0, _NOTE_ROLE, count_of(gone, "missing", "missing") if gone else "")
        removed = self.controller.removed_frame_count(roll_id) if entry.get("kind") == "folder" else 0
        if removed:
            parts.append(count_of(removed, "removed", "removed"))
        if done:
            parts.append(tr("done"))
        mode = defaults.get("process_mode")
        label, color = _MODES.get(ProcessMode(mode), ("", "")) if mode else ("", "")
        if label:
            parts.append(label)
        stock = self._gear.get_film_stock(defaults.get("film_stock_id", "")) if self._gear is not None else None
        if stock is not None:
            parts.append(stock.resolved_display_name)
        if entry.get("scenes"):
            parts.append(count_of(len(entry["scenes"]), "scene"))
        if entry.get("created_at"):
            parts.append(tr("added {date}", date=_short_date(entry["created_at"])))
        item.setData(0, _DETAIL_ROLE, " · ".join(parts))
        item.setData(0, _MODE_ROLE, (label, color))

    def _apply_filter(self) -> None:
        """Hide the rolls the filter box or Hide Done Rolls rules out, a folder row with them, and say how
        many show. A typed filter searches every roll, the done ones too."""
        needle = self.filter_input.text().strip().casefold()
        hide_done = self.hide_done_action.isChecked() and not needle
        active = self.controller.state.active_roll_id
        shown = 0
        rolls_ = self._roll_items()
        for item in rolls_:
            visible = not needle or needle in f"{item.data(0, _NAME_ROLE)} {item.data(0, _DETAIL_ROLE) or ''}".casefold()
            if hide_done and item.data(0, _DONE_ROLE) and item.data(0, _ROLL_ID_ROLE) != active:
                visible = False
            item.setHidden(not visible)
            shown += visible
        for item in reversed(self._folder_items()):
            matches, held = len(self._leaf_roll_ids(item)), count_of(self._leaf_count(item), "roll")
            item.setHidden(not matches)
            item.setData(0, _DETAIL_ROLE, tr("{shown} of {total}", shown=matches, total=held) if matches < self._leaf_count(item) else held)
        self._open_matches(bool(needle))
        total = len(rolls_)
        if needle:
            text = tr("{shown} of {total}", shown=shown, total=count_of(total, "roll"))
        elif shown < total:
            text = f'{tr("{shown} of {total}", shown=shown, total=count_of(total, "roll"))} · <a href="#done">{tr("Show Done Rolls")}</a>'
        else:
            frames = sum(item.data(0, _FRAMES_ROLE) or 0 for item in rolls_)
            text = f"{count_of(total, 'roll')} · {count_of(frames, 'photo')}"
        self.tally_label.setText(text)
        self.tally_label.setVisible(bool(total))

    def _open_matches(self, filtering: bool) -> None:
        """A filter opens the folders that hold its matches; without one they go back to how the user left them."""
        if not filtering and not self._filtering:
            return
        self._auto_expanding = True
        try:
            for item in self._folder_items():
                item.setExpanded(filtering or item.data(0, _PREFIX_ROLE) not in self._collapsed)
        finally:
            self._auto_expanding = False
        if self._filtering and not filtering:
            self._show_open_roll()
        self._filtering = filtering

    def _frame_paths(self, roll_id: str, entry: dict) -> set[str]:
        if entry.get("kind") == "folder":
            skip = {os.path.normcase(os.path.normpath(p)) for p in entry.get("excluded_paths") or ()}
            paths = [p for p in folder_image_paths(entry.get("folder_path", "")) if os.path.normcase(os.path.normpath(p)) not in skip]
        else:
            paths = entry.get("member_paths") or ()
        triplets = applied_triplets(self.repo, self.controller.rgb_scan_mode_for_roll(roll_id))
        return frame_paths(paths, saved_composites(self.repo), triplets)

    def refresh_active_count(self) -> None:
        """Re-read the open roll's count: a capture or a grouping changes it under a built tree."""
        roll_id = self.controller.state.active_roll_id
        entry = rolls.roll_for_id(self.repo, roll_id) if roll_id else None
        for item in self._roll_items() if entry else ():
            if item.data(0, _ROLL_ID_ROLE) == roll_id and not item.data(0, _MISSING_ROLE):
                self._set_detail(item, roll_id, entry)
                self._apply_filter()
                self._show_details()

    def _selected_roll_id(self):
        item = self.tree.currentItem()
        return item.data(0, _ROLL_ID_ROLE) if item is not None else None

    def _select_roll(self, roll_id) -> None:
        for item in self._roll_items():
            if item.data(0, _ROLL_ID_ROLE) == roll_id:
                item.setSelected(True)
                self.tree.setCurrentItem(item)
                return

    def _on_double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        roll_id = item.data(0, _ROLL_ID_ROLE)
        if roll_id is not None:
            self.controller.open_roll(roll_id)

    def open_selection(self) -> None:
        """Enter: open the current roll."""
        item = self.tree.currentItem()
        if item is not None and item.data(0, _ROLL_ID_ROLE) is not None:
            self.controller.open_roll(item.data(0, _ROLL_ID_ROLE))

    def _selected_roll_items(self) -> list[tuple]:
        return [
            (item.data(0, _ROLL_ID_ROLE), item.data(0, _NAME_ROLE))
            for item in self.tree.selectedItems()
            if item.data(0, _ROLL_ID_ROLE) is not None and not item.isHidden()
        ]

    def _show_context_menu(self, pos) -> None:
        self._show_menu(self.tree.itemAt(pos), self.tree.viewport().mapToGlobal(pos))

    def _show_menu(self, item: QTreeWidgetItem | None, global_pos: QPoint) -> None:
        """Only what works on *item* now; an import, when there is no row under the pointer."""
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        if item is not None and item.data(0, _FOLDER_ROLE):
            menu.addAction(tr("Delete…")).triggered.connect(lambda: self._delete_folder(item))
        elif item is not None and item.data(0, _ROLL_ID_ROLE) is not None:
            roll_id = item.data(0, _ROLL_ID_ROLE)
            selection = self._selected_roll_items()
            if len(selection) > 1 and roll_id in dict(selection):
                ids = [selected_id for selected_id, _name in selection]
                all_done = all((rolls.roll_for_id(self.repo, i) or {}).get("done") for i in ids)
                label = (
                    tr("Mark {value} Rolls as Not Done", value=len(ids)) if all_done else tr("Mark {value} Rolls as Done", value=len(ids))
                )
                menu.addAction(label).triggered.connect(lambda: self._set_done(ids, not all_done))
                menu.addAction(tr("Delete {value} Rolls…", value=len(selection))).triggered.connect(lambda: self._delete_rolls(selection))
            else:
                name = item.data(0, _NAME_ROLE)
                menu.addAction(tr("Open")).triggered.connect(lambda: self.controller.open_roll(roll_id))
                done = bool(item.data(0, _DONE_ROLE))
                # No shortcut label: the shortcut acts on the open roll, not the one clicked here.
                done_action = menu.addAction(tr("Mark as Not Done") if done else tr("Mark as Done"))
                done_action.triggered.connect(lambda: self._set_done([roll_id], not done))
                is_active = roll_id == self.controller.state.active_roll_id
                if is_active:
                    menu.addAction(label_with_shortcut(tr("Unload All…"), "close_roll")).triggered.connect(
                        lambda: _unload_all(self, self.controller)
                    )
                    analyze_action = menu.addAction(tr("Roll Analysis"))
                    analyze_action.setToolTip(BATCH_ANALYSIS_TOOLTIP)
                    analyze_action.triggered.connect(self.controller.request_batch_normalization)
                menu.addAction(tr("Rename…")).triggered.connect(lambda: self._rename_roll(roll_id, name))
                folders_gone, gone = _gone(item)
                if folders_gone or folder_roll_missing(self.repo, roll_id):
                    locate_action = menu.addAction(tr("Locate Folder…"))
                    locate_action.setToolTip(
                        tr("Point this roll at its folder after the folder was renamed or moved")
                        if not folders_gone
                        else tr("Point this roll's frames at the folders they were moved to")
                    )
                    locate_action.triggered.connect(lambda: self.locate_folder(roll_id))
                if gone:
                    missing_action = menu.addAction(label_with_shortcut(tr("Remove Missing Frames…"), "remove_missing_frames"))
                    missing_action.setToolTip(tr("Take the frames whose files are not on disk out of this roll"))
                    missing_action.triggered.connect(lambda: self._remove_missing(roll_id))
                choice, reason = self.controller.save_choice(roll_id)
                if choice != "hidden":
                    # No shortcut label: the shortcut acts on the open roll, not the one clicked here.
                    folder_action = menu.addAction(tr("Save to Folder Roll"))
                    folder_action.setToolTip(reason or tr("Make this virtual roll the folder roll of its folder"))
                    folder_action.setEnabled(choice == "ready")
                    folder_action.triggered.connect(lambda: self._save_to_folder_roll(roll_id))
                is_folder = (rolls.roll_for_id(self.repo, roll_id) or {}).get("kind") == "folder"
                if is_folder and self.controller.removed_frame_count(roll_id):
                    restore_action = menu.addAction(label_with_shortcut(tr("Restore Removed Frames…"), "restore_removed_frames"))
                    restore_action.setToolTip(tr("Bring back the frames that Remove from Roll took out of this roll"))
                    restore_action.triggered.connect(lambda: self._restore_removed(roll_id))
                if is_active:
                    reset_action = menu.addAction(label_with_shortcut(tr("Reset Roll…"), "reset_open_roll"))
                    reset_action.setToolTip(tr("Reset the roll's settings, baseline and scenes, and every frame in it"))
                    reset_action.triggered.connect(lambda: reset_open_roll(self, self.controller))
                menu.addAction(tr("Delete…")).triggered.connect(lambda: self._delete_roll(roll_id, name))
        else:
            menu.addAction(tr("Import Folder as a Roll…")).triggered.connect(self.prompt_import_folder)
            menu.addAction(tr("Import Subfolders as Rolls…")).triggered.connect(self.prompt_import_subfolders)
        menu.exec(global_pos)

    def _on_hide_done(self, hide: bool) -> None:
        self.repo.save_global_setting("library_hide_done", hide)
        self._apply_filter()

    def _set_done(self, roll_ids: list[str], done: bool) -> None:
        """Updates the rows in place: a reload reads every roll's folder."""
        rolls.set_rolls_done(self.repo, roll_ids, done)
        for item in self._roll_items():
            entry = rolls.roll_for_id(self.repo, item.data(0, _ROLL_ID_ROLE))
            if entry is not None and item.data(0, _ROLL_ID_ROLE) in roll_ids:
                self._set_detail(item, item.data(0, _ROLL_ID_ROLE), entry)
        self._apply_filter()
        self._show_details()
        entry = rolls.roll_for_id(self.repo, roll_ids[0]) or {}
        value = f"“{rolls.roll_leaf_name(entry)}”" if len(roll_ids) == 1 else count_of(len(roll_ids), "roll")
        self.controller.set_status(
            tr("Marked {value} as done", value=value) if done else tr("Marked {value} as not done", value=value), 3000
        )

    def toggle_open_roll_done(self) -> None:
        """The shortcut: mark the open roll as done, or clear the mark."""
        roll_id = self.controller.state.active_roll_id
        entry = rolls.roll_for_id(self.repo, roll_id) if roll_id else None
        if entry is not None:
            self._set_done([roll_id], not entry.get("done"))

    def locate_open_roll_folder(self) -> None:
        """The shortcut: locate the open roll's folder when it is gone."""
        roll_id = self.controller.state.active_roll_id
        if roll_id and roll_missing(self.repo, roll_id):
            self.locate_folder(roll_id)

    def locate_folder(self, roll_id: str) -> None:
        """Ask for the renamed or moved folder of a roll, then relink and open it."""
        self.reload()
        entry = rolls.roll_for_id(self.repo, roll_id) or {}
        if entry.get("kind") != "folder":
            self._locate_member_folders(roll_id, entry)
            return
        old_path = entry.get("folder_path") or ""
        start = os.path.dirname(old_path.rstrip("/\\"))
        folder = QFileDialog.getExistingDirectory(
            self,
            tr("Locate Folder for “{name}”", name=entry.get("name", "")),
            start if os.path.isdir(start) else last_open_folder(self.repo),
        )
        if not folder:
            return
        folder = os.path.normpath(folder)
        if not folder_counts(folder)[0]:
            QMessageBox.warning(self, tr("Locate Folder"), tr("That folder holds no supported images."))
            return
        if not folder_fits_roll(self.repo, roll_id, folder):
            QMessageBox.warning(self, tr("Locate Folder"), tr("That folder does not hold the photos this roll has edits for."))
            return
        reason = self.controller.relink_roll(roll_id, folder)
        if reason:
            QMessageBox.warning(self, tr("Locate Folder"), _RELINK_MESSAGES.get(reason, _RELINK_MESSAGES[RELINK_NOT_A_FOLDER_ROLL]))
            return
        self.reload()
        self.rolls_changed.emit()

    def _locate_member_folders(self, roll_id: str, entry: dict) -> None:
        """Ask for the gone folders of a virtual roll's frames, in any order, then repoint the frames and open the roll.
        Each chosen folder replaces the gone folder whose files it holds: the macOS picker shows no title.
        Folders that moved with it are found without a prompt."""
        gone = missing_member_folders(entry)
        moves = []
        while gone:
            start = os.path.dirname(gone[0])
            while start and not os.path.isdir(start) and os.path.dirname(start) != start:
                start = os.path.dirname(start)
            folder = QFileDialog.getExistingDirectory(
                self,
                tr("Locate Folder for “{name}”", name=entry.get("name", "")),
                start if os.path.isdir(start) else last_open_folder(self.repo),
            )
            if not folder:
                break
            folder = os.path.normpath(folder)
            fits = gone_folders_for(entry, gone, folder)
            if len(fits) != 1:
                QMessageBox.warning(
                    self,
                    tr("Locate Folder"),
                    tr("That folder holds none of this roll's missing frames.")
                    if not fits
                    else tr(
                        "That folder fits more than one missing folder of this roll: {names}.",
                        names=", ".join(f"“{os.path.basename(f)}”" for f in fits),
                    ),
                )
                continue
            for old, target in folders_moved_with(entry, gone, fits[0], folder):
                gone.remove(old)
                moves.append((old, target))
        if not moves:
            return
        self.controller.relink_member_folders(roll_id, moves)
        self.reload()
        self.rolls_changed.emit()

    def _rename_roll(self, roll_id: str, current_name: str) -> None:
        entry = rolls.roll_for_id(self.repo, roll_id)
        is_folder = bool(entry) and entry.get("kind") == "folder"
        # Rename changes the roll's own folder name; the folder rows above it stay.
        prefix = ""
        if is_folder and rolls.ROLL_PATH_SEP in current_name:
            prefix, current_name = current_name.rsplit(rolls.ROLL_PATH_SEP, 1)

        dlg = RenameRollDialog(current_name, self, folder_backed=is_folder, repo=self.repo)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name, rename_folder = dlg.name(), dlg.rename_folder()

        if not name or (name == current_name and not rename_folder):
            return
        if not is_valid_preset_name(name):
            warn_invalid_roll_name(self, tr("Rename Roll"))
            return

        if rename_folder:
            if not self.controller.request_rename_roll(roll_id, name, True):
                QMessageBox.warning(
                    self,
                    tr("Rename Roll"),
                    tr("Could not rename the folder on disk. Check that no other folder has that name and that you may rename it."),
                )
                return
        rolls.rename_roll(self.repo, roll_id, f"{prefix}{rolls.ROLL_PATH_SEP}{name}" if prefix else name)

        self.reload()
        self.rolls_changed.emit()

    def _save_to_folder_roll(self, roll_id: str) -> None:
        if self.controller.save_to_folder_roll(roll_id):
            self.reload()
            self.rolls_changed.emit()

    def _remove_missing(self, roll_id: str) -> None:
        if remove_missing_frames(self, self.controller, roll_id):
            self.reload()
            self.rolls_changed.emit()

    def _restore_removed(self, roll_id: str) -> None:
        if restore_removed_frames(self, self.controller, roll_id):
            self.reload()

    def _delete_roll(self, roll_id: str, name: str) -> None:
        is_folder = (rolls.roll_for_id(self.repo, roll_id) or {}).get("kind") == "folder"
        if confirm_delete_named(self, tr("Roll"), name, informative=_DELETE_FOLDER_ROLL if is_folder else _DELETE_SET_ROLL):
            self.controller.delete_rolls([roll_id])
            self.reload()
            self.rolls_changed.emit()

    def _delete_folder(self, item: QTreeWidgetItem) -> None:
        """Forget the rolls the row shows, not every roll under its folders: a roll opened
        on its own, or one the filter hides, can sit in one of them. The confirmation names
        the row's parent roll, because it can be a roll the user imported and named on its own."""
        informative = " ".join(
            [_DELETE_FOLDER_ROW, *(tr("This also deletes the roll “{name}”.", name=name) for name in self._parent_roll_names(item))]
        )
        if confirm_delete_named(self, tr("Folder"), item.text(0), informative=informative):
            folders = item.data(0, _FOLDER_ROLE)
            self.controller.delete_rolls([*self._leaf_roll_ids(item), *rolls.hidden_rolls_under(self.repo, folders)])
            rolls.forget_import_sources(self.repo, folders)
            self.reload()
            self.rolls_changed.emit()

    def _parent_roll_names(self, row: QTreeWidgetItem) -> list[str]:
        folders = {os.path.normcase(os.path.normpath(path)) for path in row.data(0, _FOLDER_ROLE) or ()}
        names = []
        for index in range(row.childCount()):
            child = row.child(index)
            path = child.data(0, _PATH_ROLE)
            if not child.isHidden() and isinstance(path, str) and path and os.path.normcase(os.path.normpath(path)) in folders:
                names.append((rolls.roll_for_id(self.repo, child.data(0, _ROLL_ID_ROLE)) or {}).get("name") or child.text(0))
        return names

    def _delete_rolls(self, selection: list[tuple]) -> None:
        names = [name for _roll_id, name in selection]
        sets = any((rolls.roll_for_id(self.repo, roll_id) or {}).get("kind") != "folder" for roll_id, _name in selection)
        informative = f"{_DELETE_SEVERAL} {_DELETE_SEVERAL_SETS}" if sets else _DELETE_SEVERAL
        if confirm_delete_several(self, tr("Rolls"), names, informative=informative):
            self.controller.delete_rolls([roll_id for roll_id, _name in selection])
            self.reload()
            self.rolls_changed.emit()
