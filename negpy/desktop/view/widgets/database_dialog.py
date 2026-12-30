from negpy.kernel.system.i18n import tr
from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.view.confirm import confirm_action
from negpy.desktop.view.styles.templates import hint_label, pin_dialog_default
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.kernel.system.text import human_bytes
from negpy.services.assets.rolls import DISMISSED_FOLDERS_KEY, IMPORT_SOURCES_KEY, ROLLS_KEY, saved_rolls

# (stat key, display label). The order is the display order, and a separator sits between
# the per-image group and the reusable-tooling group.
_EDIT_ROWS = (
    ("file_settings", tr("Saved edits (images)")),
    ("edit_history", tr("Undo-history steps")),
    ("work_prints", tr("Work prints")),
    ("file_marks", tr("Keep / reject marks")),
)
_TOOLING_ROWS = (
    ("export_presets", tr("Export presets")),
    ("library_rolls", tr("Library rolls")),
    ("app_preferences", tr("App preferences")),
)


class DatabaseDialog(QDialog):
    """View what the app has stored in SQLite and clear it.

    Four clear actions: 'Clear Saved Edits' drops per-image looks/history/marks so a
    reloaded image starts from defaults; 'Clear Thumbnails' empties the on-disk
    thumbnail cache; 'Clear Library' forgets the rolls; 'Reset Everything' wipes both
    databases (also presets, rig profiles, preferences) but leaves thumbnails alone. All
    confirm first; the counts and sizes refresh in place after a clear.
    """

    def __init__(self, repo, controller, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.repo = repo
        self.controller = controller
        self.setWindowTitle(tr("Manage Database"))
        self.setMinimumWidth(420)

        root = QVBoxLayout(self)
        root.setContentsMargins(THEME.space_2xl, THEME.space_2xl, THEME.space_2xl, THEME.space_2xl)
        root.setSpacing(THEME.space_xl)

        header = QLabel(tr("Stored data"))
        header.setStyleSheet(f"color: {THEME.text_primary}; font-size: {THEME.font_size_header}px; font-weight: {THEME.weight_semibold};")
        root.addWidget(header)

        self._grid = QGridLayout()
        self._grid.setColumnStretch(0, 1)
        self._grid.setHorizontalSpacing(THEME.space_2xl)
        self._grid.setVerticalSpacing(THEME.space_sm)
        self._value_labels: dict[str, QLabel] = {}
        root.addLayout(self._grid)

        self._size_label = hint_label()
        root.addWidget(self._size_label)

        note = hint_label(
            tr(
                "Clearing only affects this app's database and its thumbnail cache. Source files are "
                "never touched. If you export .negpy sidecars, those still exist next to your images "
                "and can restore an edit when that image is reloaded."
            )
        )
        root.addWidget(note)

        root.addLayout(self._build_footer())
        self._populate()
        remember_dialog_geometry(self, repo, "database")

    def _build_footer(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(THEME.space_lg)

        self.clear_edits_btn = QPushButton(tr("Clear Saved Edits…"))
        self.clear_edits_btn.setToolTip(tr("Delete the saved edits, undo history, keep/reject marks and pencil marks of every image"))
        self.clear_edits_btn.clicked.connect(self._on_clear_edits)

        self.clear_thumbs_btn = QPushButton(tr("Clear Thumbnails…"))
        self.clear_thumbs_btn.setToolTip(tr("Delete the cached Film Strip thumbnails, which render again as images load"))
        self.clear_thumbs_btn.clicked.connect(self._on_clear_thumbnails)

        self.clear_library_btn = QPushButton(tr("Clear Library…"))
        self.clear_library_btn.setToolTip(tr("Forget the rolls in your library, but keep the folders and their files"))
        self.clear_library_btn.clicked.connect(self._on_clear_library)

        self.reset_all_btn = QPushButton(tr("Reset Everything…"))
        self.reset_all_btn.setToolTip(
            tr("Wipe the entire database: edits, history, marks, rig profiles, export presets and all app preferences.")
        )
        self.reset_all_btn.setProperty("primary", True)
        self.reset_all_btn.clicked.connect(self._on_reset_all)

        close_btn = QPushButton(tr("Close"))
        close_btn.clicked.connect(self.accept)
        # Enter must not fire a wipe: Close is the default, and the filled button is the one exception
        # to "filled = default" because the wipe is the dialog's reason to exist.
        pin_dialog_default(None, self.clear_edits_btn, self.clear_thumbs_btn, self.clear_library_btn, self.reset_all_btn)
        close_btn.setDefault(True)
        close_btn.setAutoDefault(True)

        row.addWidget(self.clear_edits_btn)
        row.addWidget(self.clear_thumbs_btn)
        row.addWidget(self.clear_library_btn)
        row.addWidget(self.reset_all_btn)
        row.addStretch(1)
        row.addWidget(close_btn)
        return row

    def _add_separator(self, grid_row: int) -> None:
        # A plain QFrame HLine draws from the palette and barely shows on the dark background. A
        # 1px background-filled frame renders reliably.
        line = QFrame()
        line.setFixedHeight(1)
        line.setStyleSheet(f"background: {THEME.border_color};")
        self._grid.addWidget(line, grid_row, 0, 1, 2)

    def _stat_row(self, grid_row: int, key: str, label: str) -> None:
        name = QLabel(label)
        name.setStyleSheet(f"color: {THEME.text_secondary}; font-size: {THEME.font_size_base}px;")
        value = QLabel("0")
        value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        value.setStyleSheet(f"color: {THEME.text_primary}; font-size: {THEME.font_size_base}px; font-weight: {THEME.weight_medium};")
        self._grid.addWidget(name, grid_row, 0)
        self._grid.addWidget(value, grid_row, 1)
        self._value_labels[key] = value

    def _populate(self) -> None:
        # Build the grid once; refreshes only update the value labels.
        if not self._value_labels:
            r = 0
            for key, label in _EDIT_ROWS:
                self._stat_row(r, key, label)
                r += 1
            self._add_separator(r)
            r += 1
            for key, label in _TOOLING_ROWS:
                self._stat_row(r, key, label)
                r += 1
            self._add_separator(r)
            self._stat_row(r + 1, "thumbnails", tr("Cached thumbnails"))
        self._refresh()

    def _refresh(self) -> None:
        thumb_count, thumb_bytes = self.controller.asset_store.thumbnail_stats()
        try:
            stats = self.repo.database_stats()
        except Exception:
            for lbl in self._value_labels.values():
                lbl.setText("—")
            self._size_label.setText(tr("Could not read the database."))
            return
        stats["thumbnails"] = thumb_count
        stats["library_rolls"] = len(saved_rolls(self.repo))
        for key, lbl in self._value_labels.items():
            lbl.setText(f"{stats.get(key, 0):,}")
        db_bytes = stats.get("edits_db_bytes", 0) + stats.get("settings_db_bytes", 0)
        self._size_label.setText(
            tr("On disk: {value} databases + {value1} thumbnails", value=human_bytes(db_bytes), value1=human_bytes(thumb_bytes))
        )
        self._update_enabled(stats)

    def _update_enabled(self, stats: dict) -> None:
        edits = sum(stats.get(k, 0) for k in ("file_settings", "edit_history", "work_prints", "file_marks"))
        total = edits + sum(stats.get(k, 0) for k in ("export_presets", "app_preferences"))
        self.clear_edits_btn.setEnabled(edits > 0)
        self.reset_all_btn.setEnabled(total > 0)
        self.clear_thumbs_btn.setEnabled(stats.get("thumbnails", 0) > 0)
        self.clear_library_btn.setEnabled(stats.get("library_rolls", 0) > 0)

    def _confirm(self, title: str, text: str, ok_label: str, informative: str = tr("This cannot be undone.")) -> bool:
        return confirm_action(self, title, text, ok_label, informative, default_cancel=True)

    def _on_clear_edits(self) -> None:
        if not self._confirm(
            tr("Clear Saved Edits"),
            tr(
                "Delete all saved per-image edits, their undo history, keep/reject marks and pencil marks?\n\n"
                "Reloading an image will start from defaults. Export presets and rig profiles are kept."
            ),
            tr("Clear Saved Edits"),
        ):
            return
        try:
            self.repo.clear_saved_edits()
            self.controller.session.forget_scan_setups()
        except Exception as exc:
            QMessageBox.critical(self, tr("Manage Database"), tr("Could not clear the database:\n{exc}", exc=exc))
        self._refresh()

    def _on_clear_thumbnails(self) -> None:
        if not self._confirm(
            tr("Clear Thumbnails"),
            tr("Delete every cached thumbnail?\n\nThumbnails for the images currently loaded are rebuilt straight away."),
            tr("Clear Thumbnails"),
            tr("A large library takes a while to regenerate."),
        ):
            return
        try:
            self.controller.clear_thumbnail_cache()
        except Exception as exc:
            QMessageBox.critical(self, tr("Manage Database"), tr("Could not clear the thumbnail cache:\n{exc}", exc=exc))
        self._refresh()

    def _on_clear_library(self) -> None:
        if not self._confirm(
            tr("Clear Library"),
            tr(
                "Forget every roll in your library?\n\nOnly the roll records are cleared. The folders, your images and their edits stay as they are."
            ),
            tr("Clear Library"),
            tr("You can import a folder as a roll again at any time."),
        ):
            return
        try:
            self.repo.save_global_setting("library_roots", [])
            self.repo.save_global_setting(ROLLS_KEY, {})
            self.repo.save_global_setting(IMPORT_SOURCES_KEY, [])
            self.repo.save_global_setting(DISMISSED_FOLDERS_KEY, [])
        except Exception as exc:
            QMessageBox.critical(self, tr("Manage Database"), tr("Could not clear the library:\n{exc}", exc=exc))
        self.controller.library_cleared.emit()
        self._refresh()

    def _on_reset_all(self) -> None:
        if not self._confirm(
            tr("Reset Everything"),
            tr(
                "Wipe the entire database: every saved edit, undo history, keep/reject mark, flat-field profile, export preset, and all app preferences?\n\nThe app returns to its first-run state."
            ),
            tr("Reset Everything"),
        ):
            return
        try:
            self.repo.reset_everything()
            self.controller.session.forget_scan_setups()
        except Exception as exc:
            QMessageBox.critical(self, tr("Manage Database"), tr("Could not reset the database:\n{exc}", exc=exc))
        self._refresh()
