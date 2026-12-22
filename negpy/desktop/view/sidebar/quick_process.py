"""Quick Process: one-click application of saved looks and film-stock looks.

The page is deliberately a look layer. It only exposes the tone/paper/filtration/lab/toning
rows, so applying a look never changes a frame's Film Mode, decode, crop, calibration or
sharpening. Stock looks replace all of those rows from a clean default; user presets apply
the rows they actually store.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QGridLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from negpy.desktop.controller import AppController
from negpy.desktop.settings_catalog import (
    CATALOG,
    QUICK_LOOK_ROWS,
    preset_config,
    preset_summary,
    rows_for_keys,
    selected_flat_dict,
)
from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.styles.templates import (
    header_row,
    hint_label,
    labeled_action,
    section_subheader,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.granular_settings_dialog import GranularSettingsDialog
from negpy.kernel.system.i18n import tr
from negpy.services.assets.film_looks import FILM_LOOKS, FilmLook, build_look_config
from negpy.services.assets.presets import Presets, is_valid_preset_name

_QUICK_ROW_IDS = frozenset(row.id for row in QUICK_LOOK_ROWS)

_CARD_QSS = f"""
QPushButton#quickLookCard {{
    background-color: {THEME.bg_card};
    border: 1px solid {THEME.border_input};
    border-radius: {THEME.radius_md}px;
    padding: 0px;
    text-align: left;
}}
QPushButton#quickLookCard:hover {{
    background-color: {THEME.bg_hover};
    border: 1px solid {THEME.border_hover};
}}
QPushButton#quickLookCard:pressed {{
    background-color: {THEME.bg_selected};
}}
QPushButton#quickLookCard:focus {{
    border: 1px solid {THEME.border_focus};
}}
"""


class _LookCard(QPushButton):
    """A two-line clickable card. The labels are mouse-transparent so the button owns the click."""

    def __init__(self, title: str, subtitle: str, tooltip: str, parent=None):
        super().__init__(parent)
        self.setObjectName("quickLookCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(title)
        self.setToolTip(wrap_tooltip(tooltip))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMinimumHeight(64)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(THEME.space_lg, THEME.space_lg, THEME.space_lg, THEME.space_lg)
        layout.setSpacing(THEME.space_xs)
        self.title_label = QLabel(title, self)
        self.title_label.setWordWrap(True)
        self.title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.title_label.setStyleSheet(
            f"color: {THEME.text_primary}; font-size: {THEME.font_size_base}px; font-weight: {THEME.weight_semibold};"
        )
        layout.addWidget(self.title_label)
        if subtitle:
            self.subtitle_label = QLabel(subtitle, self)
            self.subtitle_label.setWordWrap(True)
            self.subtitle_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            self.subtitle_label.setStyleSheet(f"color: {THEME.text_hint}; font-size: {THEME.font_size_small}px;")
            layout.addWidget(self.subtitle_label)


class QuickProcessSidebar(BaseSidebar):
    """One-click look selection for the current frame."""

    def __init__(self, controller: AppController):
        super().__init__(controller)
        self._apply_cards()

    def _init_ui(self) -> None:
        self.setObjectName("quickProcessPage")
        self.layout.setContentsMargins(THEME.space_lg, THEME.space_lg, THEME.space_lg, THEME.space_2xl)
        self.layout.setSpacing(THEME.space_xl)

        title = QLabel(tr("Quick Process"))
        title.setWordWrap(True)
        title.setStyleSheet(f"font-size: {THEME.font_size_title}px; font-weight: {THEME.weight_semibold}; color: {THEME.text_primary};")
        self.layout.addWidget(title)
        self.layout.addWidget(hint_label(tr("Apply a saved preset or a film look to this frame.")))

        self.save_btn = labeled_action("fa5s.save", tr("Save…"), tr("Save the current look as a preset"))
        self.save_btn.clicked.connect(self._save_current)
        self.layout.addLayout(header_row(section_subheader(tr("Presets")), self.save_btn))

        self.presets_grid = QGridLayout()
        self.presets_grid.setContentsMargins(0, 0, 0, 0)
        self.presets_grid.setHorizontalSpacing(THEME.space_md)
        self.presets_grid.setVerticalSpacing(THEME.space_md)
        self.presets_grid.setColumnStretch(0, 1)
        self.presets_grid.setColumnStretch(1, 1)
        self.layout.addLayout(self.presets_grid)
        self.presets_empty = hint_label(tr("No saved presets. Save the current look to create one."))
        self.presets_empty.setVisible(False)
        self.layout.addWidget(self.presets_empty)

        self.layout.addWidget(section_subheader(tr("Film Looks")))
        self.layout.addWidget(hint_label(tr("Approximate film stock looks.")))
        self.looks_grid = QGridLayout()
        self.looks_grid.setContentsMargins(0, 0, 0, 0)
        self.looks_grid.setHorizontalSpacing(THEME.space_md)
        self.looks_grid.setVerticalSpacing(THEME.space_md)
        self.looks_grid.setColumnStretch(0, 1)
        self.looks_grid.setColumnStretch(1, 1)
        self.layout.addLayout(self.looks_grid)

        for index, look in enumerate(FILM_LOOKS):
            card = _LookCard(look.name, look.subtitle, f"{look.name}: {look.subtitle}")
            card.clicked.connect(lambda _checked=False, chosen=look: self._apply_look(chosen))
            self.looks_grid.addWidget(card, index // 2, index % 2)

        self.layout.addStretch(1)

    def _connect_signals(self) -> None:
        preview_loaded = getattr(self.controller, "preview_loaded", None)
        if preview_loaded is not None:
            preview_loaded.connect(self._sync_save_enabled)
        load_failed = getattr(self.controller, "load_failed", None)
        if load_failed is not None:
            load_failed.connect(self._sync_save_enabled)

    def _sync_save_enabled(self, *_args) -> None:
        self.save_btn.setEnabled(bool(self.state.current_file_hash))

    def _apply_cards(self) -> None:
        self.setStyleSheet(_CARD_QSS)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()

    def refresh(self) -> None:
        """Reload saved presets (they are files) and the current frame's action state."""
        self.save_btn.setEnabled(bool(self.state.current_file_hash))
        self._refresh_presets()

    def _refresh_presets(self) -> None:
        while self.presets_grid.count():
            item = self.presets_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        cards = []
        for name in sorted(Presets.list_presets()):
            data = Presets.load_preset(name)
            if not data:
                continue
            rows = self._rows_for_preset(data)
            if not rows:
                continue
            card = _LookCard(name, self._preset_sections(rows), preset_summary(data))
            card.clicked.connect(lambda _checked=False, preset=name: self._apply_preset(preset))
            cards.append(card)

        for index, card in enumerate(cards):
            self.presets_grid.addWidget(card, index // 2, index % 2)
        self.presets_empty.setVisible(not cards)

    def _rows_for_preset(self, data):
        return [row for row in rows_for_keys(data) if row.id in _QUICK_ROW_IDS]

    @staticmethod
    def _preset_sections(rows) -> str:
        selected_ids = {row.id for row in rows}
        titles = [title for title, catalog_rows in CATALOG if any(row.id in selected_ids for row in catalog_rows)]
        if len(titles) > 3:
            return " · ".join(tr(title) for title in titles[:3]) + "…"
        return " · ".join(tr(title) for title in titles)

    def _apply_preset(self, name: str) -> None:
        if not self.state.current_file_hash:
            return
        data = Presets.load_preset(name)
        if not data:
            return
        rows = self._rows_for_preset(data)
        if not rows:
            return
        if self.controller.session.apply_preset_fields(preset_config(data), rows, scope="current"):
            self.controller.request_render()

    def _apply_look(self, look: FilmLook) -> None:
        if not self.state.current_file_hash:
            return
        if self.controller.session.apply_preset_fields(build_look_config(look), QUICK_LOOK_ROWS, scope="current"):
            self.controller.request_render()

    def _save_current(self) -> None:
        if not self.state.current_file_hash:
            return
        dialog = GranularSettingsDialog(self, self.state.config, tr("current settings"), ask_name=True, repo=self.controller.session.repo)
        dialog.limit_to_rows(QUICK_LOOK_ROWS)
        dialog.setWindowTitle(tr("Save Preset"))
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        name = dialog.name().strip()
        if not is_valid_preset_name(name):
            QMessageBox.warning(self, tr("Preset Name"), tr('A preset name cannot contain / \\ : * ? " < > | or start or end with a dot.'))
            return
        if Presets.exists(name):
            if (
                QMessageBox.question(self, tr("Replace Preset"), tr("A preset named '{name}' already exists. Replace it?", name=name))
                != QMessageBox.StandardButton.Yes
            ):
                return
        rows = dialog.selected()
        if not rows:
            return
        Presets.save_preset(name, selected_flat_dict(self.state.config, rows))
        self.refresh()
