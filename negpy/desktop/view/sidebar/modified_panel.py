from __future__ import annotations

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QScrollArea, QVBoxLayout, QWidget

from negpy.domain.models import WorkspaceConfig
from negpy.desktop.controller import AppController
from negpy.desktop.settings_catalog import SettingRow, catalog_sections
from negpy.desktop.view.sidebar.base import BaseSidebar, SliderPage
from negpy.desktop.view.styles.templates import hint_label, labeled_action
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.collapsible import CollapsibleSection
from negpy.desktop.view.widgets.sliders import clone_slider
from negpy.desktop.view.slider_targets import slider_widget_map
from negpy.kernel.system.i18n import tr


class ModifiedPanel(BaseSidebar):
    """Modified parameters on one frame, mirrored from their right-panel controls."""

    SIDE_MARGIN = THEME.space_xl
    DEFAULT_WIDTH = 280
    MIN_WIDTH = 220
    MAX_WIDTH = 360

    def __init__(self, controller: AppController, right_panel, controls, parent=None):
        self.right_panel = right_panel
        self.controls = controls
        self._refresh_timer = QTimer()
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._rebuild)
        self._widgets: list[QWidget] = []
        super().__init__(controller)
        self.setParent(parent)
        self.setWindowFlags(Qt.WindowType.Widget)

    def _init_layout(self) -> None:
        super()._init_layout()
        self.layout.setContentsMargins(self.SIDE_MARGIN, THEME.space_xl, self.SIDE_MARGIN, THEME.space_xl)

    def _init_ui(self) -> None:
        self._body = QWidget()
        self._layout = QVBoxLayout(self._body)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(THEME.space_lg)
        self._layout.addStretch(1)

        self.empty_hint = hint_label(tr("Current frame has no modifications"))
        self.layout.addWidget(self.empty_hint)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(self._body)
        self.layout.insertWidget(0, scroll, 1)

    def _connect_signals(self) -> None:
        self.controller.config_updated.connect(self._refresh_timer.start)
        self.controller.image_updated.connect(self._refresh_timer.start)
        self.controller.session.file_selected.connect(self._refresh_timer.start)
        self.controller.ai_panel_sync_requested.connect(self._refresh_timer.start)

    def _rebuild(self) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._widgets.clear()

        entries = [
            (title, *entry)
            for title, rows in catalog_sections(self.state.config, bool(self.controller.frame_ai_recognition()))
            for entry in rows
            if entry[2]
        ]
        sections: dict[str, list[QWidget]] = {}
        for title, row, value, _edited in entries:
            section_items = self._slider_widgets(row)
            if not section_items:
                target = self._section(title)
                if target is not None:
                    button = labeled_action("", tr("{label}: {value}", label=row.label, value=value), "")
                    button.clicked.connect(lambda _checked=False, target=target: self.right_panel.reveal_widget(target))
                    section_items.append(button)
            if section_items:
                sections.setdefault(title, []).extend(section_items)

        for title, widgets in sections.items():
            card = self._card(title, widgets)
            self._layout.addWidget(card)
            self._widgets.extend(widgets)
        self._layout.addStretch(1)

        if sections:
            self.empty_hint.hide()
        else:
            self.empty_hint.show()

    def _slider_widgets(self, row: SettingRow) -> list[QWidget]:
        pages = tuple(
            page
            for sidebar in vars(self.controls).values()
            if isinstance(sidebar, BaseSidebar)
            for page in sidebar.slider_pages()
            if page.name == row.label.removesuffix(" Trim")
        )
        config = self.state.config
        defaults = WorkspaceConfig()
        fields = tuple(
            field
            for field in (row.fields if pages else row.fields[:1])
            if getattr(getattr(config, row.section), field) != getattr(getattr(defaults, row.section), field)
        )
        widgets: list[QWidget] = []
        for field in fields:
            current = getattr(getattr(config, row.section), field)
            page = next((page for page in pages if page.value == current), None)
            if page is None and pages and field == row.fields[0]:
                page = pages[0]
            if page is None:
                source = next(
                    (widget() for widget in slider_widget_map(self.controls).values() if widget().label.text() == row.label),
                    None,
                )
                if source is None:
                    continue
            else:
                source = page.slider
            try:
                mirror = clone_slider(source)
            except TypeError:
                continue
            mirror.setValue(current)
            mirror.valueChanged.connect(lambda v, s=source, page=page: self._mirror_value(v, s, page, False))
            mirror.valueCommitted.connect(lambda v, s=source, page=page: self._mirror_value(v, s, page, True))
            widgets.append(mirror)
        return widgets

    def _mirror_value(self, value: float, source, page: SliderPage, commit: bool) -> None:
        if page is not None:
            page.chooser.setCurrentIndex(page.index)
        source.mirror_value(value, commit=commit)

    def _reveal_page(self, page: SliderPage) -> None:
        page.chooser.setCurrentIndex(page.index)
        self.right_panel.reveal_widget(page.slider)

    def _section(self, title: str) -> CollapsibleSection | None:
        sections = self.right_panel.findChildren(CollapsibleSection)
        return next((section for section in sections if section._title_text == title), None)

    def _card(self, title: str, widgets: list[QWidget]) -> CollapsibleSection:
        original = self._section(title)
        icon = QIcon(original.icon_label.pixmap()) if original is not None and original.icon_label else None
        card = CollapsibleSection(title, expanded=original.toggle_button.isChecked() if original else True, icon=icon)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(THEME.space_xs)
        for widget in widgets:
            layout.addWidget(widget)
        card.set_modified(len(widgets))
        card.set_content(body)
        if original is not None:
            card.reset_requested.connect(original.reset_requested.emit)
            card.roll_revert_requested.connect(original.roll_revert_requested.emit)
            card.scope_selected.connect(original.scope_selected.emit)
            if original.compare_btn is not None:
                compare = card.add_compare_button(original.compare_btn.toolTip())
                compare.clicked.connect(original.compare_btn.click)
            if original.frame_btn is not None:
                card.set_scope_buttons(
                    original._scope_visible,
                    original._scope,
                    roll_enabled=original.roll_btn.isEnabled(),
                )
            card.expanded_changed.connect(original.set_expanded)
        return card
