"""The card above the Metadata tab's pages: the metadata of this frame as a caption, and its actions."""

from __future__ import annotations

import qtawesome as qta
from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMenu, QScrollArea, QToolButton, QVBoxLayout, QWidget

from negpy.desktop.view.styles.fonts import mono_font_family
from negpy.desktop.view.styles.templates import (
    COMPACT_BUTTON_HEIGHT,
    TOOLBAR_ICON_SIZE,
    compact_button,
    guide_button,
    labeled_action,
    labeled_toggle,
    section_subheader,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.elided_label import ElidedLabel
from negpy.desktop.view.widgets.wheel_glide import WheelGlide
from negpy.features.metadata.payload import MetadataPayload
from negpy.kernel.system.i18n import tr

_LINES = 3
_FIELDS_HEIGHT = 190


def _joined(*parts: str) -> str:
    return " · ".join(p for p in parts if p)


def caption_of(payload: MetadataPayload) -> tuple[str, list[str]]:
    """A title and up to three lines: the gear, the film, when and where, then the exposure with what is not set."""
    camera, lens, film = payload.camera_display(), payload.lens_display(), payload.film_stock
    date = payload.capture_date.text if payload.capture_date is not None else ""
    place = payload.place_display()
    push = tr(payload.push_pull) if payload.push_pull not in ("", "Normal") else ""
    iso = f"ISO {payload.iso}" if payload.iso and not film else ""
    facts = [
        line
        for line in (
            _joined(camera, lens),
            _joined(film, iso, payload.film_format, payload.developer_display(), push),
            _joined(date, place),
        )
        if line
    ]
    exposure = payload.capture_exposure
    if not facts and not exposure:
        return tr("No metadata yet"), [tr("Pick a camera and a film stock.")]
    missing = [
        name
        for name, value in (
            (tr("Camera"), camera),
            (tr("Lens"), lens),
            (tr("Film stock"), film),
            (tr("Date"), date),
            (tr("Place"), place),
            (tr("Exposure"), exposure),
        )
        if not value
    ]
    last = _joined(exposure, tr("Not set: {fields}", fields=", ".join(missing)) if missing else "")
    lines = [*facts, last] if last else facts
    return lines[0], lines[1:]


class MetadataCaption(QWidget):
    """Keeps one height for every frame, so the cards under it stay in place while the user steps through a roll."""

    infer_requested = pyqtSignal()
    apply_requested = pyqtSignal()
    description_requested = pyqtSignal()
    guide_requested = pyqtSignal()
    protect_toggled = pyqtSignal(bool)
    fields_toggled = pyqtSignal(bool)

    def __init__(self, show_fields: bool) -> None:
        super().__init__()
        self.setObjectName("collapsible_content_body")
        self.title_label = ElidedLabel("")
        self.title_label.setStyleSheet(
            f"color: {THEME.text_primary}; font-size: {THEME.font_size_header}px; font-weight: {THEME.weight_semibold};"
        )
        self.guide_btn = guide_button(tr("Open the {title} guide", title=tr("Metadata Preview")))
        self.guide_btn.clicked.connect(self.guide_requested)
        self.line_labels = [ElidedLabel("") for _ in range(_LINES)]
        for label in self.line_labels:
            label.setStyleSheet(f"color: {THEME.text_secondary}; font-size: {THEME.font_size_base}px;")
            label.ensurePolished()

        self.fields_btn = compact_button(
            labeled_toggle("ph.list-bullets", tr("All Fields"), show_fields, tr("Show every field that the export writes into the file"))
        )
        self.infer_btn = compact_button(
            labeled_action(
                "ph.magic-wand",
                tr("Infer from Folder Name"),
                tr("Fill camera, film stock, ISO and capture date from this roll's folder name"),
            )
        )
        self.infer_btn.clicked.connect(self.infer_requested)
        self.apply_btn = compact_button(labeled_action("", tr("Apply to Roll"), "", primary=True))
        self.apply_btn.clicked.connect(self.apply_requested)
        self.apply_btn.hide()

        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        self.infer_action = menu.addAction(tr("Infer from Folder Name"))
        self.infer_action.setToolTip(self.infer_btn.toolTip())
        self.infer_action.triggered.connect(self.infer_btn.click)
        self.description_action = menu.addAction(tr("Description…"))
        self.description_action.setToolTip(wrap_tooltip(tr("Choose which fields join into EXIF ImageDescription")))
        self.description_action.triggered.connect(self.description_requested)
        self.protect_action = menu.addAction(tr("Protect Original Metadata"))
        self.protect_action.setCheckable(True)
        self.protect_action.setToolTip(wrap_tooltip(tr("Export the source file's own metadata unchanged, without the fields on this tab.")))
        self.protect_action.toggled.connect(self.protect_toggled)
        self.menu_btn = QToolButton()
        self.menu_btn.setProperty("boxed", True)
        self.menu_btn.setIcon(qta.icon("np.dots-vertical", color=THEME.text_primary))
        self.menu_btn.setIconSize(QSize(TOOLBAR_ICON_SIZE, TOOLBAR_ICON_SIZE))
        self.menu_btn.setFixedHeight(COMPACT_BUTTON_HEIGHT)
        self.menu_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.menu_btn.setToolTip(tr("Read the folder name, choose the image description, or keep the original metadata"))
        self.menu_btn.setAccessibleName(tr("More"))
        self.menu_btn.clicked.connect(lambda: menu.exec(self.menu_btn.mapToGlobal(self.menu_btn.rect().bottomLeft())))

        self.fields_well = self._build_fields_well()
        self.fields_well.setVisible(show_fields)
        self.fields_btn.toggled.connect(self.fields_well.setVisible)
        self.fields_btn.toggled.connect(self.fields_toggled)

        title_row = QHBoxLayout()
        title_row.addWidget(self.title_label, 1)
        title_row.addWidget(self.guide_btn)
        text = QWidget()
        text_layout = QVBoxLayout(text)
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(THEME.space_xs)
        for label in self.line_labels:
            text_layout.addWidget(label)
        # The button lies on the lines that a frame with no metadata leaves empty.
        text_layout.addWidget(self.infer_btn, 0, Qt.AlignmentFlag.AlignLeft)
        text_layout.addStretch()
        line = self.line_labels[0].sizeHint().height()
        text.setFixedHeight(max(_LINES * line + (_LINES - 1) * THEME.space_xs, line + THEME.space_xs + COMPACT_BUTTON_HEIGHT))

        actions = QHBoxLayout()
        actions.setSpacing(THEME.space_md)
        actions.addWidget(self.fields_btn)
        actions.addStretch()
        actions.addWidget(self.apply_btn)
        actions.addWidget(self.menu_btn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(THEME.space_md)
        layout.addLayout(title_row)
        layout.addWidget(text)
        layout.addLayout(actions)
        layout.addWidget(self.fields_well)

    def _build_fields_well(self) -> QFrame:
        well = QFrame()
        well.setObjectName("scope_well")
        well.setFixedHeight(_FIELDS_HEIGHT)
        body = QWidget()
        self.rows = QVBoxLayout(body)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setSpacing(THEME.space_xs)
        self.rows.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        WheelGlide(scroll)
        scroll.setWidget(body)
        layout = QVBoxLayout(well)
        layout.setContentsMargins(THEME.space_lg, THEME.space_md, THEME.space_lg, THEME.space_md)
        layout.addWidget(scroll)
        return well

    def show_payload(self, payload: MetadataPayload) -> None:
        title, lines = caption_of(payload)
        self._set_text(title, lines)
        self.infer_btn.setVisible(not payload.camera_display() and not payload.film_stock and len(lines) == 1)
        self._set_rows(payload.to_preview_sections())

    def show_protected(self) -> None:
        self._set_text(
            tr("Original metadata"),
            [
                tr("Original metadata will be copied from the source file on export."),
                tr("To edit the fields, turn off Protect Original Metadata in the ⋮ menu."),
            ],
        )
        self.infer_btn.hide()
        self._set_rows([])

    def set_protected(self, protected: bool) -> None:
        self.protect_action.blockSignals(True)
        self.protect_action.setChecked(protected)
        self.protect_action.blockSignals(False)
        for control in (self.infer_action, self.description_action, self.infer_btn, self.fields_btn, self.apply_btn):
            control.setEnabled(not protected)

    def offer_to_roll(self, names: list[str]) -> None:
        """Shows Apply to Roll while this frame has values of its own on the cards *names*."""
        self.apply_btn.setVisible(bool(names))
        self.apply_btn.setToolTip(wrap_tooltip(tr("Give the whole roll this frame's values on: {cards}", cards=", ".join(names))))

    def _set_text(self, title: str, lines: list[str]) -> None:
        self.title_label.setText(title)
        for i, label in enumerate(self.line_labels):
            label.setText(lines[i] if i < len(lines) else "")
            label.setVisible(i < len(lines))

    def _set_rows(self, sections: list[tuple[str, list[tuple[str, str]]]]) -> None:
        while self.rows.count():
            if widget := self.rows.takeAt(0).widget():
                widget.deleteLater()
        mono = f"font-family: {mono_font_family()}; font-size: {THEME.font_size_small}px;"
        names: list[QLabel] = []
        for i, (title, rows) in enumerate(sections):
            self.rows.addWidget(section_subheader(title, top=THEME.space_xl if i else 0))
            for name, value in rows:
                row = QWidget()
                row_layout = QHBoxLayout(row)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(THEME.space_md)
                name_label = QLabel(tr(name))
                name_label.setStyleSheet(f"color: {THEME.text_hint}; {mono}")
                name_label.ensurePolished()
                names.append(name_label)
                value_label = QLabel(value)
                value_label.setWordWrap(True)
                value_label.setStyleSheet(f"color: {THEME.text_primary}; {mono}")
                row_layout.addWidget(name_label)
                row_layout.addWidget(value_label, 1)
                self.rows.addWidget(row)
        width = max((label.sizeHint().width() for label in names), default=0)
        for label in names:
            label.setFixedWidth(width)
