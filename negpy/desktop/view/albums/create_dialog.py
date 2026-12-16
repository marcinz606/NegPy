"""New Album: pick the scans, tag the album, create it.

The film, camera, lens and capture date are roll-wide facts, so the dialog asks for
them here and every frame of the new album carries them from its first load.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import qtawesome as qta
from PyQt6.QtCore import QRect, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QIcon, QPainter, QPixmap, QStandardItem, QStandardItemModel
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.view.styles.templates import (
    field_label,
    hint_label,
    labeled_action,
    labeled_toggle,
    pin_dialog_default,
    section_subheader,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.albums.film_box import BOX_HEIGHT, BOX_WIDTH, MINI_HEIGHT, MINI_WIDTH, carton_pixmap, draw_carton
from negpy.desktop.view.albums.page import pil_to_qimage
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.desktop.view.widgets.elided_label import ElidedLabel
from negpy.desktop.view.widgets.searchable_gear_combo import SearchableGearCombo
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.desktop.view.sidebar.process import _MODES
from negpy.desktop.workers.album_cover import AlbumCoverPreview, AlbumCoverTask
from negpy.features.exposure.papers import resolve_paper
from negpy.features.metadata.capture import parse_capture_date
from negpy.features.metadata.carton import family_chip, format_label, process_label
from negpy.features.metadata.gear_logic import metadata_from_gear
from negpy.features.metadata.models import MetadataConfig
from negpy.features.process.models import ProcessMode, scan_setup_values
from negpy.infrastructure.loaders.helpers import get_supported_raw_wildcards
from negpy.kernel.system.i18n import tr
from negpy.kernel.system.text import count_of
from negpy.services.assets.library import folder_image_paths

# The preview's height in the scan list.
THUMB = 44
# Previews are decoded off the UI thread, a few at a time; the rest stay as names.
_PREVIEW_LIMIT = 60
# The film stocks shown as cartons, and one chip's width.
_FILM_CARDS = 8
_FILM_CARD_WIDTH = 104
_PATH_ROLE = Qt.ItemDataRole.UserRole


class ScanListModel(QStandardItemModel):
    """The picked scans, one row each, each with a preview once it is decoded."""

    def set_paths(self, paths: list[str]) -> None:
        self.clear()
        for path in paths:
            item = QStandardItem(os.path.basename(path))
            item.setEditable(False)
            item.setData(path, _PATH_ROLE)
            self.appendRow(item)

    def set_thumbnail(self, path: str, icon: QIcon) -> None:
        for row in range(self.rowCount()):
            item = self.item(row)
            if item is not None and item.data(_PATH_ROLE) == path:
                item.setIcon(icon)
                return


class CreateAlbumDialog(QDialog):
    """Picks the frames of a new album and gives it a name.

    The album starts empty and the scans are added afterwards, or a folder of
    scans becomes the album's own folder, so new files in it join the album.
    """

    def __init__(self, parent: Optional[QWidget] = None, *, repo=None, library: Any = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("New Album"))
        self.setMinimumWidth(1040)
        self._library = library
        self._meta = MetadataConfig()
        self._film_query = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # A header of its own, so the dialog reads as a titled form and not a bare panel.
        header = QWidget()
        header.setStyleSheet(f"background: {THEME.bg_card}; border-bottom: 1px solid {THEME.border_primary};")
        header_col = QVBoxLayout(header)
        header_col.setContentsMargins(THEME.space_2xl, THEME.space_xl, THEME.space_2xl, THEME.space_lg)
        header_col.setSpacing(THEME.space_xs)
        title = QLabel(tr("New Album"))
        title.setStyleSheet(
            f"color: {THEME.text_primary}; font-size: {THEME.font_size_title}px; font-weight: {THEME.weight_semibold}; background: transparent;"
        )
        header_col.addWidget(title)
        subtitle = QLabel(tr("Every frame of an album shares one set of film, camera and capture facts."))
        subtitle.setStyleSheet(f"color: {THEME.text_hint}; font-size: {THEME.font_size_small}px; background: transparent;")
        header_col.addWidget(subtitle)
        root.addWidget(header)

        body = QHBoxLayout()
        body.setContentsMargins(THEME.space_2xl, THEME.space_xl, THEME.space_2xl, THEME.space_xl)
        body.setSpacing(THEME.space_xl)

        # ① the scans the album holds.
        scans_card, scans = self._section(tr("Scan Files"), badge=tr("No scans"))
        self.scans_badge = scans_card.badge

        # The source: a folder's name in a box, its path under it, then the one button
        # that picks again. The file list follows.
        self.source_box = QWidget()
        self.source_box.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.source_box.setStyleSheet(
            f"QWidget#album_source {{ background: {THEME.bg_input}; border: 1px solid {THEME.border_input};"
            f" border-radius: {THEME.radius_md}px; }}"
        )
        self.source_box.setObjectName("album_source")
        source_row = QHBoxLayout(self.source_box)
        source_row.setContentsMargins(THEME.space_xl, THEME.space_lg, THEME.space_xl, THEME.space_lg)
        source_row.setSpacing(THEME.space_md)
        self.source_icon = QLabel()
        self.source_icon.setPixmap(qta.icon("fa5s.folder", color=THEME.text_hint).pixmap(18, 18))
        source_row.addWidget(self.source_icon)
        self.source_name = ElidedLabel(tr("No source chosen"))
        self.source_name.setStyleSheet(
            f"color: {THEME.text_primary}; font-size: {THEME.font_size_base}px; font-weight: {THEME.weight_medium}; background: transparent;"
        )
        source_row.addWidget(self.source_name, 1)
        scans.addWidget(self.source_box)

        self.source_path = ElidedLabel("")
        self.source_path.setStyleSheet(f"color: {THEME.text_muted}; font-size: {THEME.font_size_micro}px;")
        scans.addWidget(self.source_path)

        self.repick_btn = labeled_action("", tr("Choose Again…"), tr("Pick the scans of this album again"))
        self.repick_btn.clicked.connect(self._pick_again)
        self.repick_btn.setMinimumWidth(self.repick_btn.sizeHint().width())
        scans.addWidget(self.repick_btn)

        self.source_note = hint_label("")
        scans.addWidget(self.source_note)

        self.scan_model = ScanListModel(self)
        self.file_list = QListView()
        self.file_list.setModel(self.scan_model)
        self.file_list.setIconSize(QSize(THUMB, THUMB))
        self.file_list.setMinimumHeight(220)
        self.file_list.setToolTip(wrap_tooltip(tr("The scans this album holds")))
        scans.addWidget(self.file_list, 1)
        body.addWidget(scans_card, 5)

        # ② what the album was shot on.
        info_card, info = self._section(tr("Roll Info"), badge="")
        info_card.badge.hide()
        info.addWidget(field_label(tr("Name")))
        self.name_edit = QLineEdit()
        self.name_edit.setToolTip(wrap_tooltip(tr("The album's name in the library")))
        info.addWidget(self.name_edit)

        # The stock's own header: its label on the left, how many stocks match on the right.
        stock_head = QHBoxLayout()
        stock_head.setContentsMargins(0, 0, 0, 0)
        stock_head.addWidget(field_label(tr("Film stock")))
        self.stock_count = QLabel("")
        self.stock_count.setStyleSheet(f"color: {THEME.text_hint}; font-size: {THEME.font_size_micro}px;")
        stock_head.addStretch(1)
        stock_head.addWidget(self.stock_count)
        info.addLayout(stock_head)

        self.film_combo = SearchableGearCombo(placeholder=tr("Search film stocks…"))
        self.film_combo.setToolTip(wrap_tooltip(tr("Search a film by model, maker or process (Portra, C-41, black and white)")))
        if library is not None:
            self.film_combo.set_gear_items(library.film_stocks, "", lambda x: x.resolved_display_name)
        self.film_combo.selection_changed.connect(lambda _id: self._sync_film_cards())
        # Typing narrows the cartons, the way the search box narrows a list.
        self.film_combo.line_edit().textEdited.connect(self._on_film_query)
        info.addWidget(self.film_combo)

        # The stocks as cartons, in one row; the search box keeps the long tail reachable.
        self.film_cards = QHBoxLayout()
        self.film_cards.setContentsMargins(0, 0, 0, 0)
        self.film_cards.setSpacing(THEME.space_md)
        info.addLayout(self.film_cards)

        # The chosen stock's summary: its carton, its name, its family chip and its facts.
        self.film_summary = FilmSummaryBar()
        self.film_summary.hide()
        info.addWidget(self.film_summary)

        # The film's type and the rig that digitized it: the Setup card's choices,
        # asked here so every frame of the new album starts from them.
        info.addWidget(section_subheader(tr("FILM AND SCANNING")))
        self.mode_btn = SegmentedChoice(
            tuple(("mdi6.film", label, color) for _mode, label, color, _tip in _MODES),
            tr("Film process"),
        )
        for i, (*_rest, tip) in enumerate(_MODES):
            self.mode_btn.set_choice_tooltip(i, tip)
        info.addWidget(self.mode_btn)

        self.capture_btn = SegmentedChoice(
            (("fa5s.camera", tr("Camera")), ("fa5s.camera-retro", tr("Film Scanner"))),
            tr("What you scanned with, which NegPy reads from the file until you pick one."),
            data=("camera", "scanner"),
        )
        info.addWidget(self.capture_btn)

        self.light_btn = SegmentedChoice(
            (("mdi6.lightbulb-outline", tr("White Light")), ("mdi6.led-on", tr("Narrowband Light"))),
            tr("The light behind the negative"),
            data=("white", "narrowband"),
        )
        info.addWidget(self.light_btn)

        self.rig_hint = hint_label("")
        info.addWidget(self.rig_hint)

        date_col = QVBoxLayout()
        date_col.setSpacing(THEME.space_xs)
        date_col.addWidget(field_label(tr("Capture date")))
        self.capture_date_edit = QLineEdit()
        self.capture_date_edit.setPlaceholderText(tr("YYYY-MM-DD"))
        self.capture_date_edit.setToolTip(wrap_tooltip(tr("When the frames were taken: a year, a month, a date, or a date and time.")))
        date_col.addWidget(self.capture_date_edit)
        info.addLayout(date_col)

        gear = QHBoxLayout()
        gear.setSpacing(THEME.space_md)
        for label, key, placeholder, tip in (
            (tr("Camera"), "camera_combo", tr("Search cameras…"), tr("Click and type to search for the original film camera body.")),
            (tr("Lens"), "lens_combo", tr("Search lenses…"), tr("Click and type to search for the lens used on the film camera.")),
        ):
            column = QVBoxLayout()
            column.setSpacing(THEME.space_xs)
            column.addWidget(field_label(label))
            combo = SearchableGearCombo(placeholder=placeholder)
            combo.setToolTip(wrap_tooltip(tip))
            setattr(self, key, combo)
            column.addWidget(combo)
            gear.addLayout(column, 1)
        info.addLayout(gear)
        if library is not None:
            self.camera_combo.set_gear_items(library.cameras, "", lambda c: c.resolved_display_name)
            self.lens_combo.set_gear_items(library.lenses, "", lambda x: x.resolved_display_name)

        # The AI reads the album's frames. The metering region follows the recognition,
        # because a frame nobody recognized has no subject to measure around.
        info.addWidget(section_subheader(tr("AI RECOGNITION")))
        self.ai_recognition_toggle = labeled_toggle(
            "fa5s.robot",
            tr("AI Recognition"),
            True,
            tr("Recognize every frame of the new album in the background."),
        )
        info.addWidget(self.ai_recognition_toggle)
        self.ai_metering_toggle = labeled_toggle(
            "fa5s.magic",
            tr("AI Metering Region"),
            True,
            tr("Measure the area around the subject the AI found, instead of the whole picture."),
        )
        info.addWidget(self.ai_metering_toggle)
        self.ai_face_toggle = labeled_toggle(
            "fa5s.user",
            tr("Face Priority"),
            False,
            tr("Let the faces the AI found weigh in on the reading, for every frame of the album."),
        )
        info.addWidget(self.ai_face_toggle)
        self.ai_recognition_toggle.toggled.connect(self._sync_ai_metering)
        self.ai_metering_toggle.toggled.connect(self._remember_ai_metering)
        self._ai_metering_wanted = True
        self._syncing_ai_metering = False
        self._sync_ai_metering(True)

        # The print removes the film base's residual transmittance, so the base prints as
        # the paper's black. It belongs to the album: every frame of one film carries it.
        info.addWidget(section_subheader(tr("PRINT")))
        self.black_compensation_toggle = labeled_toggle(
            "fa5s.adjust",
            tr("Black Compensation"),
            True,
            tr("Print the film base as the paper's black, for every frame of the album."),
        )
        info.addWidget(self.black_compensation_toggle)
        info.addStretch(1)
        body.addWidget(info_card, 7)
        root.addLayout(body, 1)

        # A footer: what the action will do on the left, the buttons on the right.
        footer = QWidget()
        footer.setStyleSheet(f"background: {THEME.bg_card}; border-top: 1px solid {THEME.border_primary};")
        footer_row = QHBoxLayout(footer)
        footer_row.setContentsMargins(THEME.space_2xl, THEME.space_lg, THEME.space_2xl, THEME.space_lg)
        footer_row.setSpacing(THEME.space_md)
        self.status_label = hint_label("")
        footer_row.addWidget(self.status_label, 1)
        self.cancel_btn = labeled_action("", tr("Cancel"), tr("Close without creating the album"))
        self.cancel_btn.clicked.connect(self.reject)
        self.create_btn = labeled_action("mdi6.plus", tr("Create Album"), tr("Create the album from the chosen scans"), primary=True)
        self.create_btn.clicked.connect(self.accept)
        footer_row.addWidget(self.cancel_btn)
        footer_row.addWidget(self.create_btn)
        # A labeled button drops its name for the icon when the row is narrower than its text.
        for button in (self.cancel_btn, self.create_btn):
            button.setMinimumWidth(button.sizeHint().width())
        pin_dialog_default(self.create_btn, self.cancel_btn, self.repick_btn, scope=self)
        root.addWidget(footer)

        self._folder = ""
        self._files: list[str] = []
        self.covers = AlbumCoverPreview(self)
        self.covers.cover_ready.connect(self._on_cover_ready)
        self._build_film_cards()
        self.name_edit.textChanged.connect(lambda _text: self._sync_badge())
        self.mode_btn.currentChanged.connect(lambda _i: self._sync_rig_hint())
        self.capture_btn.currentChanged.connect(lambda _i: self._sync_rig_hint())
        self.light_btn.currentChanged.connect(lambda _i: self._sync_rig_hint())
        self._sync_rig_hint()
        self._sync_badge()
        self.name_edit.setFocus()
        remember_dialog_geometry(self, repo, "create_album")

    def _section(self, title: str, badge: str) -> tuple[QWidget, QVBoxLayout]:
        """One numbered section card: its title, a badge on the right, and the body layout."""
        self._section_count = getattr(self, "_section_count", 0) + 1
        card = QWidget()
        card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        card.setStyleSheet(
            f"QWidget#album_section {{ background: {THEME.bg_panel}; border: 1px solid {THEME.border_primary};"
            f" border-radius: {THEME.radius_lg}px; }}"
        )
        card.setObjectName("album_section")
        column = QVBoxLayout(card)
        column.setContentsMargins(THEME.space_xl, THEME.space_xl, THEME.space_xl, THEME.space_xl)
        column.setSpacing(THEME.space_md)

        head = QHBoxLayout()
        head.setSpacing(THEME.space_sm)
        number = QLabel(str(self._section_count))
        number.setFixedSize(22, 22)
        number.setAlignment(Qt.AlignmentFlag.AlignCenter)
        number.setStyleSheet(
            f"color: {THEME.text_on_accent}; background: {THEME.bg_primary}; border-radius: 11px;"
            f" font-size: {THEME.font_size_small}px; font-weight: {THEME.weight_semibold};"
        )
        # The number and the title sit on one line's middle, so the dot reads as part of the title.
        head.addWidget(number, 0, Qt.AlignmentFlag.AlignVCenter)
        name = QLabel(title)
        name.setStyleSheet(
            f"color: {THEME.text_primary}; font-size: {THEME.font_size_header}px; font-weight: {THEME.weight_semibold}; background: transparent;"
        )
        head.addWidget(name, 0, Qt.AlignmentFlag.AlignVCenter)
        head.addStretch(1)
        # The badge sits at the card's right edge, so it reads as the section's own tag.
        card.badge = QLabel(badge)  # type: ignore[attr-defined]
        card.badge.setStyleSheet(
            f"color: {THEME.text_secondary}; font-size: {THEME.font_size_small}px; background: {THEME.bg_input};"
            f" border: 1px solid {THEME.border_input}; border-radius: {THEME.radius_sm}px;"
            f" padding: {THEME.space_xs}px {THEME.space_md}px;"
        )
        head.addWidget(card.badge, 0, Qt.AlignmentFlag.AlignVCenter)  # type: ignore[attr-defined]
        column.addLayout(head)
        return card, column

    def _build_film_cards(self) -> None:
        """The matching stocks as cartons; the search box narrows the row."""
        while self.film_cards.count():
            item = self.film_cards.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        stocks = [s for s in (self._library.film_stocks if self._library is not None else []) if _matches(s, self._film_query)]
        self.stock_count.setText(tr("{count} stocks", count=len(stocks)))
        self._film_buttons: dict[str, QPushButton] = {}
        for stock in stocks[:_FILM_CARDS]:
            button = FilmCard(stock)
            button.clicked.connect(lambda _checked=False, stock_id=stock.id: self._pick_film(stock_id))
            self._film_buttons[stock.id] = button
            self.film_cards.addWidget(button)
        self.film_cards.addStretch(1)
        self._sync_film_cards()

    def _on_film_query(self, text: str) -> None:
        """The search box narrows the cartons to the stocks that answer it."""
        self._film_query = text
        self._build_film_cards()

    def _pick_film(self, stock_id: str) -> None:
        """A card picks the stock the search box holds, so both show the same choice."""
        self.film_combo.set_selected_id(stock_id)
        self._sync_film_cards()

    def _sync_film_cards(self) -> None:
        """The card of the chosen stock is checked, and its facts show under the row."""
        chosen = self.film_combo.selected_id()
        for stock_id, button in getattr(self, "_film_buttons", {}).items():
            button.setChecked(stock_id == chosen)
        stock = self._library.get_film_stock(chosen) if self._library is not None and chosen else None
        if stock is None:
            self.film_summary.hide()
            return
        self.film_summary.set_stock(stock)
        self.film_summary.show()

    def _sync_ai_metering(self, recognized: bool) -> None:
        """The metering region needs a subject, so it waits for the recognition."""
        self._syncing_ai_metering = True
        self.ai_metering_toggle.setEnabled(recognized)
        self.ai_metering_toggle.setChecked(recognized and self._ai_metering_wanted)
        self.ai_face_toggle.setEnabled(recognized)
        self._syncing_ai_metering = False

    def _sync_rig_hint(self) -> None:
        """The line under the rig: what the light decides for every frame of the album."""
        mode = self.process_mode()
        bw = mode == ProcessMode.BW
        # A B&W negative prints the same under either light, so the choice hides and keeps its value.
        self.light_btn.setVisible(not bw)
        capture = self.capture_btn.currentData()
        light = self.light_btn.currentData()
        linear_raw, paper = scan_setup_values(capture, light)
        rows = []
        if not bw:
            rows.append(tr("Decodes the scan as {value}.", value=tr("Linear RAW" if linear_raw else "Camera WB")))
        rows.append(
            tr("Prints on {stock}.", stock=tr(resolve_paper(paper).label))
            if mode == ProcessMode.C41
            else tr("Keeps the print stock you picked.")
        )
        self.rig_hint.setText(" ".join(rows))

    def _remember_ai_metering(self, checked: bool) -> None:
        """The region the user asked for, kept while the recognition is off."""
        if self._syncing_ai_metering:
            return
        self._ai_metering_wanted = checked

    def _pick_again(self) -> None:
        """Pick the scans again: a folder, or the files themselves."""
        folder = QFileDialog.getExistingDirectory(self, tr("Select Folder"))
        if folder:
            self._set_folder(folder)
            return
        files, _ = QFileDialog.getOpenFileNames(
            self,
            tr("Select Scans"),
            "",
            tr("Supported Images ({wildcards})", wildcards=get_supported_raw_wildcards()),
        )
        if files:
            self._set_files(files)

    def _set_folder(self, folder: str) -> None:
        """A folder of scans: the album follows it, so new files in it join the album."""
        self._folder = folder
        self._show_paths(folder_image_paths(folder))
        self.source_icon.setPixmap(qta.icon("fa5s.folder", color=THEME.text_hint).pixmap(18, 18))
        self.source_name.setText(os.path.basename(folder.rstrip(os.sep)) or folder)
        self.source_path.setText(folder)
        self.source_note.setText(
            tr("The album points at this folder: its images are this roll. Files added or removed later are followed automatically.")
        )
        self._set_name(os.path.basename(folder.rstrip(os.sep)))

    def _set_files(self, files: list[str]) -> None:
        """Picked files: the album holds a fixed list of frames."""
        self._folder = ""
        self._show_paths(files)
        self.source_icon.setPixmap(qta.icon("fa5s.images", color=THEME.text_hint).pixmap(18, 18))
        self.source_name.setText(count_of(len(files), "file", "files"))
        folder = os.path.dirname(files[0]) if files else ""
        self.source_path.setText(folder)
        self.source_note.setText(tr("The album holds a fixed list of frames; new files never join it."))
        if not self.name_edit.text().strip():
            self._set_name(count_of(len(files), "scan"))

    def _show_paths(self, paths: list[str]) -> None:
        """List the scans and ask for their previews."""
        self._files = list(paths)
        self.scan_model.set_paths(self._files)
        self.covers.request_many([AlbumCoverTask("", path) for path in self._files[:_PREVIEW_LIMIT]])
        self._sync_badge()

    def _sync_badge(self) -> None:
        """The section's badge and the footer's line say what the action will do."""
        if self._folder:
            self.scans_badge.setText(tr("Folder roll"))
            self.status_label.setText(tr("The scan folder will be made into a roll"))
        elif self._files:
            self.scans_badge.setText(count_of(len(self._files), "scan"))
            self.status_label.setText(tr("These {count} files will be made into a virtual roll", count=len(self._files)))
        else:
            self.scans_badge.setText(tr("No scans"))
            self.status_label.setText(tr("Choose a folder or pick the scans of this album."))
        self.create_btn.setEnabled(bool(self._folder or self._files) and bool(self.name_edit.text().strip()))

    def _on_cover_ready(self, _roll_id: str, path: str, image) -> None:
        """A decoded preview, as the row's icon."""
        if image is None:
            return
        pixmap = QPixmap.fromImage(pil_to_qimage(image))
        # A square of the picture's middle, so every row's icon is the same size.
        side = min(pixmap.width(), pixmap.height())
        crop = pixmap.copy((pixmap.width() - side) // 2, (pixmap.height() - side) // 2, side, side)
        self.scan_model.set_thumbnail(
            path,
            QIcon(crop.scaled(THUMB, THUMB, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)),
        )

    def _set_name(self, name: str) -> None:
        self.name_edit.setText(name)
        self.name_edit.selectAll()

    def album_name(self) -> str:
        return self.name_edit.text().strip()

    def album_metadata(self) -> dict:
        """The album's film, camera, lens and capture date, as roll defaults.

        The gear picks fill every field the library entry carries, so a frame of this
        album reads the camera and stock the same way a hand-tagged roll does.
        """
        self._sync_film_cards()
        meta = self._meta
        if self._library is not None:
            meta = metadata_from_gear(
                meta,
                self._library,
                camera_id=self.camera_combo.selected_id(),
                lens_id=self.lens_combo.selected_id(),
                film_stock_id=self.film_combo.selected_id(),
            )
        defaults = {
            "camera_id": meta.camera_id,
            "lens_id": meta.lens_id,
            "film_stock_id": meta.film_stock_id,
            "camera_make": meta.camera_make,
            "camera_model": meta.camera_model,
            "lens_make": meta.lens_make,
            "lens_model": meta.lens_model,
            "focal_length_mm": meta.focal_length_mm,
            "max_aperture": meta.max_aperture,
            "film": meta.film,
            "film_manufacturer": meta.film_manufacturer,
            "film_iso": meta.film_iso,
            "film_color_type": meta.film_color_type,
            "format": meta.format,
            "format_other": meta.format_other,
        }
        date_text = self.capture_date_edit.text().strip()
        parsed = parse_capture_date(date_text)
        if parsed is not None:
            defaults["capture_date"] = parsed.xmp_text()
        # The film type and the rig the frames were digitized under: a camera under
        # narrowband light takes the as-shot white balance, white light does not.
        defaults["process_mode"] = self.process_mode()
        linear_raw, paper = scan_setup_values(self.capture_btn.currentData(), self.light_btn.currentData())
        defaults["linear_raw"] = linear_raw
        if self.process_mode() == ProcessMode.C41:
            defaults["paper_profile"] = paper
        return {name: value for name, value in defaults.items() if value not in ("", None)}

    def process_mode(self) -> str:
        """The film's type: a color negative, a black-and-white print or a slide."""
        return str(_MODES[self.mode_btn.currentIndex()][0])

    def scan_setup(self) -> tuple[str, str]:
        """(capture, light) of the rig the album was digitized on."""
        return str(self.capture_btn.currentData()), str(self.light_btn.currentData())

    def folder(self) -> str:
        """The folder of scans the album follows; empty when the album holds picked files."""
        return self._folder

    def ai_recognition_enabled(self) -> bool:
        """Whether the album recognizes its frames on its own."""
        return self.ai_recognition_toggle.isChecked()

    def ai_metering_enabled(self) -> bool:
        """Whether the album measures around the subject the AI found."""
        return self.ai_metering_toggle.isChecked()

    def ai_face_priority_enabled(self) -> bool:
        """Whether the album lets the faces weigh in on the reading."""
        return self.ai_face_toggle.isChecked()

    def black_compensation_enabled(self) -> bool:
        """Whether the album prints the film base as the paper's black."""
        return self.black_compensation_toggle.isChecked()

    def files(self) -> list[str]:
        """The picked scans of the album."""
        return list(self._files)

    def done(self, result: int) -> None:
        self.covers.shutdown()
        super().done(result)


def _matches(stock, query: str) -> bool:
    """Whether a stock answers *query*: its model, maker, process or family."""
    needle = query.strip().casefold()
    if not needle:
        return True
    haystack = " ".join(
        str(part)
        for part in (
            stock.display_name,
            stock.stock_name,
            stock.manufacturer,
            stock.iso,
            process_label(stock),
            stock.color_type.value,
        )
        if part
    ).casefold()
    return needle in haystack


class FilmCard(QPushButton):
    """One film stock as a chip: its carton, then its short names under it.

    The chip paints itself, so the carton and the two lines stay aligned whatever
    the button's own icon and text metrics do.
    """

    def __init__(self, stock, parent=None) -> None:
        super().__init__(parent)
        self.stock = stock
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(_FILM_CARD_WIDTH, 104)
        self.setToolTip(wrap_tooltip(stock.resolved_display_name))

    def paintEvent(self, a0) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        checked = self.isChecked()
        edge = QColor(THEME.border_checked_hover if checked else THEME.border_input)
        fill = QColor(THEME.bg_checked if checked else THEME.bg_input)
        if self.underMouse() and not checked:
            fill, edge = QColor(THEME.bg_hover), QColor(THEME.border_hover)
        painter.setPen(edge)
        painter.setBrush(fill)
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), THEME.radius_md, THEME.radius_md)

        # The carton sits centered at the top, the two short names under it.
        box = QRect((self.width() - BOX_WIDTH) // 2, THEME.space_md, BOX_WIDTH, BOX_HEIGHT)
        draw_carton(painter, self.stock, box)

        font = QFont(painter.font())
        font.setPixelSize(THEME.font_size_micro + 1)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        name = QRect(THEME.space_xs, box.bottom() + THEME.space_md, self.width() - 2 * THEME.space_xs, 14)
        painter.setPen(QColor(THEME.text_primary))
        painter.drawText(
            name, Qt.AlignmentFlag.AlignCenter, metrics.elidedText(_short_cn(self.stock), Qt.TextElideMode.ElideRight, name.width())
        )
        sub = QRect(THEME.space_xs, name.bottom(), self.width() - 2 * THEME.space_xs, 13)
        painter.setPen(QColor(THEME.text_muted))
        font.setPixelSize(THEME.font_size_micro - 1)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        painter.drawText(
            sub, Qt.AlignmentFlag.AlignCenter, metrics.elidedText(_short_en(self.stock), Qt.TextElideMode.ElideRight, sub.width())
        )


def _short_cn(stock) -> str:
    """The chip's first line: the maker and the stock, as a Chinese label reads."""
    maker = {"Kodak": "柯达", "Fujifilm": "富士", "Ilford": "伊尔福", "CineStill": "CineStill", "Lomography": "Lomo"}.get(
        stock.manufacturer, stock.manufacturer
    )
    name = stock.stock_name or stock.display_name or ""
    # A renamed stock sells under its old name, which is the one a Chinese label uses.
    if "(formerly " in (stock.display_name or ""):
        name = stock.display_name.split("(formerly ", 1)[1].rstrip(")").strip()
    return f"{maker} {name.split(' (formerly ')[0].strip()}".strip()


def _short_en(stock) -> str:
    """The chip's second line: the stock's own name."""
    name = stock.stock_name or stock.display_name or ""
    # The carton word, so the line under the chip matches the carton above it.
    return name.split(" (formerly ")[0].replace("Ektacolor Pro ", "Portra ").replace("Ektapan ", "T-Max ").strip()


class FilmSummaryBar(QWidget):
    """The chosen stock's summary: its carton, its name, its family chip and its facts."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(
            f"QWidget#film_summary {{ background: {THEME.bg_accent_muted}; border: 1px solid {THEME.border_checked};"
            f" border-radius: {THEME.radius_md}px; }}"
        )
        self.setObjectName("film_summary")
        row = QHBoxLayout(self)
        row.setContentsMargins(THEME.space_xl, THEME.space_lg, THEME.space_xl, THEME.space_lg)
        row.setSpacing(THEME.space_lg)
        self.carton = QLabel()
        self.carton.setFixedSize(MINI_WIDTH, MINI_HEIGHT)
        row.addWidget(self.carton)
        self.name = ElidedLabel()
        self.name.setStyleSheet(
            f"color: {THEME.text_primary}; font-size: {THEME.font_size_base}px; font-weight: {THEME.weight_medium}; background: transparent;"
        )
        row.addWidget(self.name, 1)
        self.family = QLabel()
        row.addWidget(self.family)
        self.facts = QLabel()
        self.facts.setStyleSheet(f"color: {THEME.text_hint}; font-size: {THEME.font_size_micro}px; background: transparent;")
        row.addWidget(self.facts)

    def set_stock(self, stock) -> None:
        """Show *stock*; the caller hides the bar when there is none."""
        self.carton.setPixmap(carton_pixmap(stock, mini=True))
        self.name.setText(stock.resolved_display_name)
        label, color = family_chip(stock)
        self.family.setText(label)
        self.family.setVisible(bool(label))
        self.family.setStyleSheet(
            f"color: {THEME.text_on_accent}; background: {color}; border-radius: {THEME.radius_sm}px;"
            f" font-size: {THEME.font_size_micro}px; padding: {THEME.space_xs}px {THEME.space_md}px;"
        )
        facts = [process_label(stock), f"ISO {stock.iso}", format_label(stock)]
        self.facts.setText("   ".join(part for part in facts if part))
