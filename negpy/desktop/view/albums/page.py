"""The album page: the app's front door, one card per roll.

The page shows every roll the Library holds, what the roll was shot on, and a
strip of its first frames. A double-click on a card opens that roll in the Light
Table. New albums are made from a folder of scans or from picked files.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import qtawesome as qta
from PIL import Image
from PyQt6.QtCore import QPoint, QRect, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLayoutItem,
    QWidgetItem,
    QLabel,
    QLayout,
    QLineEdit,
    QMenu,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.view.styles.templates import (
    TOOLBAR_ICON_SIZE,
    TOOLBAR_BUTTON_HEIGHT,
    default_button_height,
    header_button,
    hint_label,
    labeled_action,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.elided_label import ElidedLabel
from negpy.desktop.view.widgets.sort_button import SortButton
from negpy.kernel.system.i18n import tr
from negpy.kernel.system.text import count_of
from negpy.services.assets.albums import AlbumSummary

# The cover strip's height, the card's own width, and the gap between two cards.
COVER_HEIGHT = 132
CARD_WIDTH = 260
CARD_GAP = 16


def pil_to_qimage(image: Image.Image) -> QImage:
    """A PIL preview as a QImage the card paints."""
    rgb = np.ascontiguousarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    return QImage(rgb.tobytes(), width, height, width * 3, QImage.Format.Format_RGB888).copy()


class FlowLayout(QLayout):
    """Cards of one size, in rows that fill the width.

    The row count follows the width, and every card of a row takes an equal share of
    it, so a row ends at the page's edge instead of leaving a gap beside it.
    """

    def __init__(self, parent=None, spacing: int = 8) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._spacing = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def set_order(self, cards: list[QWidget]) -> None:
        """The cards, in the order they are laid out."""
        self._items = [QWidgetItem(card) for card in cards]

    def itemAt(self, index: int) -> Optional[QLayoutItem]:  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> Optional[QLayoutItem]:  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._layout(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._layout(rect, apply=True)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        return size

    def _layout(self, rect: QRect, apply: bool) -> int:
        """Place the items in rows that fit *rect*'s width; returns the height they need."""
        columns = self._columns(rect.width())
        card_width = (rect.width() - self._spacing * (columns - 1)) // columns
        x = rect.x()
        y = rect.y()
        row_height = 0
        column = 0
        for item in self._items:
            if column == columns:
                x = rect.x()
                y += row_height + self._spacing
                row_height = 0
                column = 0
            height = item.sizeHint().height()
            if apply:
                item.setGeometry(QRect(QPoint(x, y), QSize(card_width, height)))
            x += card_width + self._spacing
            row_height = max(row_height, height)
            column += 1
        return y + row_height - rect.y()

    def _columns(self, width: int) -> int:
        """How many cards fit side by side in *width*."""
        return max(1, (width + self._spacing) // (CARD_WIDTH + self._spacing))


class CoverStrip(QWidget):
    """The card's pictures: the roll's first frames, side by side.

    Each picture fills its cell, cropped to it, as a contact sheet of the roll's
    first frames. A frame without a preview yet leaves its cell empty, so the strip
    shows the frames it has while the rest are still being decoded.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._paths: list[str] = []
        self._images: dict[str, QPixmap] = {}
        self.setFixedHeight(COVER_HEIGHT)

    def set_paths(self, paths: list[str]) -> None:
        self._paths = list(paths)
        self.update()

    def set_image(self, path: str, image: Optional[Image.Image]) -> None:
        """The preview of one frame; None means the frame has no picture."""
        if image is None:
            self._images.pop(path, None)
        else:
            self._images[path] = QPixmap.fromImage(pil_to_qimage(image))
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(CARD_WIDTH, COVER_HEIGHT)

    def paintEvent(self, a0) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(THEME.bg_input))
        if not self._paths:
            painter.setPen(QColor(THEME.text_hint))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, tr("No frames"))
            return
        gap = 2
        width = (self.width() - gap * (len(self._paths) - 1)) / len(self._paths)
        for index, path in enumerate(self._paths):
            cell = QRect(round(index * (width + gap)), 0, round(width), self.height())
            pixmap = self._images.get(path)
            if pixmap is None or pixmap.isNull():
                continue
            # The picture fills its cell: cropped to it, never letterboxed.
            scaled = pixmap.scaled(cell.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
            source = QRect(
                (scaled.width() - cell.width()) // 2,
                (scaled.height() - cell.height()) // 2,
                cell.width(),
                cell.height(),
            )
            painter.drawPixmap(cell, scaled, source)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        # The frame-count badge rides the bottom-right corner, which the width decides.
        badge = self.findChild(QLabel, "album_count_badge")
        if badge is not None:
            badge.move(self.width() - badge.width() - THEME.space_md, self.height() - badge.height() - THEME.space_md)


class AlbumCard(QWidget):
    """One roll on the album page. A double-click opens it in the Light Table."""

    open_requested = pyqtSignal(str)
    menu_requested = pyqtSignal(str, QPoint)

    def __init__(self, summary: AlbumSummary, parent=None) -> None:
        super().__init__(parent)
        self.summary = summary
        # A card is a surface of its own, so the grid reads as cards and not as loose text.
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(
            f"QWidget#album_card {{ background: {THEME.bg_card}; border: 1px solid {THEME.border_primary};"
            f" border-radius: {THEME.radius_md}px; }}"
        )
        self.setObjectName("album_card")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.cover = CoverStrip()
        # The frame count sits on the cover's corner, so a card says how big the roll is at a glance.
        self.count_badge = QLabel(count_of(summary.frame_count, "frame"), self.cover)
        self.count_badge.setObjectName("album_count_badge")
        self.count_badge.setStyleSheet(
            f"color: {THEME.text_primary}; font-size: {THEME.font_size_micro}px; background: {THEME.surface_pill};"
            f" border-radius: {THEME.radius_sm}px; padding: {THEME.space_xs}px {THEME.space_sm}px;"
        )
        self.count_badge.adjustSize()
        self.count_badge.raise_()

        # The card's own menu: the actions on this album, and the way to edit and delete it.
        self.menu_btn = header_button(qta.icon("fa5s.ellipsis-v", color=THEME.text_primary), tr("Actions on this album"))
        self.menu_btn.clicked.connect(self._show_menu)
        root.addWidget(self.cover)

        info = QVBoxLayout()
        info.setContentsMargins(THEME.space_xl, THEME.space_lg, THEME.space_xl, THEME.space_xl)
        info.setSpacing(THEME.space_sm)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(THEME.space_sm)
        self.name_label = ElidedLabel(summary.name or tr("Untitled Album"))
        self.name_label.setStyleSheet(
            f"color: {THEME.text_primary}; font-size: {THEME.font_size_base}px; font-weight: {THEME.weight_medium};"
        )
        title_row.addWidget(self.name_label, 1)
        title_row.addWidget(self.menu_btn, 0, Qt.AlignmentFlag.AlignTop)
        info.addLayout(title_row)

        # What the roll was shot on: the film and the camera, each under its own caption.
        facts = QHBoxLayout()
        facts.setContentsMargins(0, 0, 0, 0)
        facts.setSpacing(THEME.space_md)
        self._fact_values: list[ElidedLabel] = []
        for caption, value in ((tr("Film"), summary.film), (tr("Camera"), summary.camera)):
            column = QVBoxLayout()
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(0)
            head = QLabel(caption)
            head.setStyleSheet(f"color: {THEME.text_hint}; font-size: {THEME.font_size_small}px;")
            column.addWidget(head)
            value_label = ElidedLabel(value or tr("Not set"))
            value_label.setStyleSheet(f"color: {THEME.text_secondary}; font-size: {THEME.font_size_small}px;")
            column.addWidget(value_label)
            facts.addLayout(column, 1)
            self._fact_values.append(value_label)
        info.addLayout(facts)

        self.warning_label = ElidedLabel()
        self.warning_label.setStyleSheet(f"color: {THEME.warn_amber}; font-size: {THEME.font_size_small}px;")
        if summary.folder_missing:
            self.warning_label.setText(tr("Folder missing"))
        elif summary.missing_count:
            self.warning_label.setText(tr("{count} files missing", count=summary.missing_count))
        self.warning_label.setVisible(bool(self.warning_label.text()))
        info.addWidget(self.warning_label)

        root.addLayout(info)

    def _show_menu(self) -> None:
        """The card's menu opens under its own button."""
        self.menu_requested.emit(self.summary.roll_id, self.menu_btn.mapToGlobal(QPoint(0, self.menu_btn.height())))

    def update_summary(self, summary: AlbumSummary) -> None:
        """Take the album's new values, after a rename or a change to its gear."""
        self.summary = summary
        self.name_label.setText(summary.name or tr("Untitled Album"))
        self.count_badge.setText(count_of(summary.frame_count, "frame"))
        self.count_badge.adjustSize()
        self.warning_label.setText("")
        if summary.folder_missing:
            self.warning_label.setText(tr("Folder missing"))
        elif summary.missing_count:
            self.warning_label.setText(tr("{count} files missing", count=summary.missing_count))
        self.warning_label.setVisible(bool(self.warning_label.text()))
        self._sync_facts()

    def _sync_facts(self) -> None:
        """The film and the camera, each under its own caption."""
        for label, value in zip(self._fact_values, (self.summary.film, self.summary.camera)):
            label.setText(value or tr("Not set"))

    def set_cover_paths(self, paths: list[str]) -> None:
        self.cover.set_paths(paths)

    def set_cover_image(self, path: str, image: Optional[Image.Image]) -> None:
        self.cover.set_image(path, image)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self.open_requested.emit(self.summary.roll_id)
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        self.menu_requested.emit(self.summary.roll_id, event.globalPos())
        super().contextMenuEvent(event)


class AlbumPage(QWidget):
    """The album page: a grid of album cards, with a search box and a sort."""

    open_requested = pyqtSignal(str)
    create_requested = pyqtSignal()
    import_subfolders_requested = pyqtSignal()
    refresh_requested = pyqtSignal()
    discovery_filters_requested = pyqtSignal()
    roll_menu_requested = pyqtSignal(str, QPoint)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._cards: dict[str, AlbumCard] = {}
        self._summaries: list[AlbumSummary] = []
        self._sort = "recent"

        root = QVBoxLayout(self)
        root.setContentsMargins(THEME.space_2xl, THEME.space_xl, THEME.space_2xl, THEME.space_2xl)
        root.setSpacing(THEME.space_lg)

        header = QHBoxLayout()
        header.setSpacing(THEME.space_lg)
        self.title_label = QLabel(tr("My Albums"))
        self.title_label.setStyleSheet(
            f"color: {THEME.text_primary}; font-size: {THEME.font_size_title}px; font-weight: {THEME.weight_semibold};"
        )
        header.addWidget(self.title_label)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText(tr("Search albums…"))
        self.search_input.setToolTip(tr("Show the albums whose name, film or camera holds this text"))
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setFixedHeight(default_button_height())
        header.addWidget(self.search_input, 1)

        self.sort_btn = SortButton(
            (("recent", tr("Newest")), ("name", tr("Name")), ("shots", tr("Frame Count"))),
            tr("Sort the album list"),
        )
        self.sort_btn.order_selected.connect(self._set_sort)
        header.addWidget(self.sort_btn)

        # Import a parent of scan folders as one roll per subfolder.
        self.import_subfolders_btn = QToolButton()
        self.import_subfolders_btn.setIcon(qta.icon("mdi6.folder-plus-outline", color=THEME.text_primary))
        self.import_subfolders_btn.setText(tr("Import"))
        self.import_subfolders_btn.setToolTip(wrap_tooltip(tr("Import a folder as a roll, or its subfolders as one roll each")))
        self.import_subfolders_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        import_menu = QMenu(self.import_subfolders_btn)
        import_menu.addAction(tr("Import Folder as a Roll…")).triggered.connect(self.create_requested.emit)
        import_menu.addAction(tr("Import Subfolders as Rolls…")).triggered.connect(self.import_subfolders_requested.emit)
        self.import_subfolders_btn.setMenu(import_menu)
        self.import_subfolders_btn.setProperty("boxed", True)
        self.import_subfolders_btn.setIconSize(QSize(TOOLBAR_ICON_SIZE, TOOLBAR_ICON_SIZE))
        self.import_subfolders_btn.setFixedHeight(TOOLBAR_BUTTON_HEIGHT)
        self.import_subfolders_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.import_subfolders_btn.setProperty("dropdown", True)
        header.addWidget(self.import_subfolders_btn)

        # Refresh, and the filters that decide which folders discovery skips.
        self.more_btn = QToolButton()
        self.more_btn.setObjectName("toolbar_overflow")
        self.more_btn.setIcon(qta.icon("fa5s.ellipsis-v", color=THEME.text_primary))
        self.more_btn.setToolTip(tr("Refresh, and the filters that decide which folders discovery skips"))
        self.more_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        more_menu = QMenu(self.more_btn)
        more_menu.setToolTipsVisible(True)
        self.refresh_action = more_menu.addAction(tr("Refresh"))
        self.refresh_action.setToolTip(tr("Find new rolls in imported folders, and recount the frames of each roll."))
        self.refresh_action.triggered.connect(self.refresh_requested.emit)
        self.filters_action = more_menu.addAction(tr("Discovery Filters…"))
        self.filters_action.setToolTip(tr("Discovery Filters: folder names that importing subfolders and Refresh skip"))
        self.filters_action.triggered.connect(self.discovery_filters_requested.emit)
        self.more_btn.setMenu(more_menu)
        self.more_btn.setProperty("boxed", True)
        self.more_btn.setIconSize(QSize(TOOLBAR_ICON_SIZE, TOOLBAR_ICON_SIZE))
        self.more_btn.setFixedHeight(TOOLBAR_BUTTON_HEIGHT)
        header.addWidget(self.more_btn)

        self.create_btn = labeled_action("mdi6.plus", tr("New Album"), tr("Create an album from a folder of scans or from picked files"))
        self.create_btn.clicked.connect(self.create_requested.emit)
        header.addWidget(self.create_btn)
        root.addLayout(header)

        self.album_scroll = QScrollArea()
        self.album_scroll.setWidgetResizable(True)
        self.album_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.grid_host = QWidget()
        self.grid = FlowLayout(self.grid_host, spacing=THEME.space_2xl)
        self.grid_host.setLayout(self.grid)
        self.album_scroll.setWidget(self.grid_host)
        root.addWidget(self.album_scroll, 1)

        self.empty_label = hint_label(tr("No albums yet. Click New Album to make one from a folder of scans."))
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setVisible(False)
        root.addWidget(self.empty_label)

        self.search_input.textChanged.connect(lambda _text: self._reflow())

    def set_summaries(self, summaries: list[AlbumSummary]) -> None:
        """Replace the page's albums, keeping the cards that are still there."""
        self._summaries = list(summaries)
        wanted = {summary.roll_id for summary in summaries}
        for roll_id, card in list(self._cards.items()):
            if roll_id not in wanted:
                self.grid.removeWidget(card)
                card.setParent(None)
                card.deleteLater()
                del self._cards[roll_id]
        for summary in summaries:
            card = self._cards.get(summary.roll_id)
            if card is None:
                card = AlbumCard(summary)
                card.open_requested.connect(self.open_requested.emit)
                card.menu_requested.connect(self.roll_menu_requested.emit)
                self._cards[summary.roll_id] = card
                self.grid.addWidget(card)
            else:
                # The card is still there, but its album was renamed or its gear changed.
                card.update_summary(summary)
        self._reflow()

    def card(self, roll_id: str) -> Optional[AlbumCard]:
        return self._cards.get(roll_id)

    def set_cover_paths(self, roll_id: str, paths: list[str]) -> None:
        card = self._cards.get(roll_id)
        if card is not None:
            card.set_cover_paths(paths)

    def set_cover_image(self, roll_id: str, path: str, image: Optional[Image.Image]) -> None:
        card = self._cards.get(roll_id)
        if card is not None:
            card.set_cover_image(path, image)

    def _set_sort(self, order: str) -> None:
        self._sort = order
        self._reflow()

    def _visible(self) -> list[AlbumSummary]:
        """The albums the search box keeps, in the chosen order."""
        needle = self.search_input.text().strip().casefold()
        summaries = [s for s in self._summaries if not needle or needle in f"{s.name} {s.film} {s.camera} {s.lens}".casefold()]
        if self._sort == "name":
            summaries.sort(key=lambda s: s.name.casefold())
        elif self._sort == "shots":
            summaries.sort(key=lambda s: -s.frame_count)
        else:
            summaries.sort(key=lambda s: -s.created_at)
        return summaries

    def _reflow(self) -> None:
        """Show the albums the filter keeps, in order."""
        visible = self._visible()
        # The flow layout walks its items in order, so the visible ones are put back in order.
        self.grid.set_order([self._cards[s.roll_id] for s in visible if s.roll_id in self._cards])
        self.empty_label.setVisible(not visible)
        self.title_label.setText(tr("My Albums ({count})", count=len(visible)))
        self.grid.invalidate()
        self.grid_host.updateGeometry()
