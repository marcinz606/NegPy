"""The card above the Library's list: a few photos of the selected roll, its facts and its actions."""

from __future__ import annotations

from typing import Any

import qtawesome as qta
from PyQt6.QtCore import QPoint, QRectF, QSize, Qt, QThreadPool, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import QHBoxLayout, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from negpy.desktop.view.styles.templates import COMPACT_BUTTON_HEIGHT, TOOLBAR_ICON_SIZE, compact_button, hint_label, labeled_action
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.elided_label import ElidedLabel
from negpy.desktop.workers.roll_photos import RollPhotosJob
from negpy.kernel.system.i18n import tr

_STRIP_HEIGHT = 72
# The narrowest a photo gets before the strip shows fewer.
_MIN_CELL = 72
# Arrowing through the list reads no files; the row it rests on does.
_LOAD_DELAY_MS = 200


class _PhotoStrip(QWidget):
    """Photos side by side in a recessed well, each one whole in its cell; as many as the width holds."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(_STRIP_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._images: list[QImage | None] = []

    def expect(self, count: int) -> None:
        self._images = [None] * count
        self.update()

    def set_image(self, place: int, image: QImage) -> None:
        if place < len(self._images):
            from negpy.desktop.view.sidebar.files import picture_in_thumbnail

            self._images[place] = image if image.isNull() else image.copy(picture_in_thumbnail(image))
            self.update()

    def images(self) -> list[QImage]:
        return [image for image in self._images if image is not None and not image.isNull()]

    def message(self) -> str:
        """What the well says when it has no photo to show."""
        if self._images and all(image is not None and image.isNull() for image in self._images):
            return tr("Open the roll to see its photos")
        return ""

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(THEME.bg_well))
        p.drawRoundedRect(QRectF(self.rect()), THEME.radius_md, THEME.radius_md)
        if message := self.message():
            p.setPen(QColor(THEME.text_hint))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, message)
            return
        area = QRectF(self.rect()).adjusted(THEME.space_md, THEME.space_md, -THEME.space_md, -THEME.space_md)
        cells = max(1, min(len(self._images), int((area.width() + THEME.space_sm) // (_MIN_CELL + THEME.space_sm))))
        # A short roll keeps the cell size of a long one, so its photos do not float apart.
        width = min((area.width() - THEME.space_sm * (cells - 1)) / cells, area.height() * 1.5)
        for place, image in enumerate(self._images[:cells]):
            cell = QRectF(area.left() + place * (width + THEME.space_sm), area.top(), width, area.height())
            if image is None or image.isNull():
                p.setBrush(QColor(THEME.bg_card))
                p.drawRoundedRect(cell, THEME.radius_sm, THEME.radius_sm)
                continue
            scale = min(cell.width() / image.width(), cell.height() / image.height())
            fitted = QRectF(0, 0, image.width() * scale, image.height() * scale)
            fitted.moveCenter(cell.center())
            p.drawImage(fitted, image)


class RollDetails(QWidget):
    """Reads its photos only while it shows, and only once the selection rests on a roll."""

    open_requested = pyqtSignal()
    locate_requested = pyqtSignal()
    menu_requested = pyqtSignal(QPoint)

    def __init__(self, store: Any) -> None:
        super().__init__()
        self._store = store
        self._wanted: tuple[str, tuple[str, ...], str] | None = None
        self._loaded: tuple[str, tuple[str, ...], str] | None = None
        self._job: RollPhotosJob | None = None
        self._missing = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(_LOAD_DELAY_MS)
        self._timer.timeout.connect(self._load)

        self.strip = _PhotoStrip()
        self.name_label = ElidedLabel("")
        self.name_label.setStyleSheet(f"color: {THEME.text_primary}; font-weight: {THEME.weight_semibold};")
        self.open_label = hint_label(tr("Open"))
        self.open_label.setWordWrap(False)
        self.open_btn = compact_button(
            labeled_action("", tr("Open"), tr("Open this roll, as a double-click on its row does"), primary=True)
        )
        self.open_btn.clicked.connect(lambda: (self.locate_requested if self._missing else self.open_requested).emit())
        self.menu_btn = QToolButton()
        self.menu_btn.setProperty("boxed", True)
        self.menu_btn.setIcon(qta.icon("np.dots-vertical", color=THEME.text_primary, color_disabled=THEME.text_muted))
        self.menu_btn.setIconSize(QSize(TOOLBAR_ICON_SIZE, TOOLBAR_ICON_SIZE))
        self.menu_btn.setFixedHeight(COMPACT_BUTTON_HEIGHT)
        self.menu_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.menu_btn.setToolTip(tr("What you can do with this roll"))
        self.menu_btn.setAccessibleName(tr("More"))
        self.menu_btn.clicked.connect(lambda: self.menu_requested.emit(self.menu_btn.mapToGlobal(self.menu_btn.rect().bottomLeft())))
        self.detail_label = ElidedLabel("")

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(THEME.space_md)
        row.addWidget(self.name_label, 1)
        for widget in (self.open_label, self.open_btn, self.menu_btn):
            row.addWidget(widget)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(THEME.space_sm)
        layout.addWidget(self.strip)
        layout.addLayout(row)
        layout.addWidget(self.detail_label)
        self.show_nothing()

    def show_nothing(self) -> None:
        """No roll to describe. The card keeps its height, so the first click moves no row."""
        self._set_wanted(None)
        self.name_label.setText(tr("No roll selected"))
        self._set_detail(tr("Select a roll to see its photos."), False)
        self.open_label.hide()
        for button in (self.open_btn, self.menu_btn):
            button.setVisible(True)
            button.setEnabled(False)

    def show_roll(self, roll_id: str, name: str, detail: str, photos: list[str], mode: str, *, is_open: bool, missing: bool) -> None:
        self._set_wanted((roll_id, () if missing else tuple(photos), mode))
        self._missing = missing
        self.name_label.setText(name)
        self._set_detail(detail, missing)
        self.open_label.setVisible(is_open and not missing)
        self.open_btn.setVisible(missing or not is_open)
        self.open_btn.setText(tr("Locate Folder…") if missing else tr("Open"))
        for button in (self.open_btn, self.menu_btn):
            button.setEnabled(True)

    def _set_detail(self, text: str, missing: bool) -> None:
        self.detail_label.setText(text)
        self.detail_label.setStyleSheet(f"color: {THEME.warn_amber if missing else THEME.text_hint}; font-size: {THEME.font_size_small}px;")

    def _set_wanted(self, wanted: tuple[str, tuple[str, ...], str] | None) -> None:
        if wanted == self._wanted:
            return
        self._wanted = wanted
        self._cancel()
        self.strip.expect(len(wanted[1]) if wanted else 0)
        self._loaded = None
        self._timer.start()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        # A frame edited since the last look has a new thumbnail.
        self._loaded = None
        self._timer.start()

    def _cancel(self) -> None:
        self._timer.stop()
        if self._job is not None:
            self._job.signals.loaded.disconnect(self.strip.set_image)
            self._job.cancel()
            self._job = None

    def _load(self) -> None:
        if not self.isVisible() or self._wanted is None or self._wanted == self._loaded:
            return
        self._cancel()
        self._loaded = self._wanted
        roll_id, photos, mode = self._wanted
        if not photos:
            return
        self._job = RollPhotosJob(list(photos), roll_id, self._store, mode)
        self._job.signals.loaded.connect(self.strip.set_image)
        QThreadPool.globalInstance().start(self._job)
