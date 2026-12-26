"""Find Duplicates' review: one card per group of frames scanned more than once, where the
user picks the frame to keep and what happens to the rest."""

import os
from typing import Callable, List, Optional, Sequence, Tuple

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.view.styles.templates import field_label, hint_label, pin_dialog_default, section_subheader
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry
from negpy.desktop.view.widgets.step_combo import StepCombo
from negpy.kernel.system.i18n import tr
from negpy.kernel.system.text import count_of
from negpy.services.assets.duplicates import DuplicateGroup

_TILE_H = 120

# (label, action) in menu order.
_ACTIONS = (
    (tr("Stack"), "stack"),
    (tr("Reject"), "reject"),
    (tr("Move to Trash"), "trash"),
    (tr("Skip"), "skip"),
)
_ACTION_TIP = tr(
    "What happens to the frames not kept: average them into one, mark them rejected, move their files to the Trash, or nothing."
)
#: A largest file this many times the smallest of its type is a scan at a higher resolution.
_RESOLUTION_SIZE_RATIO = 1.5


def default_keep(paths: Sequence[str]) -> str:
    """The largest file: the full-size, least compressed of the copies, and the scan with the
    most film on it to stack the others onto."""
    return max(paths, key=lambda p: (os.path.getsize(p) if os.path.exists(p) else 0, p))


def default_action(group: DuplicateGroup) -> str:
    """Stack for rescans, which average to less noise. Copies of one scan or mixed file types
    average to nothing, and a scan at a lower resolution softens the kept one: reject those."""
    kinds = {os.path.splitext(p)[1].lower() for p in group.paths}
    sizes = [os.path.getsize(p) for p in group.paths if os.path.exists(p)]
    mixed_resolution = bool(sizes) and max(sizes) > _RESOLUTION_SIZE_RATIO * max(1, min(sizes))
    return "reject" if group.same_scan or len(kinds) > 1 or mixed_resolution else "stack"


class _GroupCard(QWidget):
    def __init__(self, group: DuplicateGroup, pixmap_for: Callable[[str], Optional[QPixmap]], parent=None) -> None:
        super().__init__(parent)
        self.group = group
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, THEME.space_md)
        n = len(group.paths)
        title = tr("{n} copies of one scan", n=n) if group.same_scan else tr("{n} scans of one frame", n=n)
        layout.addWidget(section_subheader(title))

        tiles = QHBoxLayout()
        for path in group.paths:
            tile = QVBoxLayout()
            image = QLabel()
            image.setFixedHeight(_TILE_H)
            image.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pix = pixmap_for(path)
            if pix is not None and not pix.isNull():
                image.setPixmap(pix.scaledToHeight(_TILE_H, Qt.TransformationMode.SmoothTransformation))
            image.setToolTip(path)
            tile.addWidget(image)
            name = hint_label(os.path.basename(path))
            name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tile.addWidget(name)
            tiles.addLayout(tile)
        tiles.addStretch()
        layout.addLayout(tiles)

        row = QHBoxLayout()
        row.addWidget(field_label(tr("Keep")))
        self.keep = StepCombo.of(
            [os.path.basename(p) for p in group.paths],
            tr("The frame that stays. Stack aligns the others to it and starts from its edit."),
            data=group.paths,
        )
        self.keep.setCurrentIndex(self.keep.findData(default_keep(group.paths)))
        row.addWidget(self.keep)
        row.addSpacing(THEME.space_md)
        row.addWidget(field_label(tr("Others")))
        self.action = StepCombo.of([label for label, _ in _ACTIONS], _ACTION_TIP, data=[key for _, key in _ACTIONS])
        self.action.setCurrentIndex(self.action.findData(default_action(group)))
        row.addWidget(self.action)
        row.addStretch()
        layout.addLayout(row)

    def decision(self) -> Tuple[Tuple[str, ...], str, str]:
        return self.group.paths, str(self.keep.currentData()), str(self.action.currentData())


class DuplicatesDialog(QDialog):
    def __init__(self, groups: Sequence[DuplicateGroup], pixmap_for: Callable[[str], Optional[QPixmap]], parent=None, *, repo=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Find Duplicates"))
        self.resize(760, 560)
        layout = QVBoxLayout(self)
        frames = sum(len(g.paths) for g in groups)
        layout.addWidget(
            hint_label(
                tr(
                    "{groups} of frames scanned more than once ({frames}). Pick the frame to keep in each, and what happens to the others.",
                    groups=count_of(len(groups), "group"),
                    frames=count_of(frames, "frame"),
                )
            )
        )

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        self.cards = [_GroupCard(g, pixmap_for) for g in groups]
        for card in self.cards:
            body_layout.addWidget(card)
        body_layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)

        btns = QHBoxLayout()
        btns.addStretch()
        self.cancel_btn = QPushButton(tr("Cancel"))
        self.cancel_btn.clicked.connect(self.reject)
        self.apply_btn = QPushButton(tr("Apply"))
        self.apply_btn.clicked.connect(self.accept)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.apply_btn)
        layout.addLayout(btns)
        pin_dialog_default(self.apply_btn, self.cancel_btn)
        remember_dialog_geometry(self, repo, "find_duplicates")

    def decisions(self) -> List[Tuple[Tuple[str, ...], str, str]]:
        return [c.decision() for c in self.cards]
