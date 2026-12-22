"""The crop-template control: Instagram Feed, Feed Square and Story crops."""

from __future__ import annotations

import qtawesome as qta
from PyQt6.QtCore import QSize

from negpy.desktop.controller import AppController
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.segmented_choice import MenuButton
from negpy.features.geometry.social import CROP_TEMPLATES
from negpy.kernel.system.i18n import tr


def instagram_crop_button(controller: AppController) -> MenuButton:
    """A menu of one-shot Instagram crop templates for the active frame."""
    button = MenuButton(tr("Crop to an Instagram Feed, Square or Story size."))
    button.setText(tr("Instagram sizes"))
    button.setIcon(qta.icon("mdi6.instagram", color=THEME.text_primary))
    button.setIconSize(QSize(16, 16))
    for template in CROP_TEMPLATES:
        label = f"{template.label} · {template.ratio} · {template.width_px}×{template.height_px}"
        action = button.choice_menu.addAction(label)
        action.triggered.connect(lambda _checked=False, chosen=template: controller.apply_crop_template(chosen))
    return button
