"""Instagram crop templates: ratios, forced orientation and the Crop-card menu."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from negpy.desktop.controller import AppController
from negpy.desktop.view.widgets.crop_templates import instagram_crop_button
from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.logic import fit_roi_to_ratio
from negpy.features.geometry.models import GeometryConfig
from negpy.features.geometry.social import CROP_TEMPLATES


def test_instagram_templates_cover_feed_square_and_story() -> None:
    by_id = {template.id: template for template in CROP_TEMPLATES}
    assert set(by_id) == {"instagram-feed", "instagram-feed-square", "instagram-story"}
    assert (by_id["instagram-feed"].ratio, by_id["instagram-feed"].width_px, by_id["instagram-feed"].height_px) == (
        "4:5",
        1080,
        1350,
    )
    assert (by_id["instagram-feed-square"].ratio, by_id["instagram-feed-square"].width_px, by_id["instagram-feed-square"].height_px) == (
        "1:1",
        1080,
        1080,
    )
    assert (by_id["instagram-story"].ratio, by_id["instagram-story"].width_px, by_id["instagram-story"].height_px) == (
        "9:16",
        1080,
        1920,
    )


def test_forced_fit_keeps_a_portrait_ratio_on_a_landscape_frame() -> None:
    y1, y2, x1, x2 = fit_roi_to_ratio((0, 2000, 0, 3000), "9:16")
    assert (y1, y2) == (0, 2000)
    assert (x1, x2) == (938, 2063)
    assert (x2 - x1) / (y2 - y1) == pytest.approx(9 / 16)

    y1, y2, x1, x2 = fit_roi_to_ratio((0, 2000, 0, 3000), "4:5")
    assert (x1, x2) == (700, 2300)
    assert (x2 - x1) / (y2 - y1) == pytest.approx(4 / 5)


def test_fitting_a_story_into_a_portrait_frame_keeps_it_portrait() -> None:
    y1, y2, x1, x2 = fit_roi_to_ratio((0, 3000, 0, 2000), "9:16")
    assert y1 == 0 and y2 == 3000
    assert x2 - x1 < y2 - y1
    assert (x2 - x1) / (y2 - y1) == pytest.approx(9 / 16, abs=1e-3)


class _ControllerStub:
    def __init__(self, shape, geometry):
        self.state = SimpleNamespace(
            preview_raw=np.zeros(shape, dtype=np.uint8),
            config=WorkspaceConfig(geometry=geometry),
        )
        self.session = MagicMock()
        self.refuse_crop_edit = MagicMock(return_value=False)
        self._render_crop_change = MagicMock()


def test_apply_crop_template_sets_a_manual_portrait_crop() -> None:
    stub = _ControllerStub((2000, 3000, 3), GeometryConfig())
    story = next(template for template in CROP_TEMPLATES if template.id == "instagram-story")

    AppController.apply_crop_template(stub, story)

    config = stub.session.update_config.call_args.args[0]
    geometry = config.geometry
    assert geometry.crop_from_auto is False
    assert geometry.crop_detect_key == ""
    assert geometry.autocrop_ratio == "16:9"
    assert geometry.crop_rect is not None
    x1, y1, x2, y2 = geometry.crop_rect
    assert y1 == 0 and y2 == 1
    assert x1 == pytest.approx(938 / 3000)
    assert x2 == pytest.approx(2063 / 3000)
    stub._render_crop_change.assert_called_once()


def test_instagram_menu_lists_templates_and_applies(qapp) -> None:
    controller = MagicMock()
    button = instagram_crop_button(controller)

    labels = [action.text() for action in button.choice_menu.actions()]
    assert button.text() == "Instagram sizes"
    assert labels == [
        "Instagram Feed · 4:5 · 1080×1350",
        "Instagram Feed · 1:1 · 1080×1080",
        "Instagram Story · 9:16 · 1080×1920",
    ]
    button.choice_menu.actions()[2].trigger()
    controller.apply_crop_template.assert_called_once_with(CROP_TEMPLATES[2])
