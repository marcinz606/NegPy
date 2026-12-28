"""The Metadata tab's cards are roll cards: gear, capture, development and scanning are
facts about the roll, so they follow it until a frame is given something of its own."""

from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from negpy.desktop.controller import AppController
from negpy.desktop.view.sidebar.metadata import MetadataSidebar
from negpy.features.metadata.models import MetadataConfig
from negpy.services.assets.rolls import ROLL_DEFAULT_FIELDS

_CARDS = AppController.METADATA_CARDS


def _stub(*, active_roll_id="roll1", locked_cards=(), metadata=None) -> MagicMock:
    panel = MagicMock()
    panel.state.active_roll_id = active_roll_id
    panel.state.config.metadata = metadata or MetadataConfig()
    panel.controller.locked_roll_cards.side_effect = lambda: set(locked_cards)
    panel._scope_sections = lambda: MetadataSidebar._scope_sections(panel)
    panel._card_keys = lambda: MetadataSidebar._card_keys(panel)
    return panel


def _scope(section) -> str:
    return section.set_scope_buttons.call_args[0][1]


@pytest.mark.parametrize("card_key", _CARDS)
def test_every_metadata_card_has_roll_default_fields(card_key: str):
    section, fields = ROLL_DEFAULT_FIELDS[card_key]
    assert section == "metadata"
    assert fields


def test_no_two_metadata_cards_claim_the_same_field():
    seen: dict[str, str] = {}
    for key in _CARDS:
        for field in ROLL_DEFAULT_FIELDS[key][1]:
            assert field not in seen, f"{field} claimed by both {seen.get(field)} and {key}"
            seen[field] = key


def test_the_frame_number_is_never_roll_wide():
    """A frame number is unique to one frame, so no card may push it."""
    every = {f for key in _CARDS for f in ROLL_DEFAULT_FIELDS[key][1]}
    assert "capture_frame" not in every
    assert "protect_original_metadata" not in every
    assert "description_fields" not in every


def test_cards_read_roll_until_one_is_locked():
    panel = _stub(locked_cards={"metadata_process"})

    MetadataSidebar._sync_scope_buttons(panel)

    assert _scope(panel.process_section) == "frame"
    assert _scope(panel.gear_section) == "roll"
    assert _scope(panel.scanning_section) == "roll"


def test_apply_to_roll_names_the_cards_that_differ_but_not_the_shot():
    """The date, place and exposure belong to one photo, so the caption's button leaves them out."""
    panel = _stub(locked_cards={"metadata_gear", "metadata_scanning", "metadata_capture"})

    MetadataSidebar._sync_scope_buttons(panel)
    panel.caption.offer_to_roll.assert_called_with(["Film and Gear", "Scanning"])

    MetadataSidebar._apply_roll_facts(panel)
    panel.controller.set_card_scope.assert_called_once_with(("metadata_gear", "metadata_process", "metadata_scanning"), "roll")


@pytest.mark.parametrize("stub", [{}, {"active_roll_id": None, "locked_cards": {"metadata_gear"}}])
def test_apply_to_roll_hides_with_nothing_to_apply(stub):
    panel = _stub(**stub)

    MetadataSidebar._sync_scope_buttons(panel)

    panel.caption.offer_to_roll.assert_called_with([])


@pytest.mark.parametrize("locked", ["metadata_capture", "metadata_exposure"])
def test_the_shot_card_is_the_frames_own_when_either_half_is(locked):
    panel = _stub(locked_cards={locked})

    MetadataSidebar._sync_scope_buttons(panel)

    assert _scope(panel.capture_section) == "frame"


def test_the_pair_reads_frame_with_roll_disabled_when_no_roll_spans_the_frames():
    """Metadata is roll-wide by default, but frames that are not one roll have no shared
    camera or stock to read: each is the frame's own. The pair stays visible so that is
    stated rather than left unsaid, with only the unusable half turned off."""
    panel = _stub(active_roll_id=None)

    MetadataSidebar._sync_scope_buttons(panel)

    call = panel.gear_section.set_scope_buttons.call_args
    assert call[0][0] is True
    assert call[0][1] == "frame"
    assert call.kwargs["roll_enabled"] is False


def test_a_cards_count_covers_only_its_own_fields():
    panel = _stub(metadata=replace(MetadataConfig(), developer="HC-110"))

    MetadataSidebar._sync_scope_buttons(panel)

    assert panel.process_section.set_modified.call_args[0][0] == 1
    assert panel.gear_section.set_modified.call_args[0][0] == 0


def test_a_click_routes_through_the_controller():
    panel = _stub()

    MetadataSidebar._on_scope_selected(panel, ("metadata_capture", "metadata_exposure"), "roll")

    panel.controller.set_card_scope.assert_called_once_with(("metadata_capture", "metadata_exposure"), "roll")


def test_reset_to_roll_shows_on_the_cards_the_controller_finds():
    panel = _stub(locked_cards={"metadata_process"})
    panel.controller.roll_revert_cards.side_effect = lambda keys: {"metadata_process"} & set(keys)

    MetadataSidebar._sync_scope_buttons(panel)

    panel.process_section.set_roll_revert.assert_called_with(True)
    panel.gear_section.set_roll_revert.assert_called_with(False)
