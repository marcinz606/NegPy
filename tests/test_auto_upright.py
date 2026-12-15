"""Auto Upright: the turn the AI found, the turn back, and who owns the frame."""

from __future__ import annotations

from dataclasses import replace

import pytest

from negpy.features.geometry.auto_upright import (
    apply_upright,
    can_revert,
    revert_upright,
    user_changed_since_applied,
)
from negpy.features.geometry.logic import rotate_geometry_and_analysis
from negpy.features.geometry.models import GeometryConfig
from negpy.services.ai.orientation import (
    MINIMUM_CONFIDENCE,
    Orientation,
    flips_handedness,
    is_upright,
    upright_delta,
)


@pytest.mark.parametrize(
    ("quarter_turns", "flip_horizontal", "flip_vertical", "expected"),
    [
        # No mirror: a clockwise turn moves the pipeline's angle the other way.
        (0, False, False, 0),
        (1, False, False, 3),
        (2, False, False, 2),
        (3, False, False, 1),
        # One mirror flips the handedness of the turn.
        (1, True, False, 1),
        (1, False, True, 1),
        (3, True, False, 3),
        # Two mirrors are a half turn, which does not flip the handedness.
        (1, True, True, 3),
        (3, True, True, 1),
    ],
)
def test_the_turn_the_ai_found_becomes_the_pipeline_turn(quarter_turns, flip_horizontal, flip_vertical, expected) -> None:
    """The model's clockwise turn becomes the pipeline's counter-clockwise one."""
    assert upright_delta(quarter_turns, flip_horizontal, flip_vertical) == expected


@pytest.mark.parametrize("flip_horizontal", [False, True])
@pytest.mark.parametrize("flip_vertical", [False, True])
@pytest.mark.parametrize("start", [0, 1, 2, 3])
@pytest.mark.parametrize("quarter_turns", [0, 1, 2, 3])
def test_the_turn_lands_where_the_criterion_says(start, quarter_turns, flip_vertical, flip_horizontal) -> None:
    """Turning the frame lands on the angle the criterion computed."""
    geometry = GeometryConfig(rotation=start, flip_horizontal=flip_horizontal, flip_vertical=flip_vertical)
    turned = apply_upright(geometry, quarter_turns)
    expected = (start + upright_delta(quarter_turns, flip_horizontal, flip_vertical)) % 4
    assert turned.rotation == expected


def test_a_frame_that_is_already_upright_does_not_move() -> None:
    """The AI says "this way up", so the frame stays where it is."""
    geometry = GeometryConfig(rotation=2)
    turned = apply_upright(geometry, 0)
    assert turned.rotation == 2
    assert turned.auto_upright_before is None


def test_turning_the_frame_back_puts_it_where_it_was() -> None:
    """The second click goes back to the angle the frame carried."""
    geometry = GeometryConfig(rotation=1)
    turned = apply_upright(geometry, 1)
    assert turned.rotation == 0
    assert can_revert(turned)
    back = revert_upright(turned)
    assert back.rotation == 1
    # The bookkeeping goes with it, so the next click turns the frame again.
    assert back.auto_upright_applied is None
    assert back.auto_upright_before is None


def test_a_frame_the_user_turned_afterwards_is_not_reverted() -> None:
    """The user's own turn is not undone by the button."""
    geometry = GeometryConfig(rotation=1)
    turned = apply_upright(geometry, 1)
    moved = replace(turned, rotation=(turned.rotation + 1) % 4)
    assert user_changed_since_applied(moved)
    assert not can_revert(moved)


def test_a_frame_auto_upright_never_touched_reads_as_untouched() -> None:
    """A frame with no record carries nothing the user changed."""
    geometry = GeometryConfig(rotation=3)
    assert not user_changed_since_applied(geometry)
    assert not can_revert(geometry)


@pytest.mark.parametrize("flip_horizontal", [False, True])
@pytest.mark.parametrize("flip_vertical", [False, True])
@pytest.mark.parametrize("start", [0, 1, 2, 3])
@pytest.mark.parametrize("quarter_turns", [0, 1, 2, 3])
def test_turning_and_turning_back_returns_the_frame(start, quarter_turns, flip_vertical, flip_horizontal) -> None:
    """The round trip lands back on the angle the frame started at."""
    geometry = GeometryConfig(rotation=start, flip_horizontal=flip_horizontal, flip_vertical=flip_vertical)
    turned = apply_upright(geometry, quarter_turns)
    if not can_revert(turned):
        return
    back = revert_upright(turned)
    delta = (back.rotation - turned.rotation) % 4
    direction = delta if turned.flip_horizontal == turned.flip_vertical else -delta
    rolled, _ = rotate_geometry_and_analysis(turned, None, direction)
    assert rolled.rotation == start


def test_a_mirror_flips_the_handedness_of_a_turn() -> None:
    """One mirror flips it; two mirrors are a half turn and do not."""
    assert not flips_handedness(False, False)
    assert flips_handedness(True, False)
    assert flips_handedness(False, True)
    assert not flips_handedness(True, True)


def test_the_model_must_be_sure_enough_to_act_on() -> None:
    """A frame the model is unsure about says nothing about which way is up."""
    sure = Orientation(content_angle=90.0, confidence=0.91, quarter_turns=3)
    unsure = Orientation(content_angle=90.0, confidence=MINIMUM_CONFIDENCE - 0.01, quarter_turns=3)
    assert sure.is_reliable
    assert not unsure.is_reliable


def test_a_frame_the_model_says_is_upright_reads_as_upright() -> None:
    """The panel says so instead of pretending the button did nothing."""
    assert is_upright(0, False, False)
    assert not is_upright(1, False, False)
