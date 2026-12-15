"""Auto Upright: turn a frame the way the AI found it, and turn it back.

The button is a switch: the first click turns the frame upright, the second puts
it back where it was. Which of the two a click does depends on what the frame
carries, so the state has to be remembered on the frame itself.
"""

from __future__ import annotations

from dataclasses import replace

from negpy.features.geometry.models import GeometryConfig


def user_changed_since_applied(geometry: GeometryConfig) -> bool:
    """Whether the frame's angle moved since Auto Upright turned it.

    Auto Upright records the angle it left behind, so a frame the user turned
    after that is told from one they did not. A frame Auto Upright never turned
    carries no record, and nobody changed anything: it reads as untouched.
    """
    applied = geometry.auto_upright_applied
    if applied is None:
        return False
    return (applied % 4) != (geometry.rotation % 4)


def can_revert(geometry: GeometryConfig) -> bool:
    """Whether Auto Upright turned this frame and nobody touched it since."""
    return geometry.auto_upright_before is not None and not user_changed_since_applied(geometry)


def apply_upright(geometry: GeometryConfig, quarter_turns: int) -> GeometryConfig:
    """The geometry that stands the frame upright.

    The turn is a delta from where the frame is now, because the AI read the frame
    as it is shown and its answer already accounts for the rotation the frame
    carries. The angle it came from is kept, so a second click can put it back.
    """
    from negpy.services.ai.orientation import upright_delta

    delta = upright_delta(quarter_turns, geometry.flip_horizontal, geometry.flip_vertical)
    if delta == 0:
        return geometry
    return replace(
        geometry,
        rotation=(geometry.rotation + delta) % 4,
        auto_upright_applied=(geometry.rotation + delta) % 4,
        auto_upright_before=geometry.rotation,
    )


def revert_upright(geometry: GeometryConfig) -> GeometryConfig:
    """The geometry that puts the frame back where Auto Upright found it."""
    previous = geometry.auto_upright_before
    if previous is None:
        return geometry
    return replace(
        geometry,
        rotation=previous % 4,
        # The bookkeeping goes with it, so the next click turns the frame again.
        auto_upright_applied=None,
        auto_upright_before=None,
    )
