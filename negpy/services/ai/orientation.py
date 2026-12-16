"""The auto-upright criterion: the direction the AI found, and what the canvas must
do about it.

Two conventions meet here, and mixing them up is the whole trap:

| Saying | Convention |
|---|---|
| The model's `quarter_turns` | **Clockwise** (how far to turn to make it upright) |
| `geometry.rotation` (the pipeline) | **Counter-clockwise** quarter turns (`np.rot90`'s convention) |

The step between them must account for the mirror: a mirror **flips handedness**,
so the same turn reads the other way round. The helpers below do that conversion
once, so no caller has to.

# Why the current rotation is the starting point

The AI reads the frame **as it is shown** (the engine hands it a copy of the
rendered picture), so its answer already accounts for the rotation the frame
carries. What is left to do is the turn from where the frame is now to where it
stands upright — hence a delta from the current angle, never an absolute one.
"""

from __future__ import annotations

from dataclasses import dataclass

# The lowest confidence the orientation model may have and still be believed. The
# official standard tier abstains below 0.629, so a frame under it says nothing
# about which way is up.
MINIMUM_CONFIDENCE = 0.629


def flips_handedness(flip_horizontal: bool, flip_vertical: bool) -> bool:
    """Whether the mirrors flip the handedness of a turn.

    One mirror flips it; two mirrors together are a 180° turn, which does not.
    So the question is whether the two switches agree, not how many are on.
    """
    return flip_horizontal != flip_vertical


@dataclass(frozen=True)
class Orientation:
    """What the orientation model found in one frame."""

    # How far the picture leans off upright, clockwise, in degrees (0…359).
    content_angle: float
    # How sure the model is (0…1).
    confidence: float
    # The correction as whole clockwise quarter turns (0…3): how far to turn to
    # make the frame upright.
    quarter_turns: int

    @property
    def is_reliable(self) -> bool:
        """The model is sure enough to act on."""
        return self.confidence >= MINIMUM_CONFIDENCE


def upright_delta(quarter_turns: int, flip_horizontal: bool, flip_vertical: bool) -> int:
    """The turn that makes the frame upright, in pipeline quarter turns.

    Counter-clockwise is positive, as `geometry.rotation` counts it. A mirror
    flips the handedness of a turn, so the sign follows the mirrors.

    Measured on the real pipeline: with no mirror a clockwise turn of one
    quarter moves `rotation` from 0 to 3; with one mirror it moves it to 1.
    """
    clockwise = quarter_turns % 4
    if flips_handedness(flip_horizontal, flip_vertical):
        return clockwise
    return (-clockwise) % 4


def is_upright(quarter_turns: int, flip_horizontal: bool, flip_vertical: bool) -> bool:
    """Whether the frame is already the way up."""
    return upright_delta(quarter_turns, flip_horizontal, flip_vertical) == 0
