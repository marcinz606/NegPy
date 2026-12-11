"""Priority between recognized and manual metering inputs."""

from dataclasses import dataclass
from typing import Optional, Tuple

Rect = Tuple[float, float, float, float]

# Where the metered region came from.
SOURCE_AUTO = "auto"
SOURCE_MANUAL = "manual"
SOURCE_METER_RECT = "meter_rect"
SOURCE_FRAME = "frame"

# Where the black point came from.
DMIN_AUTO = "auto"
DMIN_MANUAL = "manual"
DMIN_FALLBACK = "fallback"


@dataclass(frozen=True)
class MeteringChoice:
    """The region the meters read and where it came from."""

    rect: Optional[Rect] = None
    """The normalized region, or None to read the whole frame."""

    source: str = SOURCE_FRAME
    """Which answer won."""


@dataclass(frozen=True)
class DminChoice:
    """Where the thin end of the density window comes from."""

    value: Optional[tuple] = None
    """The per-channel log10 value, or None to use the analyzed thin end."""

    source: str = DMIN_FALLBACK
    """Which answer won."""


def resolve_metering_choice(
    analysis_rect: Optional[Rect],
    meter_rect: Optional[Rect],
    recognized_metering: Optional[Rect],
    auto_metering: bool,
) -> MeteringChoice:
    """The region the meters read.

    The order is: the hand-drawn region, then the recognized window when its switch is on,
    then the detected picture box, then the whole frame. A hand-drawn region outranks the
    automatic answers: the user drew it, so it is the one they meant. The crop ROI is not
    here: it is the caller's, and it sits under the hand-drawn region.

    The AI region is not here either: it is a mask, and the meters read the part of it
    that falls inside the region this returns.
    """
    if analysis_rect is not None:
        return MeteringChoice(analysis_rect, SOURCE_MANUAL)
    if auto_metering and recognized_metering is not None:
        return MeteringChoice(recognized_metering, SOURCE_AUTO)
    if meter_rect is not None:
        return MeteringChoice(meter_rect, SOURCE_METER_RECT)
    return MeteringChoice(None, SOURCE_FRAME)


def resolve_dmin_choice(
    manual_dmin: Optional[tuple],
    recognized_base_log: Optional[tuple],
    auto_film_base_dmin: bool,
) -> DminChoice:
    """Where the thin end comes from.

    The order is: the hand-picked value, then the recognized film base when its switch is
    on, then the analyzed thin end. A hand-picked value outranks the automatic answer:
    the user picked it, so it is the one they meant.
    """
    if manual_dmin is not None:
        return DminChoice(manual_dmin, DMIN_MANUAL)
    if auto_film_base_dmin and recognized_base_log is not None:
        return DminChoice(recognized_base_log, DMIN_AUTO)
    return DminChoice(None, DMIN_FALLBACK)
