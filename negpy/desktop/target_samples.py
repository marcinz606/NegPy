"""Which frames of the open roll the targets window shows: four that Auto Density and Auto Grade treat differently."""

from typing import NamedTuple, Sequence

import numpy as np

from negpy.kernel.system.i18n import mark

BRIGHT, NORMAL, FLAT, DARK = mark("Bright scene"), mark("Normal scene"), mark("Flat scene"), mark("Dark scene")

#: The tone range, of 0 to 1, under which a frame is a blank one: a leader, or a shot with the lens cap on.
BLANK_RANGE = 0.08
#: How far in from either end of the roll a sample is taken, so one odd frame does not stand for it.
_IN_FROM_END = 0.05


class FrameTone(NamedTuple):
    """How a frame's thumbnail prints, each of 0 (black) to 1 (white)."""

    middle: float
    range: float


def frame_tone(pixels: np.ndarray) -> FrameTone:
    """The tone of a picture's uint8 RGB `pixels`, read in its middle: an uncropped scan has film edge and bare light around it."""
    height, width = pixels.shape[:2]
    # Every other pixel tells as much, and a session may hold thousands of frames.
    middle_part = pixels[height // 4 : height - height // 4 : 2, width // 4 : width - width // 4 : 2, :3]
    luma = middle_part.astype(np.float32) @ np.array([0.3, 0.6, 0.1], np.float32) / 255.0
    low, middle, high = np.percentile(luma, (10, 50, 90))
    return FrameTone(float(middle), float(high - low))


def pick_samples(tones: Sequence[FrameTone]) -> list[tuple[str, int]]:
    """(name, index into *tones*) of up to four frames, bright to dark. Fewer frames give fewer names."""
    shown = [i for i, tone in enumerate(tones) if tone.range >= BLANK_RANGE] or list(range(len(tones)))
    by_middle = sorted(shown, key=lambda i: tones[i].middle)
    if len(by_middle) == 1:
        return [(NORMAL, by_middle[0])]

    def take(order: list[int]) -> int:
        i = order[round(_IN_FROM_END * (len(order) - 1))]
        by_middle.remove(i)
        return i

    picked = {}
    if by_middle:
        median = tones[by_middle[len(by_middle) // 2]].middle
        picked[DARK] = take(list(by_middle))
        picked[BRIGHT] = take(by_middle[::-1])
        if len(by_middle) > 1:
            picked[FLAT] = take(sorted(by_middle, key=lambda i: tones[i].range))
        if by_middle:
            picked[NORMAL] = min(by_middle, key=lambda i: abs(tones[i].middle - median))
    return [(name, picked[name]) for name in (BRIGHT, NORMAL, FLAT, DARK) if name in picked]
