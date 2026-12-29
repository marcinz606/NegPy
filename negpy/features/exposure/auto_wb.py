"""ML AWB (auto white balance by a model): the white point of a color negative from the color of the scene's light.

A model reads the light from the picture as a linear photo. The meter's own white assumes that the
densest near-gray part of the frame is white, and a hazy sky or a lamp breaks that assumption.
docs/PIPELINE.md has the math."""

from dataclasses import dataclass, replace
from typing import Callable, Iterable, Optional, Sequence, Tuple

import negpy_core
import numpy as np

from negpy.domain.types import ImageBuffer
from negpy.features.process.models import ProcessConfig, ProcessMode, invalidate_local_bounds

# The green slope of a C-41 film, density per log exposure.
GREEN_GAMMA = 0.6
# Red and blue density range against green of a typical frame, on white light with a Bayer sensor: used until
# the library holds enough of the user's own frames (`film_contrast`).
DEFAULT_CONTRAST = (0.797, 1.21)
# The film's red and blue slopes against that typical frame, measured on white things in sunlight. The densest
# near-gray part of most frames is sky or shade, bluer than sunlight, so the typical ratios themselves would
# print a white thing too warm.
SUNLIT_WHITE = (1.12, 0.96)
# A light moves the red and blue ranges apart, a scanner moves both the same way against green. A shared
# move up to SCENE_SHIFT (natural log) is the scene's own colors; past it the slopes follow the frame, up to
# MAX_SCANNER_SHIFT, so that a frame of one color can't set them.
SCENE_SHIFT = 0.08
MAX_SCANNER_SHIFT = 0.2
# Frames the library needs before its own median replaces DEFAULT_CONTRAST.
MIN_CONTRAST_FRAMES = 12
# The model's input size.
SCENE_SIZE = 224
_SCENE_WHITE_PERCENTILE = 99.5
# Under this green density range the frame holds no picture to read.
_MIN_GREEN_RANGE = 0.05

# A linear picture (SCENE_SIZE, SCENE_SIZE, 3) to its light's RGB, or None when the model cannot run.
LightReader = Callable[[np.ndarray], Optional[np.ndarray]]


@dataclass(frozen=True)
class AutoWb:
    """What the bounds analysis needs to set the dense end from the scene's light."""

    read_light: LightReader
    strength: float
    # Per-channel slope, density per log exposure, after the crosstalk unmix.
    gammas: Tuple[float, float, float]
    # A typical frame's density ranges, on the same scale.
    typical: Tuple[float, float, float]


def auto_wb_for(process: ProcessConfig, unmix: Optional[np.ndarray], read_light: Optional[LightReader]) -> Optional[AutoWb]:
    """The frame's ML AWB, or None when the meter's own white stands."""
    if read_light is None or not process.auto_wb or process.auto_wb_strength <= 0.0:
        return None
    if process.process_mode != ProcessMode.C41:
        return None
    red, blue = process.auto_wb_contrast or DEFAULT_CONTRAST
    typical = GREEN_GAMMA * np.array([red, 1.0, blue])
    gammas = typical * (SUNLIT_WHITE[0], 1.0, SUNLIT_WHITE[1])
    if unmix is not None:
        mix = np.asarray(unmix, dtype=np.float64).reshape(3, 3)
        typical, gammas = mix @ typical, mix @ gammas
    if min(typical.min(), gammas.min()) <= 0.0:
        return None
    return AutoWb(read_light, float(process.auto_wb_strength), tuple(gammas.tolist()), tuple(typical.tolist()))


def takes_auto_wb(process: ProcessConfig) -> bool:
    """Whether turning ML AWB on or off can change the frame: a color negative that measures its own white."""
    if process.process_mode != ProcessMode.C41 or process.lock_bounds:
        return False
    return process.manual_dmax is None and not process.use_color_average


def with_auto_wb(process: ProcessConfig, on: bool, contrast: Optional[Tuple[float, float]] = None) -> ProcessConfig:
    """*process* with ML AWB on, going by the film *contrast*, or off. The frame measures again."""
    values = {"auto_wb": True, "auto_wb_contrast": contrast} if on else {"auto_wb": False}
    return replace(process, **values, **invalidate_local_bounds(process))


def auto_wb_sets_white(process: ProcessConfig) -> bool:
    """Whether the frame prints on the model's white, given its file. A roll's color average and a
    picked Dmax each replace it."""
    if process.process_mode != ProcessMode.C41 or not process.auto_wb or process.auto_wb_strength <= 0.0:
        return False
    return process.manual_dmax is None and not (process.use_color_average and process.is_locked_initialized)


def film_contrast(bounds: Iterable[Tuple[Sequence[float], Sequence[float]]]) -> Optional[Tuple[float, float]]:
    """Red and blue density range against green: the median over measured (floors, ceils) of color
    negatives. The film and the scanner set it and the light only scatters it, so many frames give
    it and one frame does not. None below MIN_CONTRAST_FRAMES."""
    spans = np.array([np.subtract(ceils, floors) for floors, ceils in bounds], dtype=np.float64).reshape(-1, 3)
    spans = spans[(spans > _MIN_GREEN_RANGE).all(axis=1)]
    if len(spans) < MIN_CONTRAST_FRAMES:
        return None
    red, blue = np.median(spans[:, [0, 2]] / spans[:, 1:2], axis=0)
    return round(float(red), 3), round(float(blue), 3)


def scene_picture(img_log: ImageBuffer, base: Sequence[float], gammas: Sequence[float]) -> Optional[np.ndarray]:
    """The negative grid as the linear picture of the scene, 0 to 1, at the model's size."""
    density = np.clip(np.asarray(base, dtype=np.float64) - img_log, 0.0, None)
    light = 10.0 ** (density / np.asarray(gammas, dtype=np.float64)) - 1.0
    white = float(np.percentile(light, _SCENE_WHITE_PERCENTILE))
    if not np.isfinite(white) or white <= 0.0:
        return None
    picture = np.ascontiguousarray(np.clip(light / white, 0.0, 1.0), dtype=np.float32)
    return negpy_core.resize_area(picture, (SCENE_SIZE, SCENE_SIZE))


def slopes_for_frame(gammas: Sequence[float], typical: Sequence[float], ranges: np.ndarray) -> np.ndarray:
    """*gammas* moved toward a frame whose density *ranges* show another scanner than the *typical* frame's."""
    usual = np.asarray(typical, dtype=np.float64)
    apart = np.log(ranges / ranges[1]) - np.log(usual / usual[1])
    shared = float(apart[0] + apart[2]) / 2.0
    shift = float(np.sign(shared)) * min(max(abs(shared) - SCENE_SHIFT, 0.0), MAX_SCANNER_SHIFT)
    return np.asarray(gammas, dtype=np.float64) * np.exp([shift, 0.0, shift])


def auto_wb_color_floors(
    auto_wb: AutoWb,
    img_log: ImageBuffer,
    neutral: Tuple[Sequence[float], Sequence[float]],
    floors: Sequence[float],
    ceils: Sequence[float],
    c_floors: Sequence[float],
    c_ceils: Sequence[float],
) -> Optional[list]:
    """The dense-end color refs under the light the model reads; green keeps its place. *neutral* is the
    frame's (floors, ceils) apart from the clip sliders: the model's picture comes from it, so that a drag
    reads the light once. None leaves the meter's own refs."""
    span, ranges = np.abs(np.subtract(ceils, floors)), np.abs(np.subtract(neutral[1], neutral[0]))
    if min(span.min(), ranges.min()) < _MIN_GREEN_RANGE:
        return None
    gammas = slopes_for_frame(auto_wb.gammas, auto_wb.typical, ranges)
    picture = scene_picture(img_log, neutral[1], gammas)
    light = auto_wb.read_light(picture) if picture is not None else None
    if light is None:
        return None
    light = np.asarray(light, dtype=np.float64)
    if not np.isfinite(light).all() or light.min() <= 0.0:
        return None
    # The density of a gray as bright as the frame's green white, under that light.
    white = span[1] * gammas / gammas[1] + gammas * np.log10(light / light[1])
    if white.min() < _MIN_GREEN_RANGE:
        return None
    share = auto_wb.strength
    ratio = (span / span[1]) ** (1.0 - share) * (white / white[1]) ** share
    green = c_floors[1] - c_ceils[1]
    return [float(c_ceils[ch] + green * ratio[ch]) for ch in range(3)]
