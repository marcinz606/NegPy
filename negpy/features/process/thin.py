"""Thin Negatives: an underexposed color negative's toe is expanded on the linear source, above the
clear film base. docs/PIPELINE.md has the math."""

import hashlib
from typing import NamedTuple, Optional, Sequence

import negpy_core
import numpy as np

from negpy.domain.types import LUMA_B, LUMA_G, LUMA_R, ImageBuffer
from negpy.features.exposure.models import ThinPrint
from negpy.features.exposure.normalization import LogNegativeBounds, effective_crosstalk_matrix, unmix_log_image
from negpy.features.process.models import ProcessConfig, ProcessMode
from negpy.features.process.path import RenderPath, render_path

#: The dense end above the film base, in luma density: the whole correction at the first and none from the second.
THIN_FULL = 0.30
THIN_NONE = 0.65
#: The same for the frame's middle, which tells a flat, well-exposed scene from a thin one.
MID_FULL = 0.20
MID_NONE = 0.40
#: THIN_NONE on a frame with no film base but its own thin end: a flat, well-exposed scene holds no clear film.
THIN_NONE_ALONE = 0.45
#: Extra slope at the film base at strength 1, and the density over which it fades.
TOE_GAIN = 3.8
TOE_KNEE = 0.18
#: The share of the toe gain that the color differences take, and their scale at the whole correction.
CHROMA_SHARE = 0.25
CHROMA_SCALE = 0.7
#: The warmth of lights (thin_color): 0 holds CHROMA_SCALE at every tone and 1 rises to DENSE_CHROMA_SCALE at a
#: dense tone.
DENSE_CHROMA_SCALE = 1.3
#: The density above the film base over which the toe gain rises from none, so base grain stays.
TOE_NOISE = 0.012 / 1.228
#: The channel range over green's on a frame with no roll ratio.
SPAN_CLAMP = (0.85, 1.15)
#: The density of a frame's thin end above the base, for its weight: a scene with no tone near the base is not thin.
FLOOR_FULL = 0.06
FLOOR_NONE = 0.16
#: Percentiles of the metered log grid: a frame's dense end, its middle and its thin end.
DENSE_PCT = 10.0
MID_PCT = 50.0
THIN_PCT = 99.5
#: Percentile over a roll's frames of their thin ends: the clear film base.
ROLL_BASE_PCT = 90.0
#: The fewest frames that give a roll its base when none of them is exposed well enough to give the ratio: a
#: few flat scenes can hold no clear film.
MIN_ROLL_FRAMES = 4

_LUMA = np.array([LUMA_R, LUMA_G, LUMA_B], dtype=np.float64)
_NEUTRAL = (1.0, 1.0, 1.0)


class ThinReading(NamedTuple):
    """What one frame tells its roll, in raw log10 transmittance."""

    thin: tuple[float, float, float]
    mid: tuple[float, float, float]
    dense: tuple[float, float, float]
    mid_luma: float
    dense_luma: float
    thin_luma: float = 0.0


def read_frame(log_grid: np.ndarray) -> ThinReading:
    """*log_grid*: prefilter_log_grid of the metered area, before the crosstalk unmix."""
    cells = np.asarray(log_grid, dtype=np.float64).reshape(-1, 3)
    dense, mid, thin = np.percentile(cells, (DENSE_PCT, MID_PCT, THIN_PCT), axis=0)
    dense_luma, mid_luma, thin_luma = np.percentile(cells @ _LUMA, (DENSE_PCT, MID_PCT, 100.0 - DENSE_PCT))
    return ThinReading(
        tuple(thin.tolist()), tuple(mid.tolist()), tuple(dense.tolist()), float(mid_luma), float(dense_luma), float(thin_luma)
    )


def pool_reference(readings: Sequence[ThinReading]) -> Optional[tuple]:
    """A roll's (film base RGB, channel range ratio RGB): the base is the thinnest film its frames
    agree on, and the ratio comes from the frames exposed well enough to need no correction."""
    if not readings:
        return None
    base = np.percentile(np.array([r.thin for r in readings]), ROLL_BASE_PCT, axis=0)
    ratios = []
    for r in readings:
        clear = float(base @ _LUMA)
        if clear - r.dense_luma <= THIN_NONE or clear - r.mid_luma <= MID_FULL:
            continue
        density = base - (np.array(r.mid) + np.array(r.dense)) / 2.0
        if np.all(density > 0.0):
            ratios.append(density / float(density @ _LUMA))
    if not ratios and len(readings) < MIN_ROLL_FRAMES:
        return None
    ratio = np.median(np.array(ratios), axis=0) if ratios else np.ones(3)
    return (*(float(v) for v in base), *(float(v) for v in ratio))


def _ramp(density: float, full: float, none: float) -> float:
    t = min(max((none - density) / (none - full), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def thin_weight(mid_density: float, dense_density: float, none: float = THIN_NONE) -> float:
    """1 for a frame whose middle and dense end both lie close above the film base, 0 when either is
    exposed well enough; *none* is the dense end's."""
    return _ramp(dense_density, THIN_FULL, none) * _ramp(mid_density, MID_FULL, MID_NONE)


def applies(process: ProcessConfig) -> bool:
    """Whether a frame can hold a lift: only a color negative on the print path."""
    return process.process_mode == ProcessMode.C41 and render_path(process) is RenderPath.PRINT


def solve_lift(process: ProcessConfig, reading: ThinReading) -> Optional[tuple]:
    """The frame's (weight, strength, film base RGB, channel range ratio RGB, middle's luma density
    above the base, warmth of lights), or None when it is exposed well enough. The base is the
    roll reference's (rolls.thin_reference puts a picked one there), else the frame's picked one, else its own thin end."""
    reference = process.thin_reference
    base = reference[:3] if reference is not None else process.film_base or reading.thin
    ratio = reference[3:6] if reference is not None else _NEUTRAL
    alone = reference is None and process.film_base is None
    clear = float(np.asarray(base, dtype=np.float64) @ _LUMA)
    weight = thin_weight(clear - reading.mid_luma, clear - reading.dense_luma, THIN_NONE_ALONE if alone else THIN_NONE)
    weight *= _ramp(clear - reading.thin_luma, FLOOR_FULL, FLOOR_NONE)
    if weight <= 0.0:
        return None
    return (
        weight,
        float(process.thin_correction),
        *(float(v) for v in base),
        *(float(v) for v in ratio),
        clear - reading.mid_luma,
        float(process.thin_color),
    )


def lift_source(img: ImageBuffer, lift: tuple) -> ImageBuffer:
    """*img* with the toe of its negative densities expanded; film at the base or thinner stays."""
    src = np.ascontiguousarray(img, dtype=np.float32)
    out = np.empty_like(src)
    negpy_core.thin_lift(src, tuple(lift[2:5]), tuple(_LUMA.tolist()), _shape(lift), TOE_NOISE, out)
    return out


def _shape(lift: tuple) -> tuple[float, float, float, float, float]:
    """(gain, knee, color share, color scale at the base, at a dense tone) for negpy_core.thin_lift."""
    weight, warmth = lift[0], min(float(lift[9]), 1.0)
    dense_scale = CHROMA_SCALE + (DENSE_CHROMA_SCALE - CHROMA_SCALE) * warmth
    return (toe_gain(lift), TOE_KNEE, CHROMA_SHARE, 1.0 - (1.0 - CHROMA_SCALE) * weight, 1.0 - (1.0 - dense_scale) * weight)


def toe_gain(lift: tuple) -> float:
    return TOE_GAIN * lift[1] * lift[0]


def lift_density(density: float, lift: tuple) -> float:
    """A luma density above the base as the lifted source holds it."""
    if density <= 0.0:
        return density
    t = float(np.exp(-density / TOE_KNEE))
    u = float(np.exp(-density / TOE_NOISE))
    m1, m2 = 1.0 / (1.0 / TOE_KNEE + 1.0 / TOE_NOISE), 1.0 / (1.0 / TOE_KNEE + 2.0 / TOE_NOISE)
    area = TOE_KNEE * (1.0 - t) + m2 * (1.0 - t * u * u) - 2.0 * m1 * (1.0 - t * u)
    return density + toe_gain(lift) * area


def unlift_density(density: float, lift: tuple) -> float:
    """The scan's luma density above the base for a density read off the lifted source."""
    if density <= 0.0:
        return density
    lo, hi = 0.0, density
    for _ in range(40):
        mid = (lo + hi) / 2.0
        if lift_density(mid, lift) < density:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def scan_readout(process: ProcessConfig, readout: tuple, base: Optional[tuple]) -> tuple:
    """density_above_base's (Dmin, Dmed, Dmax), read on the lifted source above *base*, in the scan's own densities.
    The lift is anchored at its own base, and the ends of a roll's luma average hold no lift."""
    lift, shift = process.thin_lift, 0.0
    if lift is None:
        return readout
    if base is not None:
        unmix = effective_crosstalk_matrix(process, process.process_mode)
        read, anchor = (np.array(_unmixed_logs(np.asarray(b, dtype=np.float64), unmix)) for b in (base, lift[2:5]))
        shift = float((read - anchor) @ _LUMA)
    dmin, dmed, dmax = (shift + unlift_density(float(v) - shift, lift) for v in readout)
    if process.use_luma_average and process.is_locked_initialized:
        return float(readout[0]), dmed, float(readout[2])
    return dmin, dmed, dmax


def _film_density(process: ProcessConfig, lift: tuple, logs: Sequence[float]) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """(density above the base, base, unmix) of *logs*, one color in the bounds' unmixed log space."""
    raw = np.asarray(logs, dtype=np.float64)
    unmix = effective_crosstalk_matrix(process, process.process_mode)
    if unmix is not None:
        matrix = np.asarray(unmix, dtype=np.float64)
        raw = np.linalg.solve(matrix[:, :3], raw - matrix[:, 3] if matrix.shape[1] == 4 else raw)
    base = np.asarray(lift[2:5], dtype=np.float64)
    return base - raw, base, unmix


def _unmixed_logs(raw: np.ndarray, unmix: Optional[np.ndarray]) -> tuple[float, float, float]:
    r, g, b = unmix_log_image(raw.astype(np.float32).reshape(1, 1, 3), unmix).reshape(3).tolist()
    return r, g, b


def lifted_logs(process: ProcessConfig, logs: tuple) -> tuple:
    """*logs*, one color of the scan in the bounds' unmixed log space, as the lifted source holds it."""
    if process.thin_lift is None:
        return logs
    density, base, unmix = _film_density(process, process.thin_lift, logs)
    pixel = (10.0 ** (base - density)).astype(np.float32).reshape(1, 1, 3)
    return _unmixed_logs(np.log10(lift_source(pixel, process.thin_lift).reshape(3).astype(np.float64)), unmix)


def scan_logs(process: ProcessConfig, logs: tuple) -> tuple:
    """The inverse of lifted_logs: a color read off the lifted source, in the scan's own densities."""
    lift = process.thin_lift
    if lift is None:
        return logs
    raised, base, unmix = _film_density(process, lift, logs)
    middle = float(raised @ _LUMA)
    luma = unlift_density(middle, lift)
    density = luma + (raised - middle) / _color_scale(luma, lift)
    return _unmixed_logs(base - density, unmix)


def _color_scale(luma: float, lift: tuple) -> float:
    """What negpy_core.thin_lift scales the color differences of a scan's luma density above the base by."""
    gain, knee, share, scale, dense_scale = _shape(lift)
    t = float(np.exp(-max(luma, 0.0) / knee))
    slope = t * (1.0 - float(np.exp(-max(luma, 0.0) / TOE_NOISE))) ** 2
    return (1.0 + share * gain * slope) * (dense_scale + (scale - dense_scale) * t)


def lift_token(process: ProcessConfig) -> str:
    """Source-hash part for the lift the source holds."""
    if process.thin_lift is None:
        return ""
    return "|thin" + hashlib.md5(repr(process.thin_lift).encode()).hexdigest()[:12]


def thin_black(process: ProcessConfig, bounds: LogNegativeBounds, unmix: Optional[np.ndarray]) -> Optional[ThinPrint]:
    """The film base and frame middle in *bounds*' normalized luma for per_channel_curve_params, or None on a
    frame with no lift. *bounds* are the ones before the White/Black Point trims, so those still act.
    A picked Dmin is the base."""
    lift = process.thin_lift
    if lift is None or lift[0] <= 0.0:
        return None
    base = unmix_log_image(np.array(lift[2:5], dtype=np.float32).reshape(1, 1, 3), unmix).reshape(3).astype(np.float64)
    floors = np.asarray(bounds.floors, dtype=np.float64)
    span = float((np.asarray(bounds.ceils, dtype=np.float64) - floors) @ _LUMA)
    if span <= 1e-6:
        return None
    black = float((base - floors) @ _LUMA) / span
    middle = black - lift_density(lift[8], lift) / span
    return ThinPrint(lift[0], 1.0 if process.manual_dmin is not None else black, middle)


def roll_ratio(process: ProcessConfig) -> Optional[tuple[float, np.ndarray]]:
    """(weight, channel range ratio after the crosstalk unmix) for thin_color_bounds, or None."""
    lift = process.thin_lift
    if lift is None or tuple(lift[5:8]) == _NEUTRAL:
        return None
    ratio = np.asarray(lift[5:8], dtype=np.float64)
    unmix = effective_crosstalk_matrix(process, process.process_mode)
    return lift[0], ratio if unmix is None else np.asarray(unmix, dtype=np.float64)[:, :3] @ ratio


def clamps_spans(process: ProcessConfig) -> bool:
    """Whether a frame with no roll ratio takes clamped_ratio in its place."""
    lift = process.thin_lift
    return lift is not None and tuple(lift[5:8]) == _NEUTRAL


def clamped_ratio(bounds: LogNegativeBounds) -> np.ndarray:
    """*bounds*' channel ranges with red and blue held within SPAN_CLAMP of green's, for thin_color_bounds."""
    span = np.asarray(bounds.ceils, dtype=np.float64) - np.asarray(bounds.floors, dtype=np.float64)
    return np.clip(span, SPAN_CLAMP[0] * span[1], SPAN_CLAMP[1] * span[1])


def shadow_chroma(process: ProcessConfig) -> float:
    """The weight of the Lab stage's shadow color steps, 0 for none."""
    lift = process.thin_lift
    return lift[0] if lift is not None else 0.0
