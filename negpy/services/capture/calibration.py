"""Per-channel ETTR exposure calibration for RGB narrowband scanning on a linear model: Signal_c = k_c · Level_c · t.

k_c (a mixing matrix M for a single capture) is measured, never assumed. The shared shutter puts the dimmest channel near
PWM_MAX_SAFE. The injected demosaic scales by the camera's white level, never per frame."""

from __future__ import annotations

from negpy.kernel.system.i18n import tr
import math
import re
import statistics
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Optional, Sequence

import negpy_core
import numpy as np

from negpy.features.process.sensor import build_sensor_matrix
from negpy.infrastructure.capture.base import CAPTURE_ORDER, Camera, LightSource
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

# The decode normalises the camera's calibrated linearity limit to full 16-bit, so the
# *demosaiced* ceiling is camera-independent (65535) while still landing on the real
# limit, not the format's generic ADC max. This holds only because `linear_demosaic`
# pins adjust_maximum_thr=0.0 and passes user_sat from the body's own calibration table
# (see `_linearity_limit`/`_user_sat`) instead of the frame's own brightest pixel or
# LibRaw's generic white_level. Because this ceiling is itself linearity-anchored, a
# check against it feeds MAX_LINEARITY_FRACTION, not MAX_CLIP_FRACTION — the raw Bayer
# plane's shape-based plateau check is what owns that stricter budget (both live in
# raw_channel_clip_fraction, kept separate on purpose).
CLIP_CEILING = 65535
# A demosaiced pixel this close to the ceiling counts as clipped. The margin absorbs
# demosaic interpolation and read noise just below saturation.
SATURATION_VALUE = int(CLIP_CEILING * 0.998)  # ≈ 65404
PWM_MIN = 40
PWM_MAX = 255
# A single-capture solve puts its two lower levels where the mixing sends them, often under
# PWM_MIN. Below 10, one count moves the exposure by more than the verify tolerance.
PWM_MIN_SINGLE = 10
# Aim the dimmest channel here, not at 255: this is the phase-4 trim's headroom, not an
# LED limit. The LEDs are gently concave, so `k` measured at the probe level over-states
# the light at the solved level and the first shot lands slightly under target. The trim
# raises the level to correct that, which needs room above. 250 is the lowest ceiling
# that still buys a full shutter step; above it nothing more is gained.
PWM_MAX_SAFE = 250
TARGET_FRACTION = 0.9  # expose the film base to 90 % of the usable range
MIN_SIGNAL = 10.0  # counts; below this the channel read no real signal
# A probe's own channel must reach this for its neighboring channels, a few percent of it, to
# stand clear of the black level.
MIN_PROFILE_SIGNAL = 0.05 * CLIP_CEILING
# The sensor measurement shoots a probe again when its own channel reads under LOW of the
# target, aiming at AIM: clear of the clip check, which a second probe at the target would trip.
_SENSOR_PROBE_LOW = 0.4
_SENSOR_PROBE_AIM = 0.7
# ETTR meters p99.9, so the base can read on-target while a sliver clips. The base is the
# whitepoint (blackpoint after inversion) and must stay just below clipping. This budgets
# genuine, physically-lost data — the shape-based plateau detector, which finds the true
# saturation pile from the data itself. See MAX_LINEARITY_FRACTION for the separate,
# looser budget a body's (often conservative) calibrated linearity limit is held to.
MAX_CLIP_FRACTION = 0.002
# A calibrated linearity limit (camera_white_level_per_channel) is often conservative: a
# body can keep responding, usefully if non-linearly, well above it before it actually
# saturates. Photosites past the limit are not lost data the way a plateau is, so this
# budget is an order of magnitude looser than MAX_CLIP_FRACTION — wide enough to absorb a
# clean channel's ordinary tail into that non-linear-but-still-usable region, tight enough
# that a channel genuinely run too far into it still aborts rather than trusting a `k`
# measurement taken off a non-linear response.
MAX_LINEARITY_FRACTION = 0.02
# A channel this far under target is under-exposed from any cause: a maxed LED at the
# slowest shutter, or a clip guard that pulled the LED down hard. Aborts the run as
# "under". A smaller undershoot still counts as on-target.
MAX_TARGET_UNDER_FRACTION = 0.2
# Probe budget = the whole reachable range, so the loop can only end by resolving, never
# by exhaustion. Exhaustion would mislabel a blinding over-exposure as "no signal". Worst
# case is ~9 shutter halvings + 3 LED halvings + the final measurement.
_MAX_PROBE_STEPS = 14
_MAX_SINGLE_TRIMS = 2  # matrix trims in a single-capture verify, before and after the clip guard
_MAX_CLIP_GUARD_STEPS = 12  # LED-down steps (PWM_MAX→PWM_MIN at 0.85×) — keeps captures hard-bounded

# Shutter ladder, fastest first (third-stops). Reaches 2 s so a closed-down aperture can
# still hit target on the dim channel; dark current at ISO 100 is negligible there.
# Nothing faster than 1/250 s: PWM-LED banding. The body's own ladder wins when live view
# has published it.
SHUTTER_CANDIDATES: tuple[str, ...] = (
    "1/250",
    "1/200",
    "1/160",
    "1/125",
    "1/100",
    "1/80",
    "1/60",
    "1/50",
    "1/40",
    "1/30",
    "1/25",
    "1/20",
    "1/15",
    "1/13",
    "1/10",
    "1/8",
    "1/6",
    "1/5",
    "1/4",
    "1/3",
    "0.4",
    "1/2",
    "0.6",
    "0.8",
    "1",
    "1.3",
    "1.6",
    "2",
)

# Fixed start point (Phase 1): a neutral reference the calibration always starts from,
# normalized to the live ISO/aperture. Rig-measured on a Portra 400 clear base at
# ISO 100 / f8 and rounded for the UI. The exact values matter little, since the probe
# only measures `k` from here and the phase-4 trim absorbs the rest. What matters is that
# the start sits close to where the solve lands, so the LEDs' concavity cancels instead of
# biasing the solve. Never a previous preset: a bad ROI must not poison the next run.
REFERENCE_ISO = 100.0
REFERENCE_APERTURE = 8.0
# 0.4 s in SHUTTER_CANDIDATES' vocabulary. Bodies name this speed differently (the a7C II
# publishes "4/10"), and normalize_start_point re-snaps onto the body's own ladder.
REFERENCE_SHUTTER = "0.4"
REFERENCE_LEVELS = (210, 95, 80)  # (R, G, B); R needs the most drive (665 nm, low sensor QE)

DemosaicFn = Callable[[str], np.ndarray]  # path -> HxWx3 linear array (0..CLIP_CEILING)
ProgressCb = Callable[[float, str], None]


def shutter_seconds(label: str) -> float:
    """Parse a shutter label ('1/100', '0.4', '1') into its *nominal* seconds.

    This is the label read literally — the value to sort, snap and filter by, since the ladder is
    monotonic whether or not the labels are rounded. It is NOT the exposure time: anywhere the
    number is multiplied into the physics (k, the level solve, shutter_at_least's ≥-comparison)
    must use `true_seconds` instead.
    """
    # Nikon publishes decimal seconds with the unit attached ("0.4000s"). Without this a
    # D600's whole ladder parses as junk and the fallback writes a Sony-spelled "0.4" the
    # camera ignores (issue #768).
    label = re.sub(r"(?i)\s*(?:sec(?:onds?)?|s)$", "", label.strip()).strip()
    if "/" in label:
        num, den = label.split("/", 1)
        denominator = float(den)
        if denominator == 0:
            # Some bodies publish a bulb-like label with a zero denominator. Raise
            # ValueError, not ZeroDivisionError, so _available_shutters drops the label
            # instead of crashing the run.
            raise ValueError(tr("invalid shutter label {value!r}: zero denominator", value=label))
        return float(num) / denominator
    return float(label)


# Marked speeds, in seconds: what a camera's own display shows on a third- or half-stop ladder.
_THIRD_STOP_SPEEDS = (
    tuple(1 / d for d in (8000, 6400, 5000, 4000, 3200, 2500, 2000, 1600, 1250, 1000, 800, 640, 500, 400, 320, 250, 200, 160))
    + tuple(1 / d for d in (125, 100, 80, 60, 50, 40, 30, 25, 20, 15, 13, 10, 8, 6, 5, 4))
    + (
        0.3,
        0.4,
        0.5,
        0.6,
        0.8,
        1,
        1.3,
        1.6,
        2,
        2.5,
        3.2,
        4,
        5,
        6,
        8,
        10,
        13,
        15,
        20,
        25,
        30,
    )
)
_HALF_STOP_SPEEDS = tuple(
    1 / d for d in (8000, 6000, 4000, 3000, 2000, 1500, 1000, 750, 500, 350, 250, 180, 125, 90, 60, 45, 30, 20, 15, 10, 8, 6, 4)
) + (0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4, 6, 8, 10, 15, 20, 30)
# A body that publishes decimal seconds rounds them to four places (Nikon: "0.0333s" for 1/30).
_DECIMAL_SLACK_S = 0.00005


def _marked_speeds(ladder: Sequence[str]) -> tuple[tuple[float, ...], ...]:
    """The marked speeds to snap to, most likely first. Four-place decimals cannot tell 1/800
    from 1/750, so the body's own step decides; an unknown spacing tries third stops first."""
    rungs = sorted(set(shutter_seconds(label) for label in usable_ladder(tuple(ladder))))
    if len(rungs) >= 3:
        step = statistics.median(math.log2(b / a) for a, b in zip(rungs, rungs[1:]))
        if abs(step - 1 / 3) < 0.08:
            return (_THIRD_STOP_SPEEDS,)
        if abs(step - 1 / 2) < 0.08:
            return (_HALF_STOP_SPEEDS,)
    return (_THIRD_STOP_SPEEDS, _HALF_STOP_SPEEDS)


def shutter_display(label: str, ladder: Sequence[str] = ()) -> str:
    """A shutter label as a camera shows it: '1/30' below 0.3 s, '0.4"' and '2"' from there up.
    A '1/N' label stays as published. `ladder` is the body's list of labels, which tells a
    third-stop body from a half-stop one.

    Display only: the camera's own label is the value a write sends. A label that does not parse
    (Bulb, Time) is returned as it is."""
    return _display(label, _marked_speeds(ladder))


def shutter_displays(ladder: Sequence[str]) -> list[str]:
    """`shutter_display` of every label in the body's ladder."""
    speeds = _marked_speeds(ladder)
    return [_display(label, speeds) for label in ladder]


def _display(label: str, marked_speeds: tuple[tuple[float, ...], ...]) -> str:
    if re.fullmatch(r"\s*1/\d+\s*", label):
        return label.strip()  # already as the camera marks it: a body may show 1/2 where another shows 0.5"
    try:
        seconds = shutter_seconds(label)
    except (TypeError, ValueError):
        return label
    if seconds <= 0:
        return label
    for speeds in marked_speeds:
        marked = min(speeds, key=lambda m: abs(m - seconds))
        if abs(marked - seconds) <= _DECIMAL_SLACK_S + 0.02 * marked:
            seconds = marked
            break
    if seconds < 0.29:
        return f"1/{round(1 / seconds)}"
    return f'{round(seconds, 1):g}"'


def usable_ladder(candidates: tuple[str, ...]) -> tuple[str, ...]:
    """The parseable, ascending subset of a body's shutter labels; empty if none are usable.

    A body's ladder is untrusted input — the a7 IV publishes a bulb-like "1/0", others publish
    "Bulb" or "" — and one such label used to kill calibration before it started (#478). The UI
    filters them out before handing the ladder over, but every function below indexes and parses
    this tuple, so it is cleaned once here as well: a second caller passing a raw ladder must not
    reopen that bug.
    """
    parsed: dict[str, float] = {}
    for label in candidates:
        try:
            seconds = shutter_seconds(label)
        except (TypeError, ValueError):
            continue  # bulb-like or non-numeric — not an exposure this solver can reason about
        if seconds > 0:
            parsed[label] = seconds
    return tuple(sorted(parsed, key=parsed.__getitem__))


@lru_cache(maxsize=8)
def _ladder_stops(candidates: tuple[str, ...]) -> float:
    """The ladder's spacing in stops, measured from the body's own labels — never assumed.

    Bodies step the shutter in thirds (the common default) or halves, and which one it is decides
    what a rounded label actually means. Reading it off the ladder keeps `true_seconds` camera-
    agnostic. Labels are individually rounded by up to ~7 %, so the *median* neighbour ratio is
    taken — it ignores that jitter. Falls back to thirds when the ladder is too short to read.
    """
    secs = [shutter_seconds(c) for c in usable_ladder(candidates)]  # ascending, unparseables dropped
    ratios = [b / a for a, b in zip(secs, secs[1:]) if b > a]
    if len(ratios) < 3:
        return 1.0 / 3.0
    step = np.log2(float(np.median(ratios)))
    return min((1.0 / 3.0, 1.0 / 2.0), key=lambda s: abs(s - step))


def true_seconds(label: str, candidates: tuple[str, ...] = SHUTTER_CANDIDATES) -> float:
    """The label's TRUE exposure time, undoing the display rounding.

    Shutter labels are rounded names for a geometric ladder, not exact times: on a third-stop
    ladder "1/6" means 2^(-8/3) = 0.157 s (the fraction says 0.167) and "1/3" means 0.315 s (the
    fraction says 0.333) — up to 6.7 % off. The solver multiplies `k` by this number, so the
    rounding lands straight in the exposure: a rig run that probed at "0.4" (0.8 % off) and solved
    at "1/3" (5.8 % off) came out ~4 % under target with the LED already at the 255 clamp.

    Only the physics needs this. Ordering/snapping keep using the nominal `shutter_seconds`.
    """
    nominal = shutter_seconds(label)
    if nominal <= 0:
        return nominal
    stops = _ladder_stops(tuple(candidates) or SHUTTER_CANDIDATES)
    exact = float(2.0 ** (round(np.log2(nominal) / stops) * stops))
    # Only correct what is plausibly the same rung. A label rounds by ≲7 %; a wider gap
    # means the value is not on this ladder, and then the label is the better guess. Never
    # invent a correction larger than the rounding it undoes.
    return exact if abs(exact / nominal - 1.0) <= 0.08 else nominal


def aperture_fnumber(label: str) -> Optional[float]:
    """Parse an aperture label ('f/8', 'F8', '8', 'f/5.6') into an f-number, or None.

    None when the lens has no electronic aperture (manual enlarging glass) — the caller then
    skips the aperture term of the start-point normalization and lets the probe adjust."""
    if not label:
        return None
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(label))
    if not m:
        return None
    try:
        f = float(m.group(1))
    except ValueError:
        return None
    return f if f > 0 else None


def normalize_start_point(
    iso: str,
    aperture: str,
    *,
    levels: tuple[int, int, int] = REFERENCE_LEVELS,
    shutter: str = REFERENCE_SHUTTER,
    candidates: tuple[str, ...] = SHUTTER_CANDIDATES,
) -> tuple[tuple[int, int, int], str]:
    """Scale the fixed reference start point to the live ISO/aperture (Phase 1, no capture).

    Exposure ∝ ISO · t / f², so to keep the same sensor exposure the shutter scales by
    (ISO_ref/ISO)·(f/f_ref)². Levels stay fixed (same Scanlight for everyone); only the shutter
    moves (the camera-side difference). ISO or aperture unreadable → that term is skipped and the
    probe absorbs the rest. Returns (levels, shutter snapped to the ladder)."""
    t = shutter_seconds(shutter)
    try:
        iso_now = float(re.sub(r"[^0-9.]", "", str(iso)) or REFERENCE_ISO)
    except ValueError:
        iso_now = REFERENCE_ISO
    if iso_now > 0:
        t *= REFERENCE_ISO / iso_now
    f_now = aperture_fnumber(aperture)
    if f_now is not None:
        t *= (f_now / REFERENCE_APERTURE) ** 2
    # Snap the raw seconds value onto the ladder. No label round-trip: that mislabels 0.8 s
    # as "1/1". Clean the body's ladder on the way in, like calibrate() does, so a bulb-like
    # "1/0" degrades to a dropped entry instead of a ValueError (#478).
    return levels, _nearest_by_seconds(t, usable_ladder(tuple(candidates)) or SHUTTER_CANDIDATES)


def _nearest_by_seconds(seconds: float, candidates: tuple[str, ...]) -> str:
    """The candidate closest to a raw seconds value (no shutter-label round-trip)."""
    ladder = candidates or SHUTTER_CANDIDATES
    return min(ladder, key=lambda c: abs(shutter_seconds(c) - seconds))


@dataclass(frozen=True)
class Roi:
    """Base-region crop in fractions of the frame (0..1), resolution-independent."""

    x: float
    y: float
    w: float
    h: float

    def pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        x0 = int(round(self.x * width))
        y0 = int(round(self.y * height))
        x1 = int(round((self.x + self.w) * width))
        y1 = int(round((self.y + self.h) * height))
        x0, x1 = sorted((max(0, min(x0, width)), max(0, min(x1, width))))
        y0, y1 = sorted((max(0, min(y0, height)), max(0, min(y1, height))))
        if x1 <= x0:
            x1 = min(width, x0 + 1)
        if y1 <= y0:
            y1 = min(height, y0 + 1)
        return x0, y0, x1, y1


class CalibrationExposureError(RuntimeError):
    """The exposure target is unreachable at the hardware limits, so no preset is worth saving:
    "over" (even the fastest shutter with the LEDs at minimum still clips) or "under" (even the
    slowest shutter with the LEDs at maximum stays materially below target). Raised as early as the
    probe can prove it — over during the probe itself, under from plain arithmetic the moment a
    channel's k is known — so a doomed run costs a few captures, not a full solve. The UI turns
    `status` into the aperture advice ("over" → stop down, "under" → open up)."""

    def __init__(self, status: str, channel: str) -> None:
        super().__init__(f"{channel} channel {status}-exposed even at the hardware limits")
        self.status = status
        self.channel = channel


@dataclass(frozen=True)
class ChannelCalibration:
    channel: str  # "R" / "G" / "B"
    level: int  # solved LED level 0-255
    shutter: str  # solved camera shutter label (shared across channels)
    signal: float  # measured base p99.9 at the solved settings
    target: int  # target signal
    clip_fraction: float = 0.0  # fraction of base pixels genuinely lost to the plateau (ETTR keeps this ~0)
    linearity_fraction: float = 0.0  # fraction past the (often conservative) calibrated linearity limit


@dataclass(frozen=True)
class CalibrationResult:
    """A successful calibration — every channel on target (anything else raises instead)."""

    channels: dict[str, ChannelCalibration]
    spread_stops: float = 0.0  # measured k spread in stops (confirms the shared-shutter assumption)
    single_capture: bool = False  # the levels are for R, G and B lit together in one exposure
    # Sensor unmix from a single-capture or sensor-measuring run (9 floats, row-major); None when
    # the shots could not give one.
    sensor_matrix: Optional[tuple[float, ...]] = None

    @property
    def levels(self) -> tuple[int, int, int]:
        return (self.channels["R"].level, self.channels["G"].level, self.channels["B"].level)

    @property
    def shutters(self) -> tuple[str, str, str]:
        return (self.channels["R"].shutter, self.channels["G"].shutter, self.channels["B"].shutter)


def target_signal(target_fraction: float = TARGET_FRACTION) -> int:
    """ETTR target in counts. black = 0 (rawpy already removed the sensor bias)."""
    return int(round(target_fraction * CLIP_CEILING))


def meter_base(plane: np.ndarray, roi: Roi) -> float:
    """p99.9 of the ROI on one demosaiced channel plane (black already 0 after rawpy)."""
    h, w = plane.shape[:2]
    x0, y0, x1, y1 = roi.pixels(w, h)
    patch = plane[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    return negpy_core.patch_level_stats(np.ascontiguousarray(patch), 0.0, 99.9)[1]


def clip_fraction(plane: np.ndarray, roi: Roi, saturation: float = SATURATION_VALUE) -> float:
    """Fraction of ROI pixels at/above saturation on one demosaiced channel plane.

    ETTR meters p99.9, which ignores the top 0.1 % by design — so a base can read on-target while
    a sliver saturates. The clear base is the whitepoint (blackpoint after inversion), so it must
    stay just *below* clipping; this metric catches what p99.9 hides."""
    h, w = plane.shape[:2]
    x0, y0, x1, y1 = roi.pixels(w, h)
    patch = plane[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    return negpy_core.patch_level_stats(np.ascontiguousarray(patch), float(saturation), 50.0)[0]


def nearest_shutter(label: str, candidates: tuple[str, ...]) -> str:
    """The candidate closest (in seconds) to `label`, snapping onto the camera's own ladder."""
    if not candidates or label in candidates:
        return label
    target = shutter_seconds(label)
    return min(candidates, key=lambda c: abs(shutter_seconds(c) - target))


def scan_ladder(labels) -> tuple[str, ...]:
    """A body's shutter labels as the ladder a run solves on: parseable, fastest first, inside the built-in span. The slow
    end keeps the under-exposure cure reachable for a closed-down aperture; the fast end keeps the PWM-lit LED out of
    banding (a short exposure integrates too few pulses)."""
    floor, ceiling = shutter_seconds(SHUTTER_CANDIDATES[0]), shutter_seconds(SHUTTER_CANDIDATES[-1])
    return tuple(label for label in usable_ladder(tuple(str(v).strip() for v in labels)) if floor <= shutter_seconds(label) <= ceiling)


def shutter_at_least(seconds: float, candidates: tuple[str, ...] = SHUTTER_CANDIDATES) -> str:
    """The fastest candidate whose exposure time is ≥ `seconds` (candidates are fastest-first).

    This is the shared-shutter pick: as fast as possible while the dimmest channel still reaches
    target within the LED range. Falls back to the slowest candidate if none is slow enough.

    Compares TRUE exposure, not the label: "≥ seconds" is a claim about light. A body's "1/3"
    reads as 0.333 s but exposes 0.315 s, so trusting the label picks a rung that is really too
    fast, and the channel then cannot reach target however far the LED is pushed."""
    for c in candidates:
        if true_seconds(c, candidates) >= seconds:
            return c
    return candidates[-1]


def correct_led_level(current_level: int, signal: float, target: int) -> int:
    """One proportional LED trim toward target (shutter held)."""
    if signal < MIN_SIGNAL:
        return PWM_MAX
    corrected = round(current_level * (float(target) / float(signal)))
    return int(np.clip(corrected, PWM_MIN, PWM_MAX))


class CalibrationService:
    """Solves ETTR exposures: measure per-channel response, solve analytically, verify."""

    def __init__(
        self,
        light: LightSource,
        camera: Camera,
        demosaic: DemosaicFn,
        *,
        source_clip: Optional[Callable[[str, int, Roi], tuple[float, float]]] = None,
        sleep: Callable[[float], None] = time.sleep,
        settle_s: float = 0.4,
        shot_delay_s: float = 0.0,
    ) -> None:
        self._light = light
        self._camera = camera
        self._demosaic = demosaic
        # (path, channel_index, roi) -> raw-Bayer (linearity_fraction, plateau_fraction).
        # None = the rawpy default; tests inject a stub so the hardware-free path never
        # touches rawpy.
        self._source_clip = source_clip
        self._sleep = sleep
        self._settle_s = settle_s
        self._shot_delay_s = shot_delay_s  # Channel Delay: some bodies drop a shutter write right after a shot
        self._shot_taken = False

    def calibrate(
        self,
        roi: Roi,
        scratch_path: str,
        *,
        start_levels: tuple[int, int, int] = REFERENCE_LEVELS,
        start_shutter: str = REFERENCE_SHUTTER,
        target_fraction: float = TARGET_FRACTION,
        candidates: tuple[str, ...] = SHUTTER_CANDIDATES,
        progress: Optional[ProgressCb] = None,
        cancel=None,
        single_capture: bool = False,
        measure_sensor: bool = False,
    ) -> CalibrationResult:
        """`measure_sensor` (a triplet run) also reads every sensor channel in each LED's last shot, near target,
        for a sensor unmix: a Blend exposure lights all three LEDs into one file."""
        candidates, start_shutter, _report, _check_cancel = _run_setup(candidates, start_shutter, progress, cancel)
        T = target_signal(target_fraction)
        last_means: dict[int, np.ndarray] = {}

        def _shoot(i: int, ch, level: int, shutter: str) -> tuple[float, float, float]:
            """Light channel `ch` at `level`, capture at `shutter`, meter → (base p99.9,
            linearity_clip, plateau_clip). The demosaiced check joins the linearity budget: its
            ceiling is itself scaled from the calibrated linearity limit via user_sat."""
            if measure_sensor:
                signals, linearity, plateau, last_means[i] = self._meter_rgb(ch.rgb(level), shutter, roi, scratch_path, clip_channels=(i,))
                return float(signals[i]), float(linearity[i]), float(plateau[i])
            self._light.set_color(*ch.rgb(level))
            self._sleep(self._settle_s)
            img, written = self._capture(scratch_path, shutter=shutter)
            source_linearity, source_plateau = self._source_clip_fraction(written, i, roi)
            linearity_clip = max(clip_fraction(img[..., i], roi), source_linearity)
            return meter_base(img[..., i], roi), linearity_clip, source_plateau

        try:
            if single_capture:
                return self._calibrate_single(roi, scratch_path, start_levels, start_shutter, T, candidates, _report, _check_cancel)

            # --- Phase 2: measure the response k per channel (adaptive probe) ------------------
            k: dict[str, float] = {}
            for i, ch in enumerate(CAPTURE_ORDER):
                _check_cancel()
                _report(0.1 + 0.2 * i, tr("Probing {letter}…", letter=ch.letter))
                k[ch.letter] = self._measure_response(i, ch, start_levels[i], start_shutter, candidates, _shoot)
                # Reachability, settled at the probe: the most light this channel can get is
                # k * PWM_MAX * slowest shutter. If that stays under target the verify would
                # end "under" after a full solve, so fail fast here. No extra capture.
                if k[ch.letter] * PWM_MAX * true_seconds(candidates[-1], candidates) < (1.0 - MAX_TARGET_UNDER_FRACTION) * T:
                    raise CalibrationExposureError("under", ch.letter)

            spread = _spread_stops(k)
            logger.info("calibration response: kR=%.1f kG=%.1f kB=%.1f (spread %.2f stops)", k["R"], k["G"], k["B"], spread)

            # --- Phase 3: solve the shared shutter + per-channel levels analytically -----------
            _report(0.7, tr("Solving…"))
            shutter, levels = _solve_shared(k, T, candidates)

            # --- Phase 4: verify + one trim + clip guard --------------------------------------
            channels: dict[str, ChannelCalibration] = {}
            for i, ch in enumerate(CAPTURE_ORDER):
                _check_cancel()
                _report(0.75 + 0.08 * i, tr("Setting {letter}…", letter=ch.letter))
                channels[ch.letter] = self._verify_channel(i, ch, levels[ch.letter], shutter, T, _shoot)

            _report(1.0, tr("Calibration done"))
            sensor = _sensor_matrix(np.column_stack([last_means[i] for i in range(3)])) if measure_sensor else None
            return CalibrationResult(channels=channels, spread_stops=spread, sensor_matrix=sensor)
        finally:
            try:
                self._light.off()
            except Exception:
                logger.exception("failed to turn the Scanlight off after calibration")

    def _calibrate_single(self, roi, scratch_path, start_levels, start_shutter, T, candidates, report, check_cancel) -> CalibrationResult:
        """The single-capture run: probe each LED alone for its column of the mixing matrix,
        solve the three levels together, then verify with all three lit."""
        m = np.zeros((3, 3))
        mean_response = np.zeros((3, 3))
        for i, ch in enumerate(CAPTURE_ORDER):
            check_cancel()
            report(0.1 + 0.2 * i, tr("Probing {letter}…", letter=ch.letter))
            signals, means, level, shutter = self._probe_led(i, ch, start_levels[i], start_shutter, candidates, roi, scratch_path)
            m[:, i] = signals / (level * true_seconds(shutter, candidates))
            mean_response[:, i] = means

        k = {ch.letter: float(m[i, i]) for i, ch in enumerate(CAPTURE_ORDER)}
        spread = _spread_stops(k)
        logger.info("single-capture response matrix (rows = sensor R/G/B, columns = LED R/G/B): %s", np.round(m, 2).tolist())

        report(0.7, tr("Solving…"))
        shutter, levels = _solve_single(m, T, candidates)

        check_cancel()
        report(0.8, tr("Setting exposure…"))
        channels = self._verify_single(levels, shutter, T, m, candidates, roi, scratch_path, check_cancel)

        report(1.0, tr("Calibration done"))
        return CalibrationResult(channels=channels, spread_stops=spread, single_capture=True, sensor_matrix=_sensor_matrix(mean_response))

    def _probe_led(self, i, ch, level, shutter, candidates, roi, scratch_path):
        """Bring LED `ch` alone into the measurable range → (base p99.9, ROI mean), each one
        value per sensor channel, and the level and shutter of that shot."""
        shot: list = []

        def _shoot(i: int, ch, level: int, shutter: str) -> tuple[float, float, float]:
            signals, linearity, plateau, means = self._meter_rgb(ch.rgb(level), shutter, roi, scratch_path, clip_channels=(i,))
            shot[:] = (signals, means, level, shutter)
            return float(signals[i]), float(linearity[i]), float(plateau[i])

        self._measure_response(i, ch, level, shutter, candidates, _shoot)
        return tuple(shot)

    def measure_sensor_response(
        self,
        roi: Roi,
        scratch_path: str,
        *,
        start_levels: tuple[int, int, int] = REFERENCE_LEVELS,
        start_shutter: str = REFERENCE_SHUTTER,
        candidates: tuple[str, ...] = SHUTTER_CANDIDATES,
        progress: Optional[ProgressCb] = None,
        cancel=None,
    ) -> np.ndarray:
        """The sensor's response to each LED alone: `out[c][j]` is sensor channel c's ROI mean under LED j. A dim probe is
        shot again nearer the target, so the neighboring channels clear the black level. Raises CalibrationExposureError("over")
        when minimum exposure still clips, RuntimeError when a probe stays under MIN_PROFILE_SIGNAL."""
        candidates, start_shutter, report, check_cancel = _run_setup(candidates, start_shutter, progress, cancel)
        T = target_signal(TARGET_FRACTION)
        response = np.zeros((3, 3))
        try:
            for i, ch in enumerate(CAPTURE_ORDER):
                check_cancel()
                report(i / 3.0, tr("Measuring {letter}…", letter=ch.letter))
                signals, means, level, shutter = self._probe_led(i, ch, start_levels[i], start_shutter, candidates, roi, scratch_path)
                if signals[i] < _SENSOR_PROBE_LOW * T:
                    check_cancel()
                    level, shutter = _raise_exposure(level, shutter, _SENSOR_PROBE_AIM * T / signals[i], candidates)
                    signals, means, level, shutter = self._probe_led(i, ch, level, shutter, candidates, roi, scratch_path)
                if means[i] < MIN_PROFILE_SIGNAL:
                    raise RuntimeError(
                        tr(
                            "The {value} light is too dim to measure even at maximum exposure. Open the aperture or raise the ISO.",
                            value=ch.letter,
                        )
                    )
                response[:, i] = means
            report(1.0, tr("Measured"))
            return response
        finally:
            try:
                self._light.off()
            except Exception:
                logger.exception("failed to turn the Scanlight off after the sensor measurement")

    def _meter_rgb(self, rgb, shutter: str, roi: Roi, scratch_path: str, clip_channels=(0, 1, 2)):
        """Light `rgb`, capture at `shutter`, meter every sensor channel → (base p99.9,
        linearity_clip, plateau_clip, ROI mean), each one value per channel. The raw-Bayer clip
        check reads the file once per channel, so it covers `clip_channels` only."""
        self._light.set_color(*rgb)
        self._sleep(self._settle_s)
        img, written = self._capture(scratch_path, shutter=shutter)
        signals = np.array([meter_base(img[..., c], roi) for c in range(3)])
        x0, y0, x1, y1 = roi.pixels(img.shape[1], img.shape[0])
        means = img[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)
        linearity, plateau = np.zeros(3), np.zeros(3)
        for c in clip_channels:
            source_linearity, plateau[c] = self._source_clip_fraction(written, c, roi)
            linearity[c] = max(clip_fraction(img[..., c], roi), source_linearity)
        return signals, linearity, plateau, means

    def _verify_single(self, levels, shutter, T, m, candidates, roi, scratch_path, check_cancel) -> dict[str, ChannelCalibration]:
        """Capture with all three LEDs at the solved levels, then alternate a clip guard (dims all three) and a trim through
        the mixing matrix until the shot is in budget and on target. The guard can dim a channel further than it needs while
        another still clips, so the trim raises a channel that clipped to its brightest reading without clipping. A trim can
        clip again, so the run keeps its best on-target shot, not its last."""
        levels = np.array(levels, dtype=float)
        secs = true_seconds(shutter, candidates)
        held = np.zeros(3, dtype=bool)
        clean = np.zeros(3)  # the brightest in-budget reading of each channel
        trims = 0

        def _shoot():
            check_cancel()
            return self._meter_rgb(tuple(int(v) for v in levels), shutter, roi, scratch_path)[:3]

        def _score(shot) -> float:
            """The reading of the shot's dimmest channel up to the target, or -1 if a channel is off target."""
            _, signals, *clips = shot
            on_target = all(_channel_status(signals[c], clips[0][c], clips[1][c], T) == "target" for c in range(3))
            return min(float(signals.min()), T) if on_target else -1.0

        measured, linearity, plateau = _shoot()
        best = (levels, measured, linearity, plateau)
        for _ in range(_MAX_CLIP_GUARD_STEPS + _MAX_SINGLE_TRIMS):
            over = (linearity > MAX_LINEARITY_FRACTION) | (plateau > MAX_CLIP_FRACTION)
            clean = np.where(over, np.minimum(clean, 0.95 * measured), np.maximum(clean, measured))
            if over.any():
                held |= over
                trimmed = np.maximum(PWM_MIN_SINGLE, np.round(levels * 0.85))
            elif trims < _MAX_SINGLE_TRIMS:
                trims += 1
                goal = np.where(held, np.minimum(clean, T), T)
                if not np.any(np.abs(measured - goal) > 0.05 * T):
                    break
                trimmed = np.clip(np.round(levels + np.linalg.solve(m, goal - measured) / secs), PWM_MIN_SINGLE, PWM_MAX)
            else:
                break
            if np.array_equal(trimmed, levels):
                break
            levels = trimmed
            measured, linearity, plateau = _shoot()
            shot = (levels, measured, linearity, plateau)
            if _score(shot) >= _score(best):
                best = shot
        levels, measured, linearity, plateau = best

        letters = [ch.letter for ch in CAPTURE_ORDER]
        statuses = [_channel_status(measured[c], linearity[c], plateau[c], T) for c in range(3)]
        logger.info(
            "calibrated single capture → levels %s, shutter %s (target %d, got %s, %s)",
            levels.astype(int).tolist(),
            shutter,
            T,
            np.round(measured).astype(int).tolist(),
            statuses,
        )
        # Over outranks under: a clipped base is lost data, and the advice for it comes first.
        for status in ("over", "under"):
            if status in statuses:
                raise CalibrationExposureError(status, letters[statuses.index(status)])
        return {
            letter: ChannelCalibration(
                channel=letter,
                level=int(levels[c]),
                shutter=shutter,
                signal=float(measured[c]),
                target=T,
                clip_fraction=float(plateau[c]),
                linearity_fraction=float(linearity[c]),
            )
            for c, letter in enumerate(letters)
        }

    def _measure_response(self, i, ch, start_level, start_shutter, candidates, shoot) -> float:
        """Bring a probe into the measurable range (not clipped, above noise), then return
        k = signal / (level · seconds). k is exposure-normalized, so a faster/slower probe gives the
        same k, just clean. Still clipped at minimum exposure → the aperture is provably too open
        and the run aborts as "over" (CalibrationExposureError); no signal at maximum exposure
        raises RuntimeError (that is a broken setup — lens cap, dead LED, ROI off the base)."""
        level, shutter = start_level, start_shutter
        for _ in range(_MAX_PROBE_STEPS):
            signal, linearity_clip, plateau_clip = shoot(i, ch, level, shutter)
            # Halve/double the exposure per step, moving the shutter first and dropping to the
            # LED only at the ladder end. A 1-stop step cannot jump the measurable window, so
            # it never overshoots from clipping to no-signal.
            if (
                linearity_clip > MAX_LINEARITY_FRACTION or plateau_clip > MAX_CLIP_FRACTION or signal >= SATURATION_VALUE
            ):  # too bright → halve exposure
                faster = _nearest_by_seconds(shutter_seconds(shutter) * 0.5, candidates)
                if shutter_seconds(faster) < shutter_seconds(shutter):
                    shutter = faster
                    continue
                if level > PWM_MIN:
                    level = max(PWM_MIN, level // 2)
                    continue
                # Minimum exposure still clips, so the aperture is too open and no solve can
                # change that. Abort at the probe and save no preset. The UI turns this into
                # the stop-down advice.
                raise CalibrationExposureError("over", ch.letter)
            if signal < MIN_SIGNAL:  # too dark → double exposure
                slower = _nearest_by_seconds(shutter_seconds(shutter) * 2.0, candidates)
                if shutter_seconds(slower) > shutter_seconds(shutter):
                    shutter = slower
                    continue
                if level < PWM_MAX:
                    level = PWM_MAX
                    continue
                break  # slowest shutter + max LED and still no signal — dead LED / ROI off the base
            # k is exposure-normalised, so divide by the TRUE exposure, not the rounded label.
            # Otherwise k inherits the label's error and the solver spends it elsewhere.
            return signal / (level * true_seconds(shutter, candidates))
        # Only "no signal even at maximum exposure" reaches here. Over-exposure returns above,
        # under-exposure is handled by the solver and _verify_channel.
        raise RuntimeError(
            tr(
                "calibration failed: no signal from the {value} channel even at maximum exposure (check the ROI is on the clear film base and the Scanlight is on)",
                value=ch.letter,
            )
        )

    def _verify_channel(self, i, ch, level, shutter, T, shoot) -> ChannelCalibration:
        """Capture at the solved settings, one proportional trim, then a clip guard. Returns the
        channel calibration with a graceful status (never raises on a physical limit)."""
        tol = 0.05 * T

        def _in_budget(linearity_clip: float, plateau_clip: float) -> bool:
            return linearity_clip <= MAX_LINEARITY_FRACTION and plateau_clip <= MAX_CLIP_FRACTION

        measured, linearity_clip, plateau_clip = shoot(i, ch, level, shutter)
        if _in_budget(linearity_clip, plateau_clip) and abs(measured - T) > tol:
            level = correct_led_level(level, measured, T)
            measured, linearity_clip, plateau_clip = shoot(i, ch, level, shutter)
        # Clip guard: pull the LED down until the base sits below both budgets. p99.9 can read
        # on-target while the top 0.1 % saturates. A dense base overshoots, so iterate and
        # re-measure, bounded by _MAX_CLIP_GUARD_STEPS to keep the capture budget hard.
        for _ in range(_MAX_CLIP_GUARD_STEPS):
            if _in_budget(linearity_clip, plateau_clip) or level <= PWM_MIN:
                break
            level = max(PWM_MIN, int(round(level * 0.85)))
            measured, linearity_clip, plateau_clip = shoot(i, ch, level, shutter)

        status = _channel_status(measured, linearity_clip, plateau_clip, T)
        logger.info(
            "calibrated %s → level %d, shutter %s (target %d, got %.0f, linearity %.3f%%, plateau %.3f%%, %s)",
            ch.letter,
            level,
            shutter,
            T,
            measured,
            linearity_clip * 100,
            plateau_clip * 100,
            status,
        )
        if status != "target":
            # Safety net behind the probe's checks: the probe predicted the target reachable
            # but the base disagreed at the solved settings, for example after a clip guard
            # pulled the LED far down. Same rule as at the probe: no preset off target.
            raise CalibrationExposureError(status, ch.letter)
        return ChannelCalibration(
            channel=ch.letter,
            level=level,
            shutter=shutter,
            signal=measured,
            target=T,
            clip_fraction=plateau_clip,
            linearity_fraction=linearity_clip,
        )

    def _source_clip_fraction(self, path: str, channel_index: int, roi: Roi) -> tuple[float, float]:
        """Raw-Bayer source clip for one channel: (linearity_fraction, plateau_fraction) — kept
        separate because they budget differently, see raw_channel_clip_fraction."""
        if self._source_clip is not None:
            linearity, plateau = self._source_clip(path, channel_index, roi)
        else:
            from negpy.infrastructure.capture.raw_demosaic import raw_channel_clip_fraction

            try:
                linearity, plateau = raw_channel_clip_fraction(path, channel_index, roi)
            except Exception as exc:
                raise RuntimeError(tr("calibration failed: raw source-clip check failed for {value}", value=path)) from exc
        linearity, plateau = float(linearity), float(plateau)
        if not (np.isfinite(linearity) and np.isfinite(plateau)):
            raise RuntimeError(tr("calibration failed: non-finite raw source-clip measurement for {value}", value=path))
        return linearity, plateau

    def _capture(self, path: str, shutter: Optional[str]) -> tuple[np.ndarray, str]:
        """Capture, decode, and report *where the file landed* (the camera names it after its own
        RAW format, so the handed-in path is only a stem; the clip check must read what exists)."""
        if self._shot_taken and self._shot_delay_s > 0:
            self._sleep(self._shot_delay_s)
        written = self._camera.capture(path, shutter=shutter)
        self._shot_taken = True
        return self._demosaic(written), written


def _channel_status(measured: float, linearity_clip: float, plateau_clip: float, target: int) -> str:
    """Per-channel verdict from the *measured signal*, not the level — the verify's abort input.
    'over' if the base is past either budget; 'under' if it is materially below target from any
    cause — a maxed LED at the slowest shutter, OR a clip-guard that pulled the LED well below
    PWM_MAX; else 'target' (a small clip-guard undershoot within the margin stays 'target')."""
    if plateau_clip > MAX_CLIP_FRACTION or linearity_clip > MAX_LINEARITY_FRACTION:
        return "over"
    if measured < (1.0 - MAX_TARGET_UNDER_FRACTION) * target:
        return "under"
    return "target"


def _spread_stops(k: dict[str, float]) -> float:
    """Channel response spread in stops = log2(max k / min k). Confirms one shutter can serve all
    three (must stay below the ~2.7-stop LED window)."""
    vals = [v for v in k.values() if v > 0]
    if len(vals) < 2:
        return 0.0
    return float(np.log2(max(vals) / min(vals)))


def _solve_shared(k: dict[str, float], T: int, candidates: tuple[str, ...]) -> tuple[str, dict[str, int]]:
    """Analytic core: pick the fastest shutter that keeps the dimmest channel at ≤ PWM_MAX_SAFE,
    then set each level = T / (k·t). One shot, no search."""
    k_min = min(k.values())
    t_ideal = T / (k_min * PWM_MAX_SAFE)  # dimmest channel sits at ~PWM_MAX_SAFE here
    shutter = shutter_at_least(t_ideal, candidates)
    # Solve the levels against the shutter's TRUE time. The ladder snaps by nominal label,
    # but the sensor receives the rounded time: a "1/3" pick exposes 0.315 s, not 0.333 s.
    secs = true_seconds(shutter, candidates)
    levels = {c: int(np.clip(round(T / (k[c] * secs)), PWM_MIN, PWM_MAX)) for c in k}
    return shutter, levels


def _run_setup(candidates, start_shutter, progress, cancel):
    """Shared start of a run → (usable ladder, start shutter on it, report, check_cancel).
    Everything downstream indexes the ladder, so it is cleaned here: an unparseable label
    would crash mid-run (#478). Empty = the built-in ladder."""
    candidates = usable_ladder(tuple(candidates)) or SHUTTER_CANDIDATES
    start_shutter = nearest_shutter(start_shutter, candidates)
    floor = [0.0]

    def report(frac: float, msg: str) -> None:
        floor[0] = max(floor[0], frac)
        if progress is not None:
            progress(floor[0], msg)

    def check_cancel() -> None:
        if cancel is not None and cancel.is_set():
            raise RuntimeError(tr("calibration cancelled"))

    return candidates, start_shutter, report, check_cancel


def _raise_exposure(level: int, shutter: str, gain: float, candidates: tuple[str, ...]) -> tuple[int, str]:
    """Scale an exposure up by `gain`: the shutter first, then the LED for what the ladder
    could not give."""
    secs = true_seconds(shutter, candidates)
    slower = _nearest_by_seconds(shutter_seconds(shutter) * gain, candidates)
    if shutter_seconds(slower) < shutter_seconds(shutter):
        slower = shutter
    rest = gain * secs / true_seconds(slower, candidates)
    return int(np.clip(round(level * rest), PWM_MIN, PWM_MAX)), slower


def _sensor_matrix(mean_response: np.ndarray) -> Optional[tuple[float, ...]]:
    """The sensor unmix from the single-capture probes' ROI means (`mean_response[c][j]`: sensor channel c under LED j).
    The mean, not the p99.9 the exposure solve meters, which reads the weak neighboring channels high. None when a probe is
    too dim or the three are not independent."""
    if np.diag(mean_response).min() < MIN_PROFILE_SIGNAL:
        return None
    try:
        return build_sensor_matrix(*(tuple(mean_response[:, j]) for j in range(3)))
    except ValueError:
        return None


def _solve_single(m: np.ndarray, T: int, candidates: tuple[str, ...]) -> tuple[str, tuple[int, int, int]]:
    """`m[c][j]` is sensor channel c's response to LED j, so the levels are T·M⁻¹·1 / t at the fastest shutter that keeps the
    highest level ≤ PWM_MAX_SAFE. Raises CalibrationExposureError("under") when PWM_MAX at the slowest shutter stays below
    target, RuntimeError when no levels in the LED range balance the channels."""
    try:
        weights = np.linalg.solve(m, np.ones(3))  # level·seconds per count of target, per LED
    except np.linalg.LinAlgError:
        weights = np.zeros(3)
    unbalanced = RuntimeError(
        tr(
            "calibration failed: the sensor channels overlap too much for one exposure to balance them (check the ROI is on the clear film base, or calibrate a triplet preset)"
        )
    )
    if not (np.all(np.isfinite(weights)) and np.all(weights > 0)):
        raise unbalanced
    weakest = int(np.argmax(weights))  # the LED that needs the most drive
    if PWM_MAX * true_seconds(candidates[-1], candidates) < (1.0 - MAX_TARGET_UNDER_FRACTION) * T * weights[weakest]:
        raise CalibrationExposureError("under", CAPTURE_ORDER[weakest].letter)
    shutter = shutter_at_least(T * weights[weakest] / PWM_MAX_SAFE, candidates)
    secs = true_seconds(shutter, candidates)
    levels = np.round(T * weights / secs)
    if levels.min() < PWM_MIN_SINGLE:
        raise unbalanced
    levels = np.minimum(levels, PWM_MAX)
    return shutter, (int(levels[0]), int(levels[1]), int(levels[2]))
