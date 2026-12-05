"""Trichromatic R/G/B triplet capture orchestration.

Sets the Scanlight to one narrowband channel, fires the camera, repeats for red,
green, blue — then turns the light off. The three RAWs are handed to NegPy's
RGB-Scan mode, which aligns/merges/inverts them. A Blend capture lights the same
three channels in turn inside one Bulb exposure, into one RAW. Hardware is injected,
so the whole flow is unit-testable with fakes.
"""

from __future__ import annotations

import glob

from negpy.kernel.system.i18n import tr
import math
import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, cast

from negpy.infrastructure.capture.base import (
    CAPTURE_ORDER,
    BulbCamera,
    BulbRelease,
    Camera,
    CaptureResult,
    CaptureSettings,
    Channel,
    LightSource,
    ShutterRelease,
)
from negpy.infrastructure.capture.protocol import MAX_SHUTTER_PULSE_S
from negpy.infrastructure.loaders.constants import (
    PIXEL_SHIFT_FRAMES_FOLDER,
    SUPPORTED_JPEG_EXTENSIONS,
    SUPPORTED_JXL_EXTENSIONS,
    SUPPORTED_RAW_EXTENSIONS,
    SUPPORTED_TIFF_EXTENSIONS,
)
from negpy.kernel.system.logging import get_logger
from negpy.kernel.system.paths import safe_unlink
from negpy.services.capture.calibration import PWM_MAX, PWM_MIN
from negpy.services.capture.pixel_shift_dng import merged_shots

logger = get_logger(__name__)

#: Placeholder suffix on the path handed to `Camera.capture`. The camera replaces it with
#: its own (.ARW, .CR3, .NEF) and returns where the file actually landed, so this is only
#: ever a stem separator.
_RAW_SUFFIX = ".raw"

ProgressCb = Callable[[float], None]
LightLevels = tuple[int, int, int, int]  # r, g, b, w


#: The host times each Blend channel with a sleep, so a channel shorter than this takes a timing
#: error of a few percent. The plan dims the LEDs to make a short channel longer.
BLEND_MIN_CHANNEL_S = 0.2
#: Dark time inside the Bulb exposure before the first LED, so the shutter's lag after the press
#: never shortens the first channel.
BULB_LEAD_S = 0.35
#: Dark time after the last LED, by cable only: the light's timer ends the pulse, so the host's
#: latency must fit inside it. Over USB the light is off before the release, so a slow close loses nothing.
BULB_TAIL_S = 0.2


class CaptureError(RuntimeError):
    """Raised when a triplet capture cannot complete."""


@dataclass(frozen=True)
class BlendStep:
    """One channel of a Blend exposure: its LED level and how long it stays lit."""

    channel: Channel
    level: int
    seconds: float


def blend_plan(levels: tuple[int, int, int], seconds: float, *, max_light_s: Optional[float] = None) -> tuple[BlendStep, ...]:
    """Each channel's LED level and time for one Blend exposure. Each channel gets the light of its
    Trichrome exposure (level times `seconds`). One factor scales every level, so the channels keep
    their balance. The factor stays 1 unless a channel would be too short to time, or the channels
    together would last longer than `max_light_s`."""
    lit = [(ch, level) for ch, level in zip(CAPTURE_ORDER, levels) if level > 0]
    if not lit or seconds <= 0:
        raise CaptureError(tr("a Blend exposure needs a shutter time and at least one lit channel"))
    low = min(level for _, level in lit)
    high = max(level for _, level in lit)
    floor = min(PWM_MIN, low) / low  # dims no channel under the calibration's LED floor
    if max_light_s is not None:
        floor = max(floor, len(lit) * seconds / max_light_s)
    ceiling = PWM_MAX / high
    if floor > ceiling:
        raise CaptureError(
            tr(
                "the Blend exposure needs {value:.1f} s of light, more than the release cable holds ({value1:.1f} s); open the aperture or raise the ISO, then calibrate again",
                value=len(lit) * seconds * high / PWM_MAX,
                value1=max_light_s,
            )
        )
    factor = min(max(min(1.0, seconds / BLEND_MIN_CHANNEL_S), floor), ceiling)
    steps = []
    for ch, level in lit:
        # Under a pulse limit, a level rounds up: a brighter step is a shorter one, so the plan still fits.
        scaled = max(1, min(PWM_MAX, math.ceil(level * factor - 1e-9) if max_light_s is not None else round(level * factor)))
        steps.append(BlendStep(ch, scaled, seconds * level / scaled))  # exact against the rounding
    if max_light_s is not None and sum(s.seconds for s in steps) > max_light_s + 1e-9:
        raise CaptureError(tr("the Blend exposure is longer than the release cable holds ({value:.1f} s)", value=max_light_s))
    if min(s.seconds for s in steps) < BLEND_MIN_CHANNEL_S:
        logger.warning(
            "blend: %.3f s per channel is short to time; close the aperture or lower the ISO for longer channels", steps[0].seconds
        )
    return tuple(steps)


def verify_raw_size(path: str, min_bytes: int, max_bytes: int) -> None:
    """Raise CaptureError if the captured RAW is missing or implausibly sized."""
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        raise CaptureError(tr("captured file is missing: {value}", value=path)) from exc
    if not min_bytes <= size <= max_bytes:
        lo, hi = min_bytes // 1024 // 1024, max_bytes // 1024 // 1024
        raise CaptureError(
            tr(
                "{value} is {value1:.1f} MB, outside the plausible RAW range ({value2}-{value3} MB). Did the film move or the camera misfire?",
                value=os.path.basename(path),
                value1=size / 1024 / 1024,
                value2=lo,
                value3=hi,
            )
        )


_CAMERA_FILE_EXTENSIONS = SUPPORTED_RAW_EXTENSIONS - SUPPORTED_TIFF_EXTENSIONS - SUPPORTED_JPEG_EXTENSIONS - SUPPORTED_JXL_EXTENSIONS


def other_formats(path: str) -> list[str]:
    """The same exposure's files in another camera format."""
    folder = os.path.dirname(path)
    stem, ext = os.path.splitext(os.path.basename(path))
    found = []
    for name in os.listdir(folder):
        other_stem, other_ext = os.path.splitext(name)
        if other_stem == stem and other_ext.lower() != ext.lower() and other_ext.lower() in _CAMERA_FILE_EXTENSIONS:
            found.append(os.path.join(folder, name))
    return found


def _drop_other_formats(path: str) -> None:
    """Remove the file an earlier take of this exposure left under the other Pixel Shift setting: a
    merged set is a DNG and a plain frame the camera's RAW, so a retake changes the extension. A file
    that is no such pair stays."""
    for other in other_formats(path):
        if merged_shots(path) or merged_shots(other):
            try:
                os.remove(other)
            except OSError:  # the new frame is on disk and must still be reported
                logger.warning("could not remove the earlier take %s", other, exc_info=True)
    if not merged_shots(path):  # a plain retake: the earlier take's kept source frames are of another picture
        folder, stem = os.path.join(os.path.dirname(path), PIXEL_SHIFT_FRAMES_FOLDER), os.path.splitext(os.path.basename(path))[0]
        for frame in glob.glob(os.path.join(glob.escape(folder), glob.escape(stem) + "_S[0-9][0-9].*")):
            safe_unlink(frame)


def _capture_validated_single(
    camera: Camera,
    *,
    final_stem: str,
    shutter: Optional[str],
    min_raw_bytes: int,
    max_raw_bytes: int,
    cancel: Optional[threading.Event] = None,
    iso: Optional[str] = None,
    aperture: Optional[str] = None,
    shoot: Optional[Callable[[str], str]] = None,
) -> str:
    """Capture beside the destination and replace it only after size validation. `shoot` takes the
    staged path and returns the file's, in place of one plain `camera.capture`."""
    output_folder = os.path.dirname(final_stem)
    staging_dir = tempfile.mkdtemp(prefix=f".{os.path.basename(final_stem)}-", suffix=".capture", dir=output_folder)
    try:
        staged_stem = os.path.join(staging_dir, os.path.basename(final_stem))
        if shoot is not None:
            staged_path = shoot(staged_stem + _RAW_SUFFIX)
        else:
            staged_path = camera.capture(staged_stem + _RAW_SUFFIX, shutter=shutter, iso=iso, aperture=aperture)
        verify_raw_size(staged_path, min_raw_bytes, max_raw_bytes)
        final_path = os.path.join(output_folder, os.path.basename(staged_path))
        # A merged set is kept after Stop: its frames are gone, and it cannot be shot again for free.
        if cancel is not None and cancel.is_set() and not merged_shots(staged_path):
            raise CaptureError(tr("capture cancelled"))
        os.replace(staged_path, final_path)
        _drop_other_formats(final_path)
        return final_path
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def capture_single(
    camera: Camera,
    *,
    roll_name: str,
    frame_number: int,
    output_folder: str,
    shutter: Optional[str] = None,
    min_raw_bytes: int = 8 * 1024 * 1024,
    max_raw_bytes: int = 256 * 1024 * 1024,
    cancel: Optional[threading.Event] = None,
) -> str:
    """One camera exposure with NO light control — for normal white-light scanning without the
    Scanlight (the operator's own high-CRI light stays on). One file, no R/G/B split; imported
    into NegPy as an ordinary single RAW (no triplet merge)."""
    os.makedirs(output_folder, exist_ok=True)
    stem = os.path.join(output_folder, f"{roll_name}_Frame{frame_number:03d}")
    logger.info("capturing single (white-light) frame → %s", stem)
    return _capture_validated_single(
        camera,
        final_stem=stem,
        shutter=shutter,
        min_raw_bytes=min_raw_bytes,
        max_raw_bytes=max_raw_bytes,
        cancel=cancel,
    )


def _promote_triplet(staged_paths: dict[Channel, str], output_folder: str) -> dict[Channel, str]:
    """Replace a frame's three channel files as one recoverable operation.

    All captures have already passed validation before this runs. Existing files are
    backed up inside the staging directory so an I/O failure during promotion can roll
    every channel back to the prior complete triplet.
    """
    final_paths = {channel: os.path.join(output_folder, os.path.basename(path)) for channel, path in staged_paths.items()}
    staging_dir = os.path.dirname(next(iter(staged_paths.values())))
    backups: dict[Channel, str] = {}
    promoted: list[Channel] = []

    try:
        for channel in CAPTURE_ORDER:
            final_path = final_paths[channel]
            if os.path.exists(final_path):
                backup_path = os.path.join(staging_dir, f".previous-{os.path.basename(final_path)}")
                try:
                    os.link(final_path, backup_path)
                except OSError:
                    shutil.copy2(final_path, backup_path)
                backups[channel] = backup_path

        for channel in CAPTURE_ORDER:
            os.replace(staged_paths[channel], final_paths[channel])
            promoted.append(channel)
    except OSError as exc:
        for channel in reversed(promoted):
            final_path = final_paths[channel]
            backup_path = backups.get(channel)
            try:
                if backup_path is not None and os.path.exists(backup_path):
                    os.replace(backup_path, final_path)
                else:
                    os.remove(final_path)
            except OSError:
                logger.exception("could not roll back channel %s after promotion failure", channel.letter)
        raise CaptureError(tr("could not promote completed triplet: {value}", value=exc)) from exc

    return final_paths


class CaptureService:
    """Orchestrates one R/G/B triplet capture from an injected light + camera."""

    def __init__(
        self,
        light: LightSource,
        camera: Camera,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._light = light
        self._camera = camera
        self._sleep = sleep

    def set_light(self, r: int, g: int, b: int) -> None:
        """Live light control for the RGB sliders (no capture)."""
        self._light.set_color(r=r, g=g, b=b)

    def capture_triplet(
        self,
        settings: CaptureSettings,
        progress: Optional[ProgressCb] = None,
        cancel: Optional[threading.Event] = None,
        on_channel: Optional[Callable[[str], None]] = None,
        end_light: Optional[LightLevels] = None,
    ) -> CaptureResult:
        """Capture red, green, blue exposures of the current frame.

        Each channel: light that channel only → settle → capture → size-check.
        The light ends at `end_light` after a success, else off (see `_release_light`). Raises
        `CaptureError` on cancel or an implausibly sized file.
        """
        os.makedirs(settings.output_folder, exist_ok=True)
        frame_name = f"{settings.roll_name}_Frame{settings.frame_number:03d}"
        staging_dir = tempfile.mkdtemp(prefix=f".{frame_name}-", suffix=".capture", dir=settings.output_folder)
        level = {Channel.RED: settings.levels[0], Channel.GREEN: settings.levels[1], Channel.BLUE: settings.levels[2]}
        staged_paths: dict[Channel, str] = {}
        paths: dict[Channel, str] = {}
        ok = False

        try:
            for i, ch in enumerate(CAPTURE_ORDER):
                if cancel is not None and cancel.is_set():
                    raise CaptureError(tr("capture cancelled"))
                if on_channel is not None:
                    on_channel(ch.letter)

                r, g, b = ch.rgb(level[ch])
                _t0 = time.perf_counter()
                self._light.set_color(r=r, g=g, b=b)
                self._sleep(settings.settle_s)
                _t1 = time.perf_counter()

                stem = os.path.join(
                    staging_dir,
                    f"{frame_name}_{ch.letter}",
                )
                shutter = settings.shutters[i] if settings.shutters is not None else None
                # ISO and aperture go once per frame, the shutter when it changes between channels:
                # the body cannot drift between two shots of one frame, and each verified write
                # costs a round trip.
                first = i == 0
                same_shutter = not first and settings.shutters is not None and settings.shutters[i] == settings.shutters[i - 1]
                out_path = self._camera.capture(
                    stem + _RAW_SUFFIX,
                    shutter=None if same_shutter else shutter,
                    iso=settings.iso if first else None,
                    aperture=settings.aperture if first else None,
                )
                self._verify_size(out_path, settings)
                staged_paths[ch] = out_path
                # Per-channel timing, so the scan-speed bottleneck is visible in the log: settle is a
                # fixed wait, while capture and download are transport-bound.
                logger.info(
                    "channel %s: settle %.0f ms, capture+download %.0f ms → %s",
                    ch.letter,
                    (_t1 - _t0) * 1000,
                    (time.perf_counter() - _t1) * 1000,
                    os.path.basename(out_path),
                )

                if progress is not None:
                    progress((i + 1) / len(CAPTURE_ORDER))

                if i < len(CAPTURE_ORDER) - 1:
                    self._sleep(settings.inter_exposure_delay_s)

            if cancel is not None and cancel.is_set() and not all(merged_shots(p) for p in staged_paths.values()):
                raise CaptureError(tr("capture cancelled"))
            paths = _promote_triplet(staged_paths, settings.output_folder)
            for path in paths.values():
                _drop_other_formats(path)
            ok = True
        finally:
            self._release_light(ok, end_light)
            shutil.rmtree(staging_dir, ignore_errors=True)

        return CaptureResult(
            frame_number=settings.frame_number,
            red_path=paths[Channel.RED],
            green_path=paths[Channel.GREEN],
            blue_path=paths[Channel.BLUE],
        )

    def capture_rgb_single(
        self, settings: CaptureSettings, cancel: Optional[threading.Event] = None, end_light: Optional[LightLevels] = None
    ) -> str:
        """One exposure with R, G and B lit together at the preset's levels (one file, no
        R/G/B split). The shared shutter and the preset's ISO and aperture are forced, as for
        a triplet."""
        os.makedirs(settings.output_folder, exist_ok=True)
        r, g, b = settings.levels
        ok = False
        try:
            self._light.set_color(r=r, g=g, b=b)
            self._sleep(settings.settle_s)
            stem = os.path.join(settings.output_folder, f"{settings.roll_name}_Frame{settings.frame_number:03d}")
            logger.info("capturing single RGB frame → %s", stem)
            path = _capture_validated_single(
                self._camera,
                final_stem=stem,
                shutter=settings.shutters[0] if settings.shutters is not None else None,
                min_raw_bytes=settings.min_raw_bytes,
                max_raw_bytes=settings.max_raw_bytes,
                cancel=cancel,
                iso=settings.iso,
                aperture=settings.aperture,
            )
            ok = True
            return path
        finally:
            self._release_light(ok, end_light)

    def capture_blend(
        self,
        settings: CaptureSettings,
        *,
        seconds: float,
        release: BulbRelease = BulbRelease.USB,
        cancel: Optional[threading.Event] = None,
        on_channel: Optional[Callable[[str], None]] = None,
        end_light: Optional[LightLevels] = None,
        keep_bulb: bool = False,
        on_closed: Optional[Callable[[], None]] = None,
    ) -> str:
        """One Bulb exposure with red, green and blue lit in turn (one file, no R/G/B split).
        `keep_bulb` leaves the camera in Bulb for the next frame of a strip. `on_closed` runs once the
        shutter has closed and the light is off, while the camera still processes the shot.
        `seconds` is the Trichrome shutter's true time; see `blend_plan`. The shutter opens and
        closes in the dark. A Stop between channels ends the light and discards the file."""
        if not isinstance(self._camera, BulbCamera):
            raise CaptureError(tr("this camera cannot take a Bulb exposure"))
        camera = cast(BulbCamera, self._camera)
        cable = release is BulbRelease.CABLE
        if cable and not isinstance(self._light, ShutterRelease):
            raise CaptureError(tr("this light has no shutter release output for a cable"))
        pulse = cast(ShutterRelease, self._light) if cable else None
        budget = MAX_SHUTTER_PULSE_S - BULB_LEAD_S - BULB_TAIL_S if cable else None
        plan = blend_plan(settings.levels, seconds, max_light_s=budget)
        light_s = sum(step.seconds for step in plan)
        os.makedirs(settings.output_folder, exist_ok=True)

        # A light whose set_color waits for a reply switches through set_color_now, so each color
        # is lit for the planned time and not for the reply's as well.
        now = getattr(self._light, "set_color_now", None)

        def _switch(r: int = 0, g: int = 0, b: int = 0) -> None:
            if now is not None:
                now(r=r, g=g, b=b)
            elif r or g or b:
                self._light.set_color(r=r, g=g, b=b)
            else:
                self._light.off()

        def _expose() -> None:
            _switch()  # dark, and any confirmation the light needs, before the timed part
            if pulse is not None:
                pulse.shutter_pulse(BULB_LEAD_S + light_s + BULB_TAIL_S)
            self._sleep(BULB_LEAD_S)
            for step in plan:
                if cancel is not None and cancel.is_set():
                    break
                if on_channel is not None:
                    on_channel(step.channel.letter)
                _switch(*step.channel.rgb(step.level))
                self._sleep(step.seconds)
            _switch()
            if pulse is not None:
                self._sleep(BULB_TAIL_S)

        def _shoot(path: str) -> str:
            return camera.capture_bulb(
                path,
                _expose,
                usb_release=not cable,
                iso=settings.iso,
                aperture=settings.aperture,
                keep_bulb=keep_bulb,
                on_closed=on_closed,
            )

        ok = False
        try:
            stem = os.path.join(settings.output_folder, f"{settings.roll_name}_Frame{settings.frame_number:03d}")
            logger.info(
                "capturing blend frame → %s (%s release): %s",
                stem,
                release.value,
                ", ".join(f"{s.channel.letter} {s.level} for {s.seconds:.3f} s" for s in plan),
            )
            path = _capture_validated_single(
                self._camera,
                final_stem=stem,
                shutter=None,
                min_raw_bytes=settings.min_raw_bytes,
                max_raw_bytes=settings.max_raw_bytes,
                cancel=cancel,
                shoot=_shoot,
            )
            ok = True
            return path
        finally:
            self._release_light(ok, end_light)

    def capture_channel(
        self,
        *,
        roll_name: str,
        frame_number: int,
        output_folder: str,
        channel: Channel,
        level: int,
        shutter: Optional[str] = None,
        iso: Optional[str] = None,
        aperture: Optional[str] = None,
        settle_s: float = 0.4,
        min_raw_bytes: int = 8 * 1024 * 1024,
        max_raw_bytes: int = 256 * 1024 * 1024,
        cancel: Optional[threading.Event] = None,
        end_light: Optional[LightLevels] = None,
    ) -> str:
        """One exposure under one LED, written as the frame's `_<letter>` file: one channel of
        a triplet shot again, a set built by hand, or an infrared exposure beside the triplet."""
        os.makedirs(output_folder, exist_ok=True)
        ok = False
        try:
            self._light.set_color(**channel.light(level))
            self._sleep(settle_s)
            stem = os.path.join(output_folder, f"{roll_name}_Frame{frame_number:03d}_{channel.letter}")
            logger.info("capturing %s channel → %s", channel.letter, stem)
            path = _capture_validated_single(
                self._camera,
                final_stem=stem,
                shutter=shutter,
                min_raw_bytes=min_raw_bytes,
                max_raw_bytes=max_raw_bytes,
                cancel=cancel,
                iso=iso,
                aperture=aperture,
            )
            ok = True
            return path
        finally:
            self._release_light(ok, end_light)

    def capture_white(
        self,
        *,
        roll_name: str,
        frame_number: int,
        output_folder: str,
        w_level: int,
        shutter: Optional[str] = None,
        settle_s: float = 0.4,
        min_raw_bytes: int = 8 * 1024 * 1024,
        max_raw_bytes: int = 256 * 1024 * 1024,
        cancel: Optional[threading.Event] = None,
        end_light: Optional[LightLevels] = None,
    ) -> str:
        """Single white-light exposure for slide / E-6 film (one file, no R/G/B split)."""
        os.makedirs(output_folder, exist_ok=True)
        ok = False
        try:
            self._light.set_color(w=w_level)
            self._sleep(settle_s)
            stem = os.path.join(output_folder, f"{roll_name}_Frame{frame_number:03d}")
            logger.info("capturing white frame → %s", stem)
            path = _capture_validated_single(
                self._camera,
                final_stem=stem,
                shutter=shutter,
                min_raw_bytes=min_raw_bytes,
                max_raw_bytes=max_raw_bytes,
                cancel=cancel,
            )
            ok = True
            return path
        finally:
            self._release_light(ok, end_light)

    def _release_light(self, ok: bool, end_light: Optional[LightLevels]) -> None:
        """Leave the light at `end_light` (r, g, b, w) after a capture that succeeded, with no off
        step between, so a framing light does not blink. A failed or cancelled capture turns it off."""
        try:
            if ok and end_light is not None and any(end_light):
                r, g, b, w = end_light
                self._light.set_color(r=r, g=g, b=b, w=w)
            else:
                self._light.off()
        except Exception:
            logger.exception("failed to set the Scanlight after capture")

    def _verify_size(self, path: str, settings: CaptureSettings) -> None:
        verify_raw_size(path, settings.min_raw_bytes, settings.max_raw_bytes)
