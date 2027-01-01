"""ETTR auto-calibration unit tests.

Fake linear sensor: Signal = k · level · true_seconds, no bias (rawpy removes it → black = 0). It
meters the ladder's true exposure, like a real body — NOT the rounded label, which is a display
name ("1/3" exposes 0.315 s).
Only the lit channel gets signal (one LED on per probe, as on the real rig). `k_scale` scales all
three uniformly, like opening the aperture; per-channel k models the deep-red weakness (R lowest).
"""

import os

import numpy as np
import pytest

from negpy.services.capture.calibration import (
    MAX_CLIP_FRACTION,
    MAX_LINEARITY_FRACTION,
    MIN_PROFILE_SIGNAL,
    scan_ladder,
    PWM_MAX,
    PWM_MAX_SAFE,
    PWM_MIN,
    PWM_MIN_SINGLE,
    REFERENCE_LEVELS,
    REFERENCE_SHUTTER,
    SHUTTER_CANDIDATES,
    CalibrationService,
    CalibrationExposureError,
    Roi,
    _channel_status,
    _solve_shared,
    _sensor_matrix,
    _solve_single,
    _spread_stops,
    aperture_fnumber,
    clip_fraction,
    meter_base,
    _ladder_stops,
    nearest_shutter,
    normalize_start_point,
    shutter_at_least,
    shutter_seconds,
    target_signal,
    true_seconds,
    usable_ladder,
)

# Per-channel response (counts per LED-level per second). R is the weakest (665 nm, low sensor QE),
# G≈B — the ~1.6-stop spread measured from Robin's f/8 C-41 logs.
K = {"R": 250.0, "G": 700.0, "B": 760.0}


# ---- pure functions -------------------------------------------------------


def test_shutter_seconds():
    assert shutter_seconds("1/100") == 0.01
    assert shutter_seconds("0.4") == 0.4
    assert shutter_seconds("1") == 1.0


def test_shutter_seconds_rejects_zero_denominator():
    # The a7 IV publishes a bulb-like "1/0"; it must raise ValueError (not ZeroDivisionError) so the
    # shutter-ladder filter drops it instead of crashing calibration.
    with pytest.raises(ValueError):
        shutter_seconds("1/0")


# Real third-stop ladder as published by the a7C II (slowest first).
_THIRDS = ("1", "8/10", "6/10", "5/10", "4/10", "1/3", "1/4", "1/5", "1/6", "1/8", "1/10", "1/13", "1/15", "1/20")
# A half-stop body: same style of labels, different rungs — "1/3" here is 2^(-3/2) s, not 2^(-5/3).
_HALVES = ("1", "1/1.5", "1/2", "1/3", "1/4", "1/6", "1/8", "1/11", "1/15", "1/22", "1/30")


def test_true_seconds_undoes_the_label_rounding():
    # Labels are rounded display names for a geometric ladder. Metering against the fraction put a
    # rig run ~4 % under target with the LED clamped: it probed at "0.4" (0.8 % off) and solved at
    # "1/3" (5.8 % off), and the difference went straight into k.
    assert true_seconds("1", _THIRDS) == pytest.approx(1.0, rel=1e-3)  # exact rungs stay exact
    assert true_seconds("1/4", _THIRDS) == pytest.approx(0.25, rel=1e-3)
    assert true_seconds("1/8", _THIRDS) == pytest.approx(0.125, rel=1e-3)
    assert true_seconds("1/3", _THIRDS) == pytest.approx(2 ** (-5 / 3), rel=0.01)  # 0.315, not 0.333
    assert true_seconds("1/6", _THIRDS) == pytest.approx(2 ** (-8 / 3), rel=0.01)  # 0.157, not 0.167
    assert true_seconds("4/10", _THIRDS) == pytest.approx(2 ** (-4 / 3), rel=0.01)  # 0.397, not 0.4
    # The nominal parse is untouched — ordering/snapping still use it, and the ladder is monotonic
    # either way, so no caller that only sorts is affected.
    assert shutter_seconds("1/3") == pytest.approx(1 / 3)


def test_ladder_stops_is_measured_from_the_body_not_assumed():
    # Which rung a rounded label denotes depends on the ladder's spacing, so it is read off the
    # body's own labels. Assuming thirds on a half-stop body would be worse than not correcting at
    # all (it would "fix" 1/3 to 0.315 when the body really exposes 0.354).
    assert _ladder_stops(_THIRDS) == pytest.approx(1 / 3)
    assert _ladder_stops(_HALVES) == pytest.approx(1 / 2)
    assert true_seconds("1/3", _HALVES) == pytest.approx(2 ** (-3 / 2), rel=0.02)  # 0.354, not 0.315
    # Too short to read → falls back to thirds rather than inventing a spacing.
    assert _ladder_stops(("1/4", "1/8")) == pytest.approx(1 / 3)


def test_true_seconds_leaves_labels_that_are_not_on_the_ladder_alone():
    # A correction may never exceed the rounding it undoes. A value that sits nowhere near a rung
    # isn't a rounded rung — it's something else (bulb, an oddly labelled body), and then the label
    # is the better guess.
    assert true_seconds("0.7", _THIRDS) == pytest.approx(0.7, rel=1e-6)
    for label in _THIRDS:  # every real rung IS corrected, and only slightly
        assert true_seconds(label, _THIRDS) == pytest.approx(shutter_seconds(label), rel=0.08)


def test_calibrate_survives_a_raw_unfiltered_ladder_from_the_body():
    # #478 was exactly this: a body publishes "1/0" (bulb-like) and calibration died while building
    # the ladder. The UI filters those out, but the solver must not depend on that — a second caller
    # handing over a raw ladder would reopen the bug. The ladder is cleaned on the way in instead.
    raw = ("1/250", "1/0", "Bulb", "", "1/60", "1/4", "2", "30")
    # Only unparseable labels go: this cleans, it does not range-filter. Which speeds are *sensible*
    # (the PWM-banding floor, the 2 s ceiling) is the UI's call in _available_shutters — the solver
    # solves on whatever ladder it is handed, it just must not choke on it.
    assert usable_ladder(raw) == ("1/250", "1/60", "1/4", "2", "30")  # junk dropped, ascending
    assert _ladder_stops(raw) > 0  # no ValueError from the unparseable entries
    assert shutter_at_least(0.5, usable_ladder(raw)) == "2"
    light, cam = FakeLight(), FakeCamera()
    result = _service(light, cam).calibrate(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw", candidates=raw)
    assert set(result.channels) == {"R", "G", "B"}


def test_calibrate_falls_back_when_no_ladder_entry_is_usable():
    # A body that publishes only bulb-like labels leaves nothing to solve on. Falling back to the
    # built-in ladder beats crashing on an empty tuple (shutter_at_least indexes candidates[-1]).
    light, cam = FakeLight(), FakeCamera()
    result = _service(light, cam).calibrate(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw", candidates=("1/0", "Bulb", ""))
    assert result.channels["R"].shutter in SHUTTER_CANDIDATES


def test_solve_uses_the_true_exposure_not_the_rounded_label():
    # The regression this fixes: solving levels against the label over-states the light by up to
    # 5.8 %, the channel lands under target, and the trim runs into the PWM_MAX clamp.
    T = target_signal()
    shutter, levels = _solve_shared(K, T, _THIRDS)
    secs = true_seconds(shutter, _THIRDS)
    for c, level in levels.items():
        if PWM_MIN < level < PWM_MAX:  # unclamped channels must land on target at the TRUE exposure
            assert K[c] * level * secs == pytest.approx(T, rel=0.02)


def test_aperture_fnumber_parses_labels_and_manual_lens():
    assert aperture_fnumber("f/8") == 8.0
    assert aperture_fnumber("F5.6") == 5.6
    assert aperture_fnumber("11") == 11.0
    assert aperture_fnumber("") is None  # manual lens, no electronic aperture
    assert aperture_fnumber("—") is None


def test_normalize_start_point_scales_shutter_by_iso_and_aperture():
    # Reference is ISO 100 / f8 / 0.4 s. Exposure ∝ ISO·t/f², so t scales by (100/ISO)·(f/8)².
    levels, shutter = normalize_start_point("100", "f/8")
    assert levels == REFERENCE_LEVELS and shutter == REFERENCE_SHUTTER
    # ISO 400 = 2 stops more sensitive → 2 stops faster (0.4 s → 1/10).
    assert normalize_start_point("400", "f/8")[1] == "1/10"
    # f/11 ≈ 1 stop less light → ~1 stop slower (0.4 s → 0.8 s), NOT mislabelled as "1/1".
    assert normalize_start_point("100", "f/11")[1] == "0.8"
    # f/16 = 2 stops less light → 2 stops slower (0.4 s → 1.6 s), still on the ladder.
    assert normalize_start_point("100", "f/16")[1] == "1.6"
    # Manual lens (aperture unreadable) → ISO-only correction, no crash.
    assert normalize_start_point("200", "")[1] == "1/5"


def test_channel_status_is_measured_based_not_level_based():
    # Bug caught in review: a clip-guard can pull the LED well below PWM_MAX yet leave the signal
    # materially under target — that must read "under", not "target". The status keys off the
    # measured signal, not the level.
    T = target_signal()
    assert _channel_status(T, 0.0, 0.0, T) == "target"
    assert _channel_status(0.85 * T, 0.0, 0.0, T) == "target"  # small undershoot within the margin
    assert _channel_status(0.5 * T, 0.0, 0.0, T) == "under"  # materially under (level irrelevant here)
    assert _channel_status(T, 0.0, 0.01, T) == "over"  # plateau clip → over
    assert _channel_status(T, 0.05, 0.0, T) == "over"  # linearity fraction well over its own budget → over


def test_channel_status_gives_the_linearity_limit_its_own_looser_budget():
    # A body's calibrated linearity limit routinely undershoots where it actually saturates, so a
    # clean channel with an ordinary tail past that limit must not read "over" the way real
    # (plateau) clipping does — that was the false-abort risk a shared budget created.
    T = target_signal()
    assert _channel_status(T, MAX_CLIP_FRACTION, 0.0, T) == "target"  # at the strict budget, fine here
    assert _channel_status(T, MAX_LINEARITY_FRACTION * 0.5, 0.0, T) == "target"
    assert _channel_status(T, MAX_LINEARITY_FRACTION * 1.5, 0.0, T) == "over"


def test_spread_stops():
    assert _spread_stops({"R": 250.0, "G": 700.0, "B": 760.0}) == pytest.approx(1.60, abs=0.02)
    assert _spread_stops({"R": 100.0, "G": 100.0, "B": 100.0}) == 0.0


def test_solve_shared_seats_the_dimmest_channel_near_pwm_max_safe():
    T = target_signal()
    shutter, levels = _solve_shared(K, T, SHUTTER_CANDIDATES)
    # Dimmest channel (R) gets the highest level, seated just under PWM_MAX_SAFE (not 255 — the red
    # LED saturates up there); brighter G/B lower. Never above PWM_MAX_SAFE, and at most one ladder
    # third-stop below it after the shutter snap.
    assert levels["R"] > levels["G"] > levels["B"]
    assert PWM_MAX_SAFE * 0.79 <= levels["R"] <= PWM_MAX_SAFE
    # Every channel is inside the LED window at the chosen shutter.
    secs = shutter_seconds(shutter)
    for c, lvl in levels.items():
        assert 40 <= lvl <= 255
        assert K[c] * lvl * secs == pytest.approx(T, rel=0.06)


def test_nearest_shutter_snaps_to_the_closest_candidate():
    assert nearest_shutter("0.16", ("1/8", "1/6", "1/5")) == "1/6"  # 0.16 s closest to 1/6 (0.167)
    assert nearest_shutter("1/5", ("1/8", "1/6", "1/5")) == "1/5"  # already a candidate → unchanged


def test_shutter_at_least_picks_fastest_that_fits():
    # "≥ seconds" is a claim about light, so it compares TRUE exposure. "1/5" exposes 2^(-7/3) =
    # 0.198 s — it does NOT satisfy a 0.2 s demand, however its label reads. Trusting the label
    # here is what let the solved level exceed PWM_MAX_SAFE and pin R at the 255 clamp on the rig.
    assert shutter_at_least(0.198) == "1/5"
    assert shutter_at_least(0.19) == "1/5"
    assert shutter_at_least(0.2) == "1/4"  # 1/5 is really 0.198 s → too fast, take the next rung
    assert shutter_at_least(999.0) == "2"  # nothing slow enough → slowest candidate (now 2 s)


def test_solve_never_exceeds_pwm_max_safe_on_the_dimmest_channel():
    # The guarantee shutter_at_least exists for: t_ideal is derived so the dimmest channel sits at
    # PWM_MAX_SAFE, so any rung that truly exposes ≥ t_ideal keeps it at or below that. Comparing
    # nominal labels broke the guarantee (the rung exposed less than promised), the level overshot,
    # and the trim then had no headroom left.
    T = target_signal()
    for ladder in (_THIRDS, SHUTTER_CANDIDATES):
        _shutter, levels = _solve_shared(K, T, ladder)
        dimmest = min(K, key=lambda c: K[c])
        assert levels[dimmest] <= PWM_MAX_SAFE


# ---- full loop with injected hardware -------------------------------------


class FakeLight:
    def __init__(self):
        self.last = (0, 0, 0)
        self.history = []  # every color ever lit — lets tests prove an abort never reached G/B

    def set_color(self, r=0, g=0, b=0, w=0, save=False):
        self.last = (r, g, b)
        self.history.append((r, g, b))

    def off(self):
        self.last = (0, 0, 0)

    def close(self):
        pass


class FakeCamera:
    def __init__(self, start="1/5"):
        self.last_shutter = start

    def capture(self, out_path, shutter=None, iso=None, aperture=None):
        if shutter:
            self.last_shutter = shutter
        return os.path.splitext(out_path)[0] + ".ARW"  # the camera picks the suffix

    def close(self):
        pass


def _make_demosaic(light, camera, *, k_scale=1.0, level_cap=None, sliver=0, crosstalk=0.0, concave=1.0):
    """Linear fake sensor, no bias, 128x128 so a clip sliver under 0.1% fits below the p99.9 cut.
    `k_scale` scales all channels; `level_cap` saturates the LED above a level; `sliver` pixels clip until the LED-down guard
    dims them; `crosstalk` is the share of each neighbor LED a channel reads; `concave` below 1 brightens low LED levels."""

    def demosaic(_path):
        # A body exposes the ladder's true time, not the label's fraction ("1/3" is 0.315 s), and the
        # fake sensor must too, or it absorbs the rounding the solver has to handle.
        sec = true_seconds(camera.last_shutter, SHUTTER_CANDIDATES)
        img = np.zeros((128, 128, 3))
        lit = [min(level, level_cap) if level_cap is not None else level for level in light.last]
        lit = [255.0 * (level / 255.0) ** concave for level in lit]
        for i, own in enumerate(lit):
            eff = own + crosstalk * (sum(lit) - own)
            val = K["RGB"[i]] * k_scale * eff * sec
            img[..., i] = val
            if sliver:
                img.reshape(-1, 3)[:sliver, i] = min(65535.0, val * 1.25)
        np.clip(img, 0, 65535, out=img)
        return img

    return demosaic


def _service(light, cam, **demo):
    # source_clip stubbed to (0.0, 0.0) → the hardware-free path never touches rawpy.
    return CalibrationService(light, cam, _make_demosaic(light, cam, **demo), source_clip=lambda *_a: (0.0, 0.0), sleep=lambda _s: None)


def _calibrate(service, roi=Roi(0, 0, 1, 1)):
    return service.calibrate(roi, "/tmp/_negpy_cal.raw")


def test_calibrate_converges_with_one_shared_shutter():
    light, cam = FakeLight(), FakeCamera()
    result = _calibrate(_service(light, cam))
    T = target_signal()
    # One shared shutter, every channel on target, R (dimmest) at the highest level.
    assert len(set(result.shutters)) == 1
    assert result.levels[0] > result.levels[1] and result.levels[0] > result.levels[2]
    for ch in result.channels.values():
        assert ch.signal == pytest.approx(T, rel=0.06)
    assert result.spread_stops == pytest.approx(1.60, abs=0.05)


def test_calibrate_recovers_from_a_much_brighter_than_expected_start():
    # Aperture way open (~6 stops brighter than the start point) → the probe clips hard. The halving
    # back-off must recover within the step budget — a 1/3-stop walk would run out of steps here.
    light, cam = FakeLight(), FakeCamera()
    result = _calibrate(_service(light, cam, k_scale=64.0))
    for ch in result.channels.values():
        assert ch.clip_fraction <= MAX_CLIP_FRACTION


def test_calibrate_recovers_from_a_too_fast_start_shutter():
    # Start shutter far too fast (1/250) but the light is fine — the analytic solve still lands on
    # target from the probe's clean (if dim) reading, no ladder walk needed.
    light, cam = FakeLight(), FakeCamera(start="1/250")
    result = _service(light, cam).calibrate(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw", start_shutter="1/250")
    assert set(result.channels) == {"R", "G", "B"}  # returning at all means every channel on target


def test_calibrate_aborts_as_under_at_the_probe_when_the_target_is_unreachable():
    # Aperture far too closed: even max LED at the slowest shutter (2 s) cannot reach the target.
    # That is plain arithmetic once R's k is measured — the run must abort right there ("under",
    # no preset is worth saving), before a single G/B capture is spent on a doomed solve.
    light, cam = FakeLight(), FakeCamera()
    with pytest.raises(CalibrationExposureError) as e:
        _calibrate(_service(light, cam, k_scale=0.02))
    assert e.value.status == "under" and e.value.channel == "R"
    assert not any(g or b for _r, g, b in light.history), "aborted at R's probe — G/B must never light"


def test_calibrate_aborts_as_over_at_the_probe_when_minimum_exposure_clips():
    # Aperture far too open: the fastest shutter with the LED at minimum still clips. Provably
    # unreachable → abort at the probe ("over"), symmetric to the under case.
    light, cam = FakeLight(), FakeCamera(start="1/250")
    with pytest.raises(CalibrationExposureError) as e:
        _service(light, cam, k_scale=3000.0).calibrate(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw", start_shutter="1/250")
    assert e.value.status == "over" and e.value.channel == "R"
    assert not any(g or b for _r, g, b in light.history), "aborted at R's probe — G/B must never light"


def test_deep_over_exposure_from_the_default_start_never_exhausts_the_probe():
    # The probe budget must cover the whole reachable range (ladder + LED), or a deeply-over scene
    # exhausts it mid-descent and raises "no signal … check the Scanlight is on" — the exact
    # opposite of what is happening. Both cases below did exactly that with the old 8-step budget.
    #
    # ~8 stops over (manual f/1.4 lens the body can't report, no film in the holder): within the
    # ladder's ~9-stop reach below the start, so with enough steps it CALIBRATES, on target.
    light, cam = FakeLight(), FakeCamera()
    result = _calibrate(_service(light, cam, k_scale=300.0))
    T = target_signal()
    assert all(abs(ch.signal - T) <= 0.06 * T for ch in result.channels.values())
    # ~11.6 stops over: beyond even minimum exposure — the clean "over" abort, never the
    # misleading no-signal RuntimeError.
    light, cam = FakeLight(), FakeCamera()
    with pytest.raises(CalibrationExposureError) as e:
        _calibrate(_service(light, cam, k_scale=3000.0))
    assert e.value.status == "over"


def test_calibrate_raises_only_when_a_channel_has_no_signal_at_all():
    # A dead LED / ROI off the base gives no signal even at max exposure — the one case that still
    # errors clearly (nothing can be calibrated), distinct from graceful over/under-exposure.
    light, cam = FakeLight(), FakeCamera()
    with pytest.raises(RuntimeError, match="no signal from the R channel"):
        _calibrate(_service(light, cam, k_scale=0.0))


def test_calibrate_clip_guard_pulls_the_led_down_below_clipping():
    # A bright sliver clips at the solved level; the guard lowers the LED until the base is clean.
    # This drives the demosaiced clip_fraction() check, which now feeds the linearity budget (its
    # ceiling is itself linearity-anchored via user_sat) — sized above MAX_LINEARITY_FRACTION, not
    # the stricter MAX_CLIP_FRACTION, so the guard has something to actually pull down here.
    light, cam = FakeLight(), FakeCamera()
    result = _calibrate(_service(light, cam, sliver=400))
    for ch in result.channels.values():
        assert ch.linearity_fraction <= MAX_LINEARITY_FRACTION
        assert ch.clip_fraction <= MAX_CLIP_FRACTION


def test_calibrate_measures_spread_matching_the_channel_responses():
    light, cam = FakeLight(), FakeCamera()
    result = _calibrate(_service(light, cam))
    # log2(760/250) ≈ 1.60 — the value that confirms one shutter can serve all three (< 2.7).
    assert result.spread_stops == pytest.approx(1.60, abs=0.05)
    assert result.spread_stops < 2.7


# ---- linearity limit vs. plateau: separately budgeted --------------------


def test_channel_delay_separates_the_calibration_shots():
    light, cam = FakeLight(), FakeCamera()
    log: list = []
    capture = cam.capture
    cam.capture = lambda *a, **k: (log.append("shot"), capture(*a, **k))[1]
    service = CalibrationService(
        light,
        cam,
        _make_demosaic(light, cam),
        source_clip=lambda *_a: (0.0, 0.0),
        sleep=lambda s: log.append(s) if s == 1.5 else None,
        shot_delay_s=1.5,
    )
    _calibrate(service)

    shots = log.count("shot")
    assert shots > 3 and log == ["shot"] + [1.5, "shot"] * (shots - 1)


def test_calibrate_survives_a_raw_source_reading_past_only_the_linearity_limit():
    # A body's calibrated linearity limit routinely undershoots true saturation, so a channel
    # sitting past it while never actually piling up must not false-abort a clean run (the bug a
    # shared budget created — see discussion #906 / PR #931 review).
    light, cam = FakeLight(), FakeCamera()
    service = CalibrationService(
        light,
        cam,
        _make_demosaic(light, cam),
        source_clip=lambda *_a: (MAX_LINEARITY_FRACTION * 0.5, 0.0),  # linearity only, no plateau
        sleep=lambda _s: None,
    )
    result = _calibrate(service)
    assert set(result.channels) == {"R", "G", "B"}  # completed without aborting


def test_calibrate_still_aborts_on_a_genuine_plateau_reading():
    # The plateau signal alone must still gate a hard abort — the split loosens the linearity
    # budget, it does not weaken real-clipping detection.
    light, cam = FakeLight(), FakeCamera()
    service = CalibrationService(
        light,
        cam,
        _make_demosaic(light, cam),
        source_clip=lambda *_a: (0.0, MAX_CLIP_FRACTION * 2),  # plateau only, over its own budget
        sleep=lambda _s: None,
    )
    with pytest.raises(CalibrationExposureError) as e:
        _calibrate(service)
    assert e.value.status == "over"


# ---- source-clip guard (fail-closed) --------------------------------------


def test_source_clip_reads_the_file_the_camera_actually_wrote():
    """The raw-Bayer clip check must be handed the path the camera returned (its own RAW suffix),
    not the stem we asked for — else the clip guard is silently disabled."""
    light, cam = FakeLight(), FakeCamera()
    seen: list[str] = []

    def record(path, _channel, _roi):
        seen.append(path)
        return 0.0, 0.0

    service = CalibrationService(light, cam, _make_demosaic(light, cam), source_clip=record, sleep=lambda _s: None)
    _calibrate(service)
    assert seen and all(p.endswith(".ARW") for p in seen), seen


def test_calibrate_fails_closed_when_the_raw_clip_check_errors(monkeypatch):
    light, cam = FakeLight(), FakeCamera()

    def unavailable(*_args):
        raise OSError("RAW decode failed")

    monkeypatch.setattr("negpy.infrastructure.capture.raw_demosaic.raw_channel_clip_fraction", unavailable)
    service = CalibrationService(light, cam, _make_demosaic(light, cam), sleep=lambda _s: None)
    with pytest.raises(RuntimeError, match="raw source-clip check failed") as caught:
        _calibrate(service)
    assert isinstance(caught.value.__cause__, OSError)


def test_calibrate_fails_closed_on_a_nonfinite_raw_clip_measurement():
    light, cam = FakeLight(), FakeCamera()
    service = CalibrationService(light, cam, _make_demosaic(light, cam), source_clip=lambda *_a: (np.nan, np.nan), sleep=lambda _s: None)
    with pytest.raises(RuntimeError, match="non-finite raw source-clip"):
        _calibrate(service)


# ---- metering helpers -----------------------------------------------------


def test_meter_base_is_p999_of_the_roi():
    plane = np.full((100, 100), 30000.0)
    plane.reshape(-1)[:5] = 65000.0  # 0.05 % bright — inside the top 0.1 % that p99.9 discards
    assert meter_base(plane, Roi(0, 0, 1, 1)) == pytest.approx(30000.0, abs=1.0)


def test_clip_fraction_counts_saturated_pixels():
    plane = np.zeros((100, 100))
    plane.reshape(-1)[:100] = 65500.0  # 1 % at/above saturation
    assert clip_fraction(plane, Roi(0, 0, 1, 1)) == pytest.approx(0.01, abs=1e-4)


# Real ladder as published by a Nikon D600 (issue #768): decimal seconds with the unit attached.
_D600 = tuple(
    f"{v}s"
    for v in (
        "0.0040",
        "0.0050",
        "0.0062",
        "0.0080",
        "0.0100",
        "0.0125",
        "0.0166",
        "0.0200",
        "0.0250",
        "0.0333",
        "0.0400",
        "0.0500",
        "0.0666",
        "0.0769",
        "0.1000",
        "0.1250",
        "0.1666",
        "0.2000",
        "0.2500",
        "0.3333",
        "0.4000",
        "0.5000",
        "0.6250",
        "0.7692",
        "1.0000",
        "1.3000",
        "1.6000",
        "2.0000",
    )
) + ("Bulb",)


def test_shutter_labels_may_carry_their_unit():
    """Nikon spells its ladder '0.4000s'. Every label failing to parse emptied the body's ladder,
    the fallback then wrote a Sony-spelled '0.4', and the D600 silently ignored it (issue #768)."""
    assert shutter_seconds("0.4000s") == pytest.approx(0.4)
    assert shutter_seconds("0.0666s") == pytest.approx(0.0666)
    assert shutter_seconds("2 sec") == pytest.approx(2.0)
    assert shutter_seconds("0.4") == pytest.approx(0.4)  # unchanged for bodies that omit it
    with pytest.raises(ValueError):
        shutter_seconds("Bulb")  # still dropped, not silently parsed


def test_a_nikon_ladder_survives_and_keeps_its_own_labels():
    ladder = usable_ladder(_D600)
    assert len(ladder) == len(_D600) - 1  # only "Bulb" is dropped
    assert _ladder_stops(ladder) == pytest.approx(1 / 3)  # third-stops, read off the body
    assert true_seconds("0.3333s", ladder) == pytest.approx(2 ** (-5 / 3), rel=0.01)

    # The start point must come from the body's own vocabulary — writing "0.4" onto a D600 is
    # exactly the bug: accepted by libgphoto2, ignored by the camera, "did not settle".
    _, shutter = normalize_start_point("100", "f/8", candidates=_D600)
    assert shutter in ladder and shutter.endswith("s")


# ---- single capture: R, G and B lit together ------------------------------


def _mixing_matrix(crosstalk):
    return np.array([[K[c] * (1.0 if c == j else crosstalk) for j in "RGB"] for c in "RGB"])


def test_solve_single_accounts_for_the_neighboring_leds():
    T = target_signal()
    m = _mixing_matrix(0.15)
    shutter, levels = _solve_single(m, T, SHUTTER_CANDIDATES)
    signals = m @ np.array(levels) * true_seconds(shutter, SHUTTER_CANDIDATES)
    assert signals == pytest.approx([T, T, T], rel=0.02)
    assert max(levels) <= PWM_MAX_SAFE
    # The independent solve at the same shutter overshoots once the three LEDs burn together.
    _shared_shutter, shared = _solve_shared(K, T, (shutter,))
    assert np.all(m @ np.array([shared[c] for c in "RGB"]) * true_seconds(shutter, SHUTTER_CANDIDATES) > 1.05 * T)


@pytest.mark.parametrize("crosstalk", [0.3, 0.5])  # a level under the LED floor, then a negative one
def test_solve_single_refuses_channels_that_no_level_in_range_balances(crosstalk):
    with pytest.raises(RuntimeError, match="overlap too much"):
        _solve_single(_mixing_matrix(crosstalk), target_signal(), SHUTTER_CANDIDATES)


def test_single_capture_calibration_puts_every_channel_on_target_in_one_exposure():
    light, cam = FakeLight(), FakeCamera()
    result = _service(light, cam, crosstalk=0.15).calibrate(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw", single_capture=True)
    T = target_signal()
    assert result.single_capture
    assert len(set(result.shutters)) == 1
    for ch in result.channels.values():
        assert ch.signal == pytest.approx(T, rel=0.06)
    assert light.history[-1] == result.levels  # verified with all three LEDs lit at the saved levels
    assert all(PWM_MIN_SINGLE <= level <= PWM_MAX for level in result.levels)


def test_triplet_calibration_is_not_marked_single_capture():
    light, cam = FakeLight(), FakeCamera()
    assert not _calibrate(_service(light, cam)).single_capture


def test_single_capture_calibration_aborts_as_under_when_the_target_is_unreachable():
    light, cam = FakeLight(), FakeCamera()
    with pytest.raises(CalibrationExposureError) as e:
        _service(light, cam, k_scale=0.02, crosstalk=0.15).calibrate(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw", single_capture=True)
    assert e.value.status == "under"


def test_single_capture_calibration_aborts_as_over_when_minimum_exposure_clips():
    light, cam = FakeLight(), FakeCamera()
    with pytest.raises(CalibrationExposureError) as e:
        _service(light, cam, k_scale=3000.0, crosstalk=0.15).calibrate(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw", single_capture=True)
    assert e.value.status == "over"


def test_single_capture_clip_guard_dims_the_three_leds_together():
    light, cam = FakeLight(), FakeCamera()
    result = _service(light, cam, crosstalk=0.15, sliver=60).calibrate(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw", single_capture=True)
    assert all(ch.clip_fraction <= MAX_CLIP_FRACTION and ch.linearity_fraction <= MAX_LINEARITY_FRACTION for ch in result.channels.values())


def test_single_capture_trim_recovers_the_channel_the_clip_guard_left_under():
    # Low LED levels read brighter than the linear solve expects, so two channels clip and
    # the guard dims all three.
    light, cam = FakeLight(), FakeCamera()
    result = _service(light, cam, k_scale=4.0, crosstalk=0.15, concave=0.8).calibrate(
        Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw", single_capture=True
    )
    T = target_signal()
    for ch in result.channels.values():
        assert ch.signal == pytest.approx(T, rel=0.08)
        assert ch.linearity_fraction <= MAX_LINEARITY_FRACTION


_LEAKY = np.array([[3478.27, 495.0, 215.79], [381.06, 4197.99, 1328.06], [95.32, 1008.46, 3999.8]])


def _brighter_together(m, together, *, concave=1.0, ceiling=65535):
    """A single-exposure run on mixing matrix `m` whose LEDs are `together` times brighter with all three lit than alone.
    Raw sites clip above `ceiling`, which can be a little before their average does. Returns the service and its shots."""
    light, cam, shots = FakeLight(), FakeCamera(), []

    def signal():
        lit = 255.0 * (np.array(light.last) / 255.0) ** concave * (together if all(light.last) else 1.0)
        return m @ lit * true_seconds(cam.last_shutter, SHUTTER_CANDIDATES)

    def demosaic(_path):
        shots.append((light.last, signal()))
        return np.broadcast_to(np.clip(signal(), 0, 65535), (16, 16, 3)).copy()

    def clip(_path, channel, _roi):
        return (1.0, 1.0) if signal()[channel] > ceiling else (0.0, 0.0)

    return CalibrationService(light, cam, demosaic, source_clip=clip, sleep=lambda _s: None), shots


def test_single_capture_trim_restores_a_channel_dimmed_while_another_still_clipped():
    # Blue leaks into green, so both clip on the first shot. Green is clean after one guard step, blue after two.
    service, shots = _brighter_together(_LEAKY, np.array([1.0, 1.0, 1.37]), ceiling=64000)
    result = service.calibrate(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw", single_capture=True)
    assert np.all(np.array([s for rgb, s in shots if all(rgb)][0])[1:] > 64000)
    for ch in result.channels.values():
        assert ch.signal == pytest.approx(target_signal(), rel=0.08)
        assert ch.clip_fraction == 0.0


def test_single_capture_keeps_its_best_shot_when_a_trim_clips_again():
    # Green solves to the LED floor, so the trim cannot lower it and it clips again.
    m = _LEAKY * np.array([[1.0], [3.0], [2.0]])
    service, shots = _brighter_together(m, np.array([1.0, 1.6, 1.3]), concave=0.85)
    result = service.calibrate(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw", single_capture=True)
    T = target_signal()
    assert all(0.8 * T <= ch.signal and ch.clip_fraction == 0.0 for ch in result.channels.values())
    assert min(ch.signal for ch in result.channels.values()) > shots[-1][1].min()


def test_single_capture_calibration_measures_the_sensor_unmix():
    light, cam = FakeLight(), FakeCamera()
    result = _service(light, cam, crosstalk=0.15).calibrate(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw", single_capture=True)
    levels = np.array([120.0, 60.0, 30.0])
    k = np.array([K[c] for c in "RGB"])
    mixed = k * (levels + 0.15 * (levels.sum() - levels))  # all three LEDs lit, as the fake sensor reads them
    unmixed = np.array(result.sensor_matrix).reshape(3, 3) @ mixed
    assert unmixed == pytest.approx(k * levels, rel=1e-6)


def test_triplet_calibration_measures_no_sensor_unmix():
    light, cam = FakeLight(), FakeCamera()
    assert _calibrate(_service(light, cam)).sensor_matrix is None


def test_a_dim_probe_gives_no_sensor_unmix():
    response = np.array([[1.0, 0.1, 0.04], [0.13, 1.0, 0.31], [0.04, 0.27, 1.0]])
    assert _sensor_matrix(response * MIN_PROFILE_SIGNAL * 2) is not None
    assert _sensor_matrix(response * MIN_PROFILE_SIGNAL * 0.5) is None


def test_sensor_response_measures_each_led_alone():
    light, cam = FakeLight(), FakeCamera()
    response = _service(light, cam, crosstalk=0.15).measure_sensor_response(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw")
    mixing = response / np.diag(response)
    k = np.array([K[c] for c in "RGB"])
    assert mixing == pytest.approx(np.where(np.eye(3, dtype=bool), 1.0, 0.15 * k[:, None] / k[None, :]), rel=1e-6)
    assert all(sum(1 for level in color if level) == 1 for color in light.history)
    assert light.last == (0, 0, 0)


def test_sensor_response_raises_a_dim_probe_toward_the_target():
    # The start point reads far under target, so each probe is shot again brighter.
    light, cam = FakeLight(), FakeCamera()
    response = _service(light, cam, k_scale=0.3).measure_sensor_response(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw")
    T = target_signal()
    assert np.all(np.diag(response) > 0.4 * T) and np.all(np.diag(response) < T)


def test_sensor_response_survives_a_start_point_that_clips():
    light, cam = FakeLight(), FakeCamera()
    response = _service(light, cam, k_scale=40.0).measure_sensor_response(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw")
    assert np.all(np.diag(response) > MIN_PROFILE_SIGNAL) and response.max() < 65535


def test_sensor_response_refuses_a_light_too_dim_to_measure():
    light, cam = FakeLight(), FakeCamera()
    with pytest.raises(RuntimeError, match="too dim"):
        _service(light, cam, k_scale=0.0005).measure_sensor_response(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw")


def test_scan_ladder_keeps_a_body_inside_the_built_in_span():
    assert scan_ladder(["1/8000", "Bulb", " 1/60 ", "1/250", "30", "2", "1/0"]) == ("1/250", "1/60", "2")


_NIKON_THIRDS = [f"{1 / d:.4f}s" for d in (1000, 800, 640, 500, 250, 125, 60, 30, 15, 13, 8, 4)] + [
    f"{s:.4f}s" for s in (0.3, 0.4, 1, 1.3, 2.5, 30)
]
_NIKON_HALVES = [f"{1 / d:.4f}s" for d in (1000, 750, 500, 350, 250, 180, 125, 90, 60, 45, 30)] + [f"{s:.4f}s" for s in (0.7, 1.5)]


def test_shutter_display_shows_a_decimal_ladder_as_the_camera_marks_it():
    from negpy.services.capture.calibration import shutter_displays

    assert shutter_displays(_NIKON_THIRDS) == [
        "1/1000", "1/800", "1/640", "1/500", "1/250", "1/125", "1/60", "1/30", "1/15", "1/13", "1/8", "1/4",
        '0.3"', '0.4"', '1"', '1.3"', '2.5"', '30"',
    ]  # fmt: skip
    assert shutter_displays(_NIKON_HALVES) == [
        "1/1000", "1/750", "1/500", "1/350", "1/250", "1/180", "1/125", "1/90", "1/60", "1/45", "1/30", '0.7"', '1.5"',
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("label", "shown"),
    [
        ("1/30", "1/30"),
        ("1/2", "1/2"),
        ("4/10", '0.4"'),
        ("0.4", '0.4"'),
        ("1", '1"'),
        ("0.0013s", "1/800"),
        ("Bulb", "Bulb"),
        ("1/0", "1/0"),
        ("", ""),
    ],
)
def test_shutter_display_of_one_label(label, shown):
    from negpy.services.capture.calibration import shutter_display

    assert shutter_display(label) == shown


def test_a_sensor_measuring_triplet_run_solves_as_trichrome_and_measures_the_unmix():
    plain = _calibrate(_service(FakeLight(), FakeCamera(), crosstalk=0.15))
    light, cam = FakeLight(), FakeCamera()
    result = _service(light, cam, crosstalk=0.15).calibrate(Roi(0, 0, 1, 1), "/tmp/_negpy_cal.raw", measure_sensor=True)
    assert (result.levels, result.shutters, result.single_capture) == (plain.levels, plain.shutters, False)
    levels = np.array([120.0, 60.0, 30.0])
    k = np.array([K[c] for c in "RGB"])
    mixed = k * (levels + 0.15 * (levels.sum() - levels))  # a Blend frame: each LED alone, added up on the sensor
    unmixed = np.array(result.sensor_matrix).reshape(3, 3) @ mixed
    assert unmixed == pytest.approx(k * levels, rel=1e-6)
