from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import negpy.features.geometry.batch_autocrop as batch_autocrop
from negpy.features.geometry.batch_autocrop import (
    CropEvidence,
    _inset_rect_by_border,
    _map_rect_between_rotations,
    _pixel_roi,
    _resolve_border,
    _roll_border,
    _top_edge_slope,
    add_uniform_safety_border,
    build_roll_template,
    detect_crop_candidate,
    resolve_roll_crops,
)


_LANDSCAPE_SHAPE = (1000, 1000)


def _evidence(
    key: str,
    *,
    canvas_shape: tuple[int, int] = _LANDSCAPE_SHAPE,
    roi: tuple[int, int, int, int] | None = (100, 900, 100, 900),
    correction_angle: float = 1.0,
    confidence: float = 0.9,
    target_ratio: str = "3:2",
    supported_sides: frozenset[str] = frozenset({"left", "right"}),
    supported_corners: frozenset[str] = frozenset(),
    geometry_score: float = 0.8,
    border: tuple[float, ...] = (),
    bright_border: tuple[float, ...] = (),
    rebate_trim: float = 1.0,
    angle_confident: bool = False,
    vertical_edge_profile: np.ndarray | None = None,
    vertical_edge_contrast: float | None = None,
    fallback_roi: tuple[int, int, int, int] | None = None,
    reason: str = "",
) -> CropEvidence:
    profile = np.empty(0, dtype=np.float32) if vertical_edge_profile is None else np.asarray(vertical_edge_profile, dtype=np.float32)
    profile_contrast = float(np.max(profile)) if vertical_edge_contrast is None and profile.size else float(vertical_edge_contrast or 0.0)
    return CropEvidence(
        key=key,
        canvas_shape=canvas_shape,
        roi=roi,
        correction_angle=correction_angle,
        confidence=confidence,
        target_ratio=target_ratio,
        supported_sides=supported_sides,
        supported_corners=supported_corners,
        geometry_score=geometry_score,
        border=border,
        bright_border=bright_border,
        rebate_trim=rebate_trim,
        angle_confident=angle_confident,
        vertical_edge_contrast=profile_contrast,
        vertical_edge_profile=profile,
        fallback_roi=fallback_roi,
        reason=reason,
    )


def _trusted_roll(
    angles: tuple[float, float, float] = (0.9, 1.0, 1.1),
) -> list[CropEvidence]:
    return [_evidence(f"trusted-{index}", correction_angle=angle) for index, angle in enumerate(angles)]


def _resolved_by_key(evidence: list[CropEvidence]) -> dict[str, object]:
    return {item.key: item for item in resolve_roll_crops(evidence, safety_border=0.0)}


def test_roll_template_rejects_width_and_angle_outlier_deterministically() -> None:
    evidence = [
        _evidence("frame-a", roi=(100, 900, 100, 900), correction_angle=0.9),
        _evidence("frame-b", roi=(100, 900, 105, 905), correction_angle=1.0),
        _evidence("frame-c", roi=(100, 900, 95, 895), correction_angle=1.1),
        _evidence("frame-d", roi=(100, 900, 100, 900), correction_angle=1.0),
        _evidence("outlier", roi=(250, 750, 300, 700), correction_angle=6.0),
    ]

    forward_template = build_roll_template(evidence)
    reverse_template = build_roll_template(list(reversed(evidence)))

    assert forward_template is not None
    assert reverse_template == forward_template
    assert forward_template.sample_count == 4
    assert forward_template.width == pytest.approx(0.8)
    assert forward_template.correction_angle == pytest.approx(1.0)

    forward_results = resolve_roll_crops(evidence, safety_border=0.0)
    reverse_results = resolve_roll_crops(list(reversed(evidence)), safety_border=0.0)
    assert [item.key for item in forward_results] == [item.key for item in evidence]
    assert [item.key for item in reverse_results] == [item.key for item in reversed(evidence)]
    assert {item.key: item for item in reverse_results} == {item.key: item for item in forward_results}


def test_short_detection_expands_to_roll_width_from_supported_left_edge() -> None:
    short = _evidence(
        "short",
        roi=(100, 900, 150, 870),
        supported_sides=frozenset({"left"}),
    )

    resolved = _resolved_by_key([*_trusted_roll(), short])["short"]

    assert resolved.crop_rect == pytest.approx((0.15, 0.1, 0.95, 0.9))
    assert resolved.calibrated is True


def test_weak_frame_resolves_from_profile_edges_near_roll_template() -> None:
    profile = np.zeros(101, dtype=np.float32)
    profile[10] = 1.0
    profile[90] = 1.0
    weak = _evidence(
        "weak-profile",
        roi=None,
        correction_angle=0.0,
        confidence=0.0,
        supported_sides=frozenset(),
        geometry_score=0.0,
        vertical_edge_profile=profile,
        reason="no_consensus",
    )

    resolved = _resolved_by_key([*_trusted_roll(), weak])["weak-profile"]

    expected = _map_rect_between_rotations((0.1, 0.1, 0.9, 0.9), _LANDSCAPE_SHAPE, 0.0, 1.0)
    assert resolved.crop_rect == pytest.approx(expected, abs=6e-4)
    assert resolved.correction_angle == pytest.approx(1.0)
    assert resolved.confidence == pytest.approx(0.55)
    assert resolved.calibrated is True


def test_weak_frame_without_profile_edges_abstains() -> None:
    weak = _evidence(
        "no-edges",
        roi=None,
        confidence=0.0,
        supported_sides=frozenset(),
        geometry_score=0.0,
        vertical_edge_profile=np.zeros(101, dtype=np.float32),
        reason="no_consensus",
    )

    assert "no-edges" not in _resolved_by_key([*_trusted_roll(), weak])


def test_near_flat_noise_profile_abstains_even_with_a_valid_template() -> None:
    rng = np.random.default_rng(17)
    noise = np.clip(0.5 + rng.normal(0.0, 1e-5, (200, 300, 3)), 0.0, 1.0).astype(np.float32)
    weak = detect_crop_candidate("near-flat", noise)

    assert weak.roi is None
    assert weak.vertical_edge_contrast < 0.06
    assert "near-flat" not in _resolved_by_key([*_trusted_roll(), weak])


def test_a_frame_with_no_film_box_still_reports_its_border(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Holders the film detector cannot read at all contributed no border samples, so a
    # roll made of them never reached the five-sample minimum and no frame was inset --
    # the whole roll kept its border. Reading the edges needs the frame, not a box.
    monkeypatch.setattr(
        batch_autocrop,
        "detect_film_bounds_with_confidence",
        lambda _image: SimpleNamespace(
            roi=None,
            correction_angle=0.0,
            confidence=0.0,
            supported_sides=frozenset(),
            supported_corners=frozenset(),
            evidence_sources=(),
            geometry_score=0.0,
            vertical_edge_contrast=0.0,
            vertical_edge_profile=np.zeros(600, dtype=np.float32),
        ),
    )
    image = np.full((400, 600, 3), 0.30, dtype=np.float32)
    image[:12, :, :] = 0.0  # opaque holder stripe along the top

    evidence = detect_crop_candidate("no-box", image)

    assert evidence.roi is None
    assert evidence.reason == "no_consensus"
    assert len(evidence.border) == len(batch_autocrop.BORDER_SIDES)
    assert evidence.border[0] > 0.0
    assert evidence.fallback_roi is not None


# A 3:2 canvas whose only border is a left-hand strip, so the inset alone lands on the
# target ratio and the crop is the border measurement rather than the ratio correction.
_BORDERLESS_SHAPE = (1000, 1600)
_BORDERLESS_BORDER = (0.0, 0.0, 0.0625, 0.0)


def _borderless_roll(count: int = 6) -> list[CropEvidence]:
    """A roll on which the film detector abstained everywhere, borders still measured."""
    return [
        _evidence(
            f"borderless-{index}",
            canvas_shape=_BORDERLESS_SHAPE,
            roi=None,
            fallback_roi=(0, 1000, 0, 1600),
            correction_angle=0.0,
            confidence=0.0,
            supported_sides=frozenset(),
            geometry_score=0.0,
            border=_BORDERLESS_BORDER,
            reason="no_consensus",
        )
        for index in range(count)
    ]


def test_a_roll_with_no_film_box_anywhere_crops_from_its_measured_borders() -> None:
    # Film that overfills the sensor leaves no bed to read a box against, so every frame
    # abstains. Auto Crop All used to build no template and return nothing at all, while
    # single-frame Auto Crop cropped each of the same frames from its threshold box.
    resolved = _resolved_by_key(_borderless_roll())

    assert len(resolved) == 6
    first = resolved["borderless-0"]
    assert first.calibrated is True
    assert first.confidence < batch_autocrop._TRUSTED_CONFIDENCE
    assert first.crop_rect == pytest.approx((0.0625, 0.0, 1.0, 1.0), abs=2e-3)


def test_a_borderless_roll_keeps_the_frames_it_could_not_measure_consistent() -> None:
    roll = _borderless_roll()
    template = build_roll_template(roll)

    assert template is not None
    assert template.from_fallback is True
    assert template.sample_count == 6
    assert template.border == pytest.approx(_BORDERLESS_BORDER)


def test_a_roll_whose_threshold_box_is_itself_a_crop_abstains() -> None:
    # A portrait slide inside a landscape capture: no frame finds a film box, and the
    # threshold box encloses the slide rather than the frame. Taking it would crop to
    # whatever the threshold happened to enclose, so the roll gets no template at all.
    roll = [
        _evidence(
            f"inset-{index}",
            roi=None,
            fallback_roi=(20, 980, 220, 980),
            confidence=0.0,
            supported_sides=frozenset(),
            geometry_score=0.0,
            reason="no_consensus",
        )
        for index in range(6)
    ]

    assert build_roll_template(roll) is None
    assert _resolved_by_key(roll) == {}


def test_a_fallback_box_is_ignored_when_the_roll_has_a_real_template() -> None:
    # The threshold box is nearly the whole frame, so preferring it over the edge-profile
    # route would hand a weak frame the full canvas instead of the roll's geometry.
    weak = _evidence(
        "weak",
        roi=None,
        fallback_roi=(0, 1000, 0, 1000),
        confidence=0.0,
        supported_sides=frozenset(),
        geometry_score=0.0,
        vertical_edge_profile=np.zeros(101, dtype=np.float32),
        reason="no_consensus",
    )

    resolved = _resolved_by_key([*_trusted_roll(), weak])

    assert build_roll_template([*_trusted_roll(), weak]).from_fallback is False
    assert "weak" not in resolved


def _one_trusted_roll(count: int) -> list[CropEvidence]:
    """One trusted frame with a small box, and frames with no film box whose threshold box is the whole frame."""
    trusted = _evidence("small-box", roi=(300, 700, 100, 700), fallback_roi=(0, 1000, 0, 1000))
    weak = [
        _evidence(
            f"weak-{index}",
            roi=None,
            fallback_roi=(0, 1000, 0, 1000),
            confidence=0.0,
            supported_sides=frozenset(),
            geometry_score=0.0,
            vertical_edge_profile=np.zeros(101, dtype=np.float32),
            reason="no_consensus",
        )
        for index in range(count - 1)
    ]
    return [trusted, *weak]


def test_one_trusted_frame_does_not_make_the_roll_template() -> None:
    roll = _one_trusted_roll(6)

    template = build_roll_template(roll)
    resolved = _resolved_by_key(roll)

    assert template is not None and template.from_fallback is True
    assert resolved["weak-0"].crop_rect == pytest.approx((0.0, 0.0, 1.0, 1.0), abs=2e-3)


def test_two_trusted_frames_make_the_roll_template() -> None:
    roll = [*_one_trusted_roll(6), _evidence("second", roi=(300, 700, 100, 700))]

    assert build_roll_template(roll).from_fallback is False


def test_a_group_of_two_frames_keeps_its_one_trusted_frame() -> None:
    template = build_roll_template(_one_trusted_roll(2))

    assert template is not None and template.from_fallback is False


def test_post_deskew_abstention_does_not_inherit_initial_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = np.zeros(300, dtype=np.float32)
    initial = SimpleNamespace(
        roi=(20, 180, 30, 270),
        correction_angle=2.0,
        confidence=0.9,
        supported_sides=frozenset({"top", "right", "bottom", "left"}),
        supported_corners=frozenset({"top_left"}),
        evidence_sources=("adaptive-dark",),
        geometry_score=0.9,
        vertical_edge_contrast=0.8,
        vertical_edge_profile=profile,
    )
    final = SimpleNamespace(
        roi=None,
        correction_angle=0.0,
        confidence=0.0,
        supported_sides=frozenset(),
        supported_corners=frozenset(),
        evidence_sources=(),
        geometry_score=0.0,
        vertical_edge_contrast=0.0,
        vertical_edge_profile=profile,
    )
    detections = iter((initial, final))
    monkeypatch.setattr(batch_autocrop, "detect_film_bounds_with_confidence", lambda _image: next(detections))
    monkeypatch.setattr(
        batch_autocrop,
        "measure_film_border",
        lambda *_args, **_kwargs: pytest.fail("fallback geometry must not be assigned trusted confidence"),
    )

    evidence = detect_crop_candidate("deskew-failed", np.ones((200, 300, 3), dtype=np.float32))

    assert evidence.roi is None
    assert evidence.confidence == 0.0
    assert evidence.correction_angle == pytest.approx(2.0)
    assert evidence.reason == "deskew_no_consensus"


def test_portrait_detection_and_resolution_abstain_before_detector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_detector(_image: np.ndarray) -> None:
        pytest.fail("portrait input should not reach the landscape film detector")

    monkeypatch.setattr(
        batch_autocrop,
        "detect_film_bounds_with_confidence",
        unexpected_detector,
    )
    portrait = detect_crop_candidate(
        "portrait",
        np.zeros((120, 80, 3), dtype=np.float32),
    )

    assert portrait.roi is None
    assert portrait.confidence == 0.0
    assert portrait.reason == "unsupported_orientation"

    # It takes no part in the roll, but it does not go uncropped: batch abstaining where
    # single-frame Auto reads the frame would leave batch the worse of the two.
    resolved = _resolved_by_key([*_trusted_roll(), portrait])["portrait"]
    assert resolved.calibrated is False
    assert resolved.correction_angle == 0.0


def test_a_portrait_frame_resolves_even_without_a_roll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An all-portrait selection builds no template at all, and the frame still has its own crop.
    monkeypatch.setattr(batch_autocrop, "get_autocrop_coords", lambda *_a, **_k: (10, 110, 5, 75))
    portrait = detect_crop_candidate("only", np.zeros((120, 80, 3), dtype=np.float32))

    resolved = resolve_roll_crops([portrait])

    assert [crop.key for crop in resolved] == ["only"]
    assert resolved[0].crop_rect == pytest.approx((5 / 80, 10 / 120, 75 / 80, 110 / 120))


def test_a_portrait_frame_the_detector_cannot_read_still_abstains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(batch_autocrop, "get_autocrop_coords", lambda *_a, **_k: (0, 0, 0, 0))
    portrait = detect_crop_candidate("blank", np.zeros((120, 80, 3), dtype=np.float32))

    assert resolve_roll_crops([*_trusted_roll(), portrait]) != []
    assert "blank" not in _resolved_by_key([*_trusted_roll(), portrait])


def test_safety_border_uses_equal_one_percent_padding_or_common_edge_limit() -> None:
    unconstrained = (100, 900, 200, 1800)
    assert add_uniform_safety_border(unconstrained, (1000, 2000)) == (
        90,
        910,
        190,
        1810,
    )

    edge_limited = (4, 900, 20, 1900)
    padded = add_uniform_safety_border(edge_limited, (1000, 2000))
    assert padded == (0, 904, 16, 1904)
    assert (
        edge_limited[0] - padded[0],
        padded[1] - edge_limited[1],
        edge_limited[2] - padded[2],
        padded[3] - edge_limited[3],
    ) == (4, 4, 4, 4)


def test_divergent_frame_maps_crop_before_using_roll_median_angle() -> None:
    divergent = _evidence(
        "divergent-angle",
        correction_angle=4.0,
        supported_sides=frozenset({"left"}),
    )

    resolved = _resolved_by_key([*_trusted_roll(), divergent])["divergent-angle"]

    expected = _map_rect_between_rotations((0.1, 0.1, 0.9, 0.9), _LANDSCAPE_SHAPE, 4.0, 1.0)
    assert resolved.crop_rect == pytest.approx(expected, abs=6e-4)
    assert resolved.correction_angle == pytest.approx(1.0)
    assert resolved.calibrated is True


def test_rotation_mapping_quantizes_half_open_bounds_outward() -> None:
    shape = (101, 203)
    source_roi = (10, 101, 99, 184)
    source_rect = (source_roi[2] / 203, source_roi[0] / 101, source_roi[3] / 203, source_roi[1] / 101)

    mapped = _map_rect_between_rotations(source_rect, shape, 0.0, 4.144)

    assert _pixel_roi(mapped, shape) == (4, 101, 96, 188)


def test_roll_templates_do_not_mix_different_target_ratios() -> None:
    three_two = _trusted_roll()
    four_three = _evidence(
        "four-three",
        roi=(100, 900, 145, 855),
        target_ratio="4:3",
    )

    resolved = _resolved_by_key([*three_two, four_three])["four-three"]

    assert resolved.crop_rect == pytest.approx((0.145, 0.1, 0.855, 0.9))


def test_resolved_rect_preserves_half_open_coordinates_when_normalized() -> None:
    evidence = _evidence(
        "exclusive",
        canvas_shape=(101, 203),
        roi=(7, 97, 11, 199),
        correction_angle=0.25,
    )

    resolved = _resolved_by_key([evidence])["exclusive"]

    assert resolved.crop_rect == pytest.approx((11 / 203, 7 / 101, 199 / 203, 97 / 101))
    assert (resolved.crop_rect[2] - resolved.crop_rect[0]) * 203 == pytest.approx(188)
    assert (resolved.crop_rect[3] - resolved.crop_rect[1]) * 101 == pytest.approx(90)


_NAN = float("nan")


def test_roll_border_medians_each_side_and_outvotes_a_wild_frame() -> None:
    evidence = [_evidence(f"f{index}", border=(0.01, 0.02, 0.015, 0.012)) for index in range(5)]
    evidence.append(_evidence("wild", border=(0.30, 0.30, 0.30, 0.30)))

    border, samples = _roll_border(evidence)

    assert samples == 6
    assert border == pytest.approx((0.01, 0.02, 0.015, 0.012))


def test_roll_border_excludes_abstaining_sides_rather_than_counting_them_as_zero() -> None:
    evidence = [_evidence(f"f{index}", border=(0.01, 0.02, 0.015, 0.012)) for index in range(5)]
    evidence.append(_evidence("partial", border=(_NAN, 0.9, 0.015, 0.012)))

    border, samples = _roll_border(evidence)

    assert border[0] == pytest.approx(0.01)  # the 5 frames that measured it, not 6 with a zero
    assert samples == 6


def test_roll_border_requires_a_minimum_sample_count() -> None:
    evidence = [_evidence(f"f{index}", border=(0.01, 0.02, 0.015, 0.012)) for index in range(4)]

    assert _roll_border(evidence) == ((), 4)


def test_roll_border_gates_each_side_on_its_own_sample_count() -> None:
    # One thinly measured side used to discard the other three, leaving the whole roll
    # untrimmed. Seen on a roll where only 3 frames read the right edge.
    evidence = [_evidence(f"f{index}", border=(0.01, 0.02, 0.015, _NAN)) for index in range(5)]
    evidence.extend(_evidence(f"r{index}", border=(0.01, 0.02, 0.015, 0.012)) for index in range(3))

    border, _ = _roll_border(evidence)

    assert border[:3] == pytest.approx((0.01, 0.02, 0.015))
    assert np.isnan(border[3])


def test_a_side_no_one_measured_trims_nothing() -> None:
    resolved = _resolve_border((_NAN, 0.02, 0.015, 0.012), (_NAN, 0.02, 0.015, 0.012))

    assert resolved[0] == 0.0
    assert resolved[1] == pytest.approx(0.02)


def test_frame_border_wins_over_the_roll_median() -> None:
    # How much bed the detector leaves inside the film box varies per frame, so a
    # frame that measured its own border must not be overridden by the roll.
    own = (0.05, 0.02, 0.015, 0.012)

    assert _resolve_border(own, (0.01, 0.02, 0.015, 0.012)) == pytest.approx(own)


def test_abstaining_side_falls_back_to_the_roll_median() -> None:
    resolved = _resolve_border((_NAN, 0.02, 0.015, 0.012), (0.01, 0.09, 0.09, 0.09))

    assert resolved[0] == pytest.approx(0.01)
    assert resolved[1] == pytest.approx(0.02)


def test_no_roll_border_means_no_trim() -> None:
    assert _resolve_border((0.05, 0.02, 0.015, 0.012), ()) == ()


def test_a_roll_too_short_to_pool_trims_by_the_brightness_measurement() -> None:
    resolved = _resolve_border((0.005, 0.006, 0.037, 0.052), (), (0.0, _NAN, 0.036, 0.053))

    assert resolved == pytest.approx((0.0, 0.0, 0.036, 0.053))


def test_a_lone_bright_side_trims_nothing() -> None:
    assert _resolve_border((0.0, 0.003, 0.007, 0.027), (), (0.0, _NAN, 0.0, 0.027)) == ()


def test_a_short_roll_reading_no_brightness_anywhere_trims_nothing() -> None:
    assert _resolve_border((0.0, 0.003, 0.007, 0.027), (), (0.0, 0.0, 0.0, 0.0)) == ()


def test_a_pooled_roll_ignores_the_brightness_measurement() -> None:
    own = (0.01, 0.02, 0.015, 0.012)

    assert _resolve_border(own, (0.03, 0.03, 0.03, 0.03), (0.0, 0.0, 0.0, 0.0)) == pytest.approx(own)


def test_one_frame_trims_its_rebate_without_a_roll_to_pool() -> None:
    evidence = [_evidence("only", border=(0.0, 0.0, 0.02, 0.02), bright_border=(0.0, 0.0, 0.02, 0.02))]

    x1, _, x2, _ = _resolved_by_key(evidence)["only"].crop_rect

    assert x1 > 0.1 and x2 < 0.9


def test_border_inset_trims_each_side_as_a_fraction_of_the_film_box() -> None:
    inset = _inset_rect_by_border((0.1, 0.1, 0.9, 0.9), (0.25, 0.125, 0.5, 0.25))

    assert inset == pytest.approx((0.5, 0.3, 0.7, 0.8))


def test_border_inset_keeps_the_rect_when_it_would_collapse() -> None:
    rect = (0.1, 0.1, 0.9, 0.9)

    assert _inset_rect_by_border(rect, (0.6, 0.6, 0.1, 0.1)) == rect


def test_resolved_crop_trims_the_rebate_when_the_roll_measured_one() -> None:
    evidence = [_evidence(f"f{index}", border=(0.02, 0.02, 0.02, 0.02)) for index in range(6)]

    x1, y1, x2, y2 = _resolved_by_key(evidence)["f0"].crop_rect

    assert x1 > 0.1 and y1 > 0.1
    assert x2 < 0.9 and y2 < 0.9


def test_resolved_crop_passes_through_untouched_without_a_roll_border() -> None:
    resolved = _resolved_by_key(_trusted_roll())["trusted-0"]

    assert resolved.crop_rect == pytest.approx((0.1, 0.1, 0.9, 0.9))


def _trimmed_roll(rebate_trim: float) -> tuple[float, float, float, float]:
    evidence = [_evidence(f"f{index}", border=(0.02, 0.02, 0.02, 0.02), rebate_trim=rebate_trim) for index in range(6)]
    return _resolved_by_key(evidence)["f0"].crop_rect


def test_rebate_trim_zero_keeps_the_whole_film_box() -> None:
    assert _trimmed_roll(0.0) == pytest.approx((0.1, 0.1, 0.9, 0.9))


def test_rebate_trim_cuts_further_the_higher_it_goes() -> None:
    full, over = _trimmed_roll(1.0), _trimmed_roll(1.5)

    assert over[0] > full[0] > 0.1
    assert over[2] < full[2] < 0.9


def _tilted_film_box(angle: float) -> np.ndarray:
    from negpy.features.geometry.logic import apply_fine_rotation

    box = np.full((400, 600), 0.2, dtype=np.float32)
    box[100:300, 50:550] = 0.9
    return apply_fine_rotation(box, angle) if angle else box


@pytest.mark.parametrize("tilt", [-0.7, -0.3, 0.0, 0.4, 1.0])
def test_top_edge_slope_returns_the_correction_that_levels_the_edge(tilt: float) -> None:
    # The fit is added to the consensus angle, so a frame tilted by `tilt` must measure
    # -tilt. Both signs pinned: a flipped convention doubles the error.
    assert _top_edge_slope(_tilted_film_box(tilt), (100, 300, 50, 550)) == pytest.approx(-tilt, abs=0.05)


def test_top_edge_slope_abstains_when_no_edge_reads_straight() -> None:
    noise = np.asarray(np.random.default_rng(7).random((400, 600)), dtype=np.float32)

    assert _top_edge_slope(noise, (100, 300, 50, 550)) is None


def test_top_edge_slope_abstains_on_a_flat_band_rather_than_reporting_zero() -> None:
    assert _top_edge_slope(np.ones((400, 600), dtype=np.float32), (100, 300, 50, 550)) is None


def test_detect_candidate_takes_the_edge_fit_as_the_whole_angle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The fit reads the film's own top edge on the unrotated frame, so it returns the whole
    # angle rather than a residual on the contour's. Adding the two double-counted the
    # tilt; this box really is 0.3 off, and 0.3 is the answer whatever the contour guessed.
    profile = np.zeros(600, dtype=np.float32)
    detection = SimpleNamespace(
        roi=(100, 300, 50, 550),
        correction_angle=0.2,
        confidence=0.9,
        supported_sides=frozenset({"top", "right", "bottom", "left"}),
        supported_corners=frozenset({"top_left"}),
        evidence_sources=("adaptive-dark",),
        geometry_score=0.9,
        vertical_edge_contrast=0.8,
        vertical_edge_profile=profile,
    )
    monkeypatch.setattr(batch_autocrop, "detect_film_bounds_with_confidence", lambda _image: detection)
    monkeypatch.setattr(batch_autocrop, "apply_fine_rotation", lambda image, _angle: image)
    monkeypatch.setattr(batch_autocrop, "_trim_opaque_border", lambda _lum, roi: roi)
    monkeypatch.setattr(batch_autocrop, "measure_film_border", lambda *_a, **_k: dict.fromkeys(batch_autocrop.BORDER_SIDES, 0.0))
    monkeypatch.setattr(batch_autocrop, "_edge_fit", lambda _image: None)

    evidence = detect_crop_candidate("fitted", np.repeat(_tilted_film_box(-0.3)[:, :, None], 3, axis=2))

    assert evidence.angle_confident is True
    assert evidence.correction_angle == pytest.approx(0.3, abs=0.05)  # the tilt the box actually has


def test_detect_candidate_keeps_the_contour_angle_when_the_fit_disagrees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Agreement is what confirms the angle. Past _MAX_EDGE_FIT_DELTA one of the two is
    # reading something that is not the film edge, so the fit is not adopted and nothing
    # is called confirmed -- the roll gets its usual say over an unconfirmed angle.
    profile = np.zeros(600, dtype=np.float32)
    detection = SimpleNamespace(
        roi=(100, 300, 50, 550),
        correction_angle=2.0,
        confidence=0.9,
        supported_sides=frozenset({"top", "right", "bottom", "left"}),
        supported_corners=frozenset({"top_left"}),
        evidence_sources=("adaptive-dark",),
        geometry_score=0.9,
        vertical_edge_contrast=0.8,
        vertical_edge_profile=profile,
    )
    monkeypatch.setattr(batch_autocrop, "detect_film_bounds_with_confidence", lambda _image: detection)
    monkeypatch.setattr(batch_autocrop, "apply_fine_rotation", lambda image, _angle: image)
    monkeypatch.setattr(batch_autocrop, "_trim_opaque_border", lambda _lum, roi: roi)
    monkeypatch.setattr(batch_autocrop, "measure_film_border", lambda *_a, **_k: dict.fromkeys(batch_autocrop.BORDER_SIDES, 0.0))
    monkeypatch.setattr(batch_autocrop, "_edge_fit", lambda _image: None)

    evidence = detect_crop_candidate("mismatched", np.repeat(_tilted_film_box(-0.3)[:, :, None], 3, axis=2))

    assert evidence.angle_confident is False
    assert evidence.correction_angle == pytest.approx(2.0)


def test_detect_candidate_takes_the_four_edge_fit_over_the_contour_angle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = np.zeros(600, dtype=np.float32)
    detection = SimpleNamespace(
        roi=(100, 300, 50, 550),
        correction_angle=0.0,
        confidence=0.9,
        supported_sides=frozenset({"top", "right", "bottom", "left"}),
        supported_corners=frozenset({"top_left"}),
        evidence_sources=("adaptive-dark",),
        geometry_score=0.9,
        vertical_edge_contrast=0.8,
        vertical_edge_profile=profile,
    )
    monkeypatch.setattr(batch_autocrop, "detect_film_bounds_with_confidence", lambda _image: detection)
    monkeypatch.setattr(batch_autocrop, "apply_fine_rotation", lambda image, _angle: image)
    monkeypatch.setattr(batch_autocrop, "_trim_opaque_border", lambda _lum, roi: roi)
    monkeypatch.setattr(batch_autocrop, "measure_film_border", lambda *_a, **_k: dict.fromkeys(batch_autocrop.BORDER_SIDES, 0.0))
    monkeypatch.setattr(batch_autocrop, "_edge_fit", lambda _image: 1.25)

    evidence = detect_crop_candidate("four-edge", np.ones((400, 600, 3), dtype=np.float32))

    assert evidence.angle_confident is True
    assert evidence.correction_angle == pytest.approx(1.25)


def test_an_agreeing_top_edge_fit_skips_the_four_edge_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = np.zeros(600, dtype=np.float32)
    detection = SimpleNamespace(
        roi=(100, 300, 50, 550),
        correction_angle=0.2,
        confidence=0.9,
        supported_sides=frozenset({"top", "right", "bottom", "left"}),
        supported_corners=frozenset({"top_left"}),
        evidence_sources=("adaptive-dark",),
        geometry_score=0.9,
        vertical_edge_contrast=0.8,
        vertical_edge_profile=profile,
    )
    monkeypatch.setattr(batch_autocrop, "detect_film_bounds_with_confidence", lambda _image: detection)
    monkeypatch.setattr(batch_autocrop, "apply_fine_rotation", lambda image, _angle: image)
    monkeypatch.setattr(batch_autocrop, "_trim_opaque_border", lambda _lum, roi: roi)
    monkeypatch.setattr(batch_autocrop, "measure_film_border", lambda *_a, **_k: dict.fromkeys(batch_autocrop.BORDER_SIDES, 0.0))
    monkeypatch.setattr(batch_autocrop, "_edge_fit", lambda _image: pytest.fail("an agreed angle must not pay for the fit"))

    evidence = detect_crop_candidate("agreed", np.repeat(_tilted_film_box(-0.3)[:, :, None], 3, axis=2))

    assert evidence.angle_confident is True
    assert evidence.correction_angle == pytest.approx(0.3, abs=0.05)


def test_a_portrait_frame_takes_the_four_edge_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch_autocrop, "_edge_fit", lambda _image: -0.8)
    monkeypatch.setattr(batch_autocrop, "get_autocrop_coords", lambda *_a, **_k: (10, 110, 5, 75))

    portrait = detect_crop_candidate("portrait", np.zeros((120, 80, 3), dtype=np.float32))
    resolved = resolve_roll_crops([portrait])

    assert portrait.angle_confident is True
    assert resolved[0].correction_angle == pytest.approx(-0.8)


def test_fitted_angle_survives_a_mediocre_box_score() -> None:
    # Box confidence and edge tilt measure different things.
    weak = _evidence("weak", correction_angle=1.4, confidence=0.4, angle_confident=True)

    assert _resolved_by_key([*_trusted_roll(), weak])["weak"].correction_angle == pytest.approx(1.4)


def test_unfitted_weak_frame_still_takes_the_roll_angle() -> None:
    weak = _evidence("weak", correction_angle=1.4, confidence=0.4, angle_confident=False)

    assert _resolved_by_key([*_trusted_roll(), weak])["weak"].correction_angle == pytest.approx(1.0)


def test_fitted_angle_still_yields_when_it_diverges_beyond_tolerance() -> None:
    divergent = _evidence("divergent", correction_angle=5.0, confidence=0.4, angle_confident=True)

    assert _resolved_by_key([*_trusted_roll(), divergent])["divergent"].correction_angle == pytest.approx(1.0)


def test_edge_pair_at_the_roll_width_resolves_through_a_busy_picture() -> None:
    # Peak strength is measured against the frame's own edges, so a picture full of
    # verticals -- a storefront, railings, a car -- lifts the bar over the film edge that
    # is plainly there, and the frame used to be dropped with no crop at all. Both peaks
    # land where the roll puts them and span the width it expects; that agreement carries.
    profile = np.full(101, 0.05, dtype=np.float32)
    profile[28:73] = np.linspace(0.55, 0.85, 45, dtype=np.float32)  # the picture's own verticals
    profile[10] = 0.30  # the film edges, plainly there and far weaker than the picture
    profile[90] = 0.30
    busy = _evidence(
        "busy",
        roi=None,
        correction_angle=0.0,
        confidence=0.0,
        supported_sides=frozenset(),
        geometry_score=0.0,
        vertical_edge_profile=profile,
        reason="no_consensus",
    )

    resolved = _resolved_by_key([*_trusted_roll(), busy])

    assert "busy" in resolved
    x1, _, x2, _ = resolved["busy"].crop_rect
    assert x2 - x1 == pytest.approx(0.8, abs=0.02)


def test_a_confirmed_fit_outranks_a_tight_roll_consensus() -> None:
    # Tilt is not a roll property: frames sit in the holder however they were put there.
    # A roll agreeing to a tenth of a degree still cannot overrule an angle the fit
    # measured on this frame's own top edge -- rotating it to the consensus leaves the
    # film edges skewed inside the crop, which is where the border comes back in.
    odd = _evidence("odd", correction_angle=1.9, confidence=0.8, angle_confident=True)

    assert _resolved_by_key([*_trusted_roll(), odd])["odd"].correction_angle == pytest.approx(1.9)


def test_roll_angle_comes_from_the_fitted_frames_once_enough_carry_one() -> None:
    evidence = [
        _evidence("fit-a", correction_angle=2.0, angle_confident=True),
        _evidence("fit-b", correction_angle=2.1, angle_confident=True),
        _evidence("fit-c", correction_angle=1.9, angle_confident=True),
        _evidence("blob-a", correction_angle=1.0),
        _evidence("blob-b", correction_angle=1.0),
    ]

    template = build_roll_template(evidence)

    assert template is not None
    assert template.correction_angle == pytest.approx(2.0)


def test_roll_angle_keeps_every_frame_below_the_fitted_minimum() -> None:
    evidence = [
        _evidence("fit-a", correction_angle=2.0, angle_confident=True),
        _evidence("fit-b", correction_angle=2.0, angle_confident=True),
        _evidence("blob-a", correction_angle=1.0),
        _evidence("blob-b", correction_angle=1.0),
        _evidence("blob-c", correction_angle=1.0),
    ]

    template = build_roll_template(evidence)

    assert template is not None
    assert template.correction_angle == pytest.approx(1.0)


def test_a_no_box_frame_with_a_fitted_angle_keeps_its_fallback_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = np.zeros(600, dtype=np.float32)
    empty = SimpleNamespace(
        roi=None,
        correction_angle=0.0,
        confidence=0.0,
        supported_sides=frozenset(),
        supported_corners=frozenset(),
        evidence_sources=(),
        geometry_score=0.0,
        vertical_edge_contrast=0.0,
        vertical_edge_profile=profile,
    )
    monkeypatch.setattr(batch_autocrop, "detect_film_bounds_with_confidence", lambda _image: empty)
    monkeypatch.setattr(batch_autocrop, "apply_fine_rotation", lambda image, _angle: image)
    monkeypatch.setattr(batch_autocrop, "_edge_fit", lambda _image: 1.0)
    monkeypatch.setattr(
        batch_autocrop,
        "_border_without_a_film_box",
        lambda _image: ((0, 400, 0, 600), (0.02, 0.02, 0.02, 0.02), (0.0, 0.0, 0.0, 0.0)),
    )

    evidence = detect_crop_candidate("no-box-fitted", np.ones((400, 600, 3), dtype=np.float32))

    assert evidence.reason == "no_consensus"
    assert evidence.correction_angle == pytest.approx(1.0)
    assert evidence.angle_confident is True
    assert evidence.fallback_roi == (0, 400, 0, 600)
    assert evidence.border == pytest.approx((0.02, 0.02, 0.02, 0.02))


def test_portrait_evidence_does_not_shape_the_roll_template() -> None:
    portraits = [
        _evidence(
            f"portrait-{index}",
            canvas_shape=(1600, 1000),
            roi=None,
            fallback_roi=(0, 1600, 0, 1000),
            correction_angle=5.0,
            confidence=0.0,
            angle_confident=True,
            supported_sides=frozenset(),
            geometry_score=0.0,
            reason="unsupported_orientation",
        )
        for index in range(3)
    ]

    resolved = _resolved_by_key(_borderless_roll() + portraits)

    clean = _resolved_by_key(_borderless_roll())
    for key, crop in clean.items():
        assert resolved[key].correction_angle == pytest.approx(crop.correction_angle)
        assert resolved[key].crop_rect == pytest.approx(crop.crop_rect)
    for index in range(3):
        assert resolved[f"portrait-{index}"].correction_angle == pytest.approx(5.0)


def test_roll_picture_gate_anchors_single_sided_dark_edge_on_shifted_strip() -> None:
    shape = (1000, 1500)
    # 6 clean frames establishing an exact 3:2 exposed picture gate (0.94 x 0.94 on 1000x1500).
    clean = [
        _evidence(
            f"clean-{i}",
            canvas_shape=shape,
            roi=None,
            fallback_roi=(0, 1000, 0, 1500),
            correction_angle=0.0,
            confidence=0.0,
            target_ratio="Free",
            supported_sides=frozenset(),
            geometry_score=0.0,
            border=(0.03, 0.03, 0.03, 0.03),
            reason="no_consensus",
        )
        for i in range(6)
    ]
    # Shifted frame: clean left edge at 0.015, pitch-dark shadow on the right (NaN).
    shifted = _evidence(
        "shifted-dark-right",
        canvas_shape=shape,
        roi=None,
        fallback_roi=(0, 1000, 0, 1500),
        correction_angle=0.0,
        confidence=0.0,
        target_ratio="Free",
        supported_sides=frozenset(),
        geometry_score=0.0,
        border=(0.03, 0.03, 0.015, float("nan")),
        reason="no_consensus",
    )

    resolved = _resolved_by_key([*clean, shifted])["shifted-dark-right"]

    assert resolved.crop_rect == pytest.approx((0.015, 0.03, 0.955, 0.97), abs=2e-3)


def test_roll_picture_gate_rescues_overcropped_dark_shadow_by_occupancy() -> None:
    shape = (1000, 1500)
    clean = [
        _evidence(
            f"clean-{i}",
            canvas_shape=shape,
            roi=None,
            fallback_roi=(0, 1000, 0, 1500),
            correction_angle=0.0,
            confidence=0.0,
            target_ratio="Free",
            supported_sides=frozenset(),
            geometry_score=0.0,
            border=(0.03, 0.03, 0.03, 0.03),
            reason="no_consensus",
        )
        for i in range(6)
    ]
    # Left over-cropped into shadow (0.042 vs true 0.005); right landed right on the
    # occupancy cliff at 0.055 (cols 1418..1500 are flat 0.05 rebate).
    col_occ = np.full(1500, 0.95, dtype=np.float32)
    col_occ[:8] = 0.05
    col_occ[1418:] = 0.05
    row_occ = np.full(1000, 0.95, dtype=np.float32)
    row_occ[:30] = 0.05
    row_occ[970:] = 0.05
    over = CropEvidence(
        key="over-left",
        canvas_shape=shape,
        roi=None,
        fallback_roi=(0, 1000, 0, 1500),
        correction_angle=0.0,
        confidence=0.0,
        target_ratio="Free",
        border=(0.03, 0.03, 0.042, 0.055),
        row_occupancy=row_occ,
        col_occupancy=col_occ,
        reason="no_consensus",
    )

    resolved = _resolved_by_key([*clean, over])["over-left"]

    # Occupancy prefers anchoring on the clean right edge (x2 = 0.945) rather than sliding
    # into the low-occupancy right rebate.
    assert resolved.crop_rect[2] == pytest.approx(0.945, abs=3e-3)
    assert resolved.crop_rect[0] == pytest.approx(0.005, abs=3e-3)


def test_roll_picture_gate_rejects_infeasible_lone_anchor_and_uses_occupancy() -> None:
    shape = (1000, 1500)
    clean = [
        _evidence(
            f"clean-{i}",
            canvas_shape=shape,
            roi=None,
            fallback_roi=(0, 1000, 0, 1500),
            correction_angle=0.0,
            confidence=0.0,
            target_ratio="Free",
            supported_sides=frozenset(),
            geometry_score=0.0,
            border=(0.03, 0.05, 0.03, 0.03),
            reason="no_consensus",
        )
        for i in range(6)
    ]
    # Top abstained (NaN); bottom walked deep into dark rocks (0.095), which would push top
    # negative (1 - 0.095 - 0.92 = -0.015 < sprocket floor 0.015). Row occupancy drops cleanly
    # at y = 960 (bottom = 0.04).
    row_occ = np.full(1000, 0.65, dtype=np.float32)
    row_occ[:40] = 0.10
    row_occ[960:] = 0.10
    col_occ = np.full(1500, 0.65, dtype=np.float32)
    col_occ[:45] = 0.10
    col_occ[1455:] = 0.10
    outlier = CropEvidence(
        key="deep-bottom",
        canvas_shape=shape,
        roi=None,
        fallback_roi=(0, 1000, 0, 1500),
        correction_angle=0.0,
        confidence=0.0,
        target_ratio="Free",
        border=(float("nan"), 0.095, 0.03, 0.03),
        sprocket_border=(0.015, 0.018, 0.0, 0.0),
        has_sprockets=True,
        row_occupancy=row_occ,
        col_occupancy=col_occ,
        reason="no_consensus",
    )

    resolved = _resolved_by_key([*clean, outlier])["deep-bottom"]

    assert resolved.crop_rect[1] == pytest.approx(0.04, abs=5e-3)
    assert resolved.crop_rect[3] == pytest.approx(0.96, abs=5e-3)


def test_dark_frame_with_sprockets_recovers_without_double_crop_while_flat_abstains() -> None:
    shape = (1000, 1500)
    # Real-box roll (e.g. dark-border slides) where detected film boxes already sit at [60:940, 90:1410].
    trusted = [
        _evidence(
            f"slide-{i}",
            canvas_shape=shape,
            roi=(60, 940, 90, 1410),
            correction_angle=0.0,
            confidence=0.9,
            target_ratio="Free",
            border=(0.0, 0.0, 0.0, 0.0),
        )
        for i in range(6)
    ]
    # Dark space slide: no film box, no edge profile contrast, full-canvas fallback measured
    # 0.06 border on all sides, AND periodic sprocket holes confirmed real film structure.
    dark_slide = CropEvidence(
        key="dark-slide",
        canvas_shape=shape,
        roi=None,
        fallback_roi=(0, 1000, 0, 1500),
        correction_angle=0.0,
        confidence=0.0,
        target_ratio="Free",
        border=(0.06, 0.06, 0.06, 0.06),
        sprocket_border=(0.02, 0.02, 0.0, 0.0),
        has_sprockets=True,
        vertical_edge_contrast=0.01,
        vertical_edge_profile=np.zeros(150, dtype=np.float32),
        reason="no_consensus",
    )
    # Blank flat-field frame: no box, no profile contrast, no sprockets, no skew fit.
    flat_field = CropEvidence(
        key="flat-field",
        canvas_shape=shape,
        roi=None,
        fallback_roi=(0, 1000, 0, 1500),
        correction_angle=0.0,
        confidence=0.0,
        target_ratio="Free",
        has_sprockets=False,
        angle_confident=False,
        vertical_edge_contrast=0.01,
        vertical_edge_profile=np.zeros(150, dtype=np.float32),
        reason="no_consensus",
    )

    resolved = _resolved_by_key([*trusted, dark_slide, flat_field])

    assert "flat-field" not in resolved
    assert "dark-slide" in resolved
    # Must match the template box (0.06, 0.06, 0.94, 0.94) without subtracting 0.06 twice!
    assert resolved["dark-slide"].crop_rect == pytest.approx((0.06, 0.06, 0.94, 0.94), abs=3e-3)


def test_mixed_free_enriches_explicit_ratio_without_mixing_two_explicit_ratios() -> None:
    shape = (1000, 1500)
    free_frames = [
        _evidence(
            f"free-{i}",
            canvas_shape=shape,
            roi=None,
            fallback_roi=(0, 1000, 0, 1500),
            correction_angle=0.0,
            confidence=0.0,
            target_ratio="Free",
            supported_sides=frozenset(),
            geometry_score=0.0,
            border=(0.04, 0.04, 0.03, 0.03),
            reason="no_consensus",
        )
        for i in range(6)
    ]
    explicit_32 = [
        _evidence(
            f"r32-{i}",
            canvas_shape=shape,
            roi=None,
            fallback_roi=(0, 1000, 0, 1500),
            correction_angle=0.0,
            confidence=0.0,
            target_ratio="3:2",
            supported_sides=frozenset(),
            geometry_score=0.0,
            border=(0.04, 0.04, 0.03, 0.03),
            reason="no_consensus",
        )
        for i in range(2)
    ]
    resolved_mixed = _resolved_by_key([*free_frames, *explicit_32])
    # Enriched from Free's pooled borders instead of staying untrimmed at full canvas.
    assert resolved_mixed["r32-0"].crop_rect[1] == pytest.approx(0.04, abs=3e-3)
    assert resolved_mixed["r32-0"].crop_rect[3] == pytest.approx(0.96, abs=3e-3)

    # Without Free frames, 3:2 and 4:3 never borrow borders from each other.
    explicit_43 = [
        _evidence(
            f"r43-{i}",
            canvas_shape=shape,
            roi=None,
            fallback_roi=(0, 1000, 0, 1500),
            correction_angle=0.0,
            confidence=0.0,
            target_ratio="4:3",
            supported_sides=frozenset(),
            geometry_score=0.0,
            border=(0.10, 0.10, 0.10, 0.10),
            reason="no_consensus",
        )
        for i in range(6)
    ]
    resolved_separate = _resolved_by_key([*explicit_43, *explicit_32])
    assert resolved_separate["r32-0"].crop_rect[1] == pytest.approx(0.0, abs=2e-3)

    # Reverse direction: a single Free frame on an otherwise 3:2 roll borrows the
    # dominant explicit group's physical border and picture-gate pool.
    col_occ = np.full(1500, 0.95, dtype=np.float32)
    col_occ[:240] = 0.05  # dark subject touching the left edge (like a black coat)
    col_occ[1440:] = 0.05  # right rebate border
    row_occ = np.full(1000, 0.95, dtype=np.float32)
    dominant_32 = [
        _evidence(
            f"dom32-{i}",
            canvas_shape=shape,
            roi=None,
            fallback_roi=(0, 1000, 0, 1500),
            correction_angle=0.0,
            confidence=0.0,
            target_ratio="3:2",
            supported_sides=frozenset(),
            geometry_score=0.0,
            border=(0.02, 0.02, 0.04, 0.04),
            reason="no_consensus",
        )
        for i in range(6)
    ]
    lone_free = CropEvidence(
        key="lone-free",
        canvas_shape=shape,
        roi=None,
        fallback_roi=(0, 1000, 0, 1500),
        correction_angle=0.0,
        confidence=0.0,
        target_ratio="Free",
        border=(0.02, 0.02, float("nan"), 0.04),
        bright_border=(0.02, 0.02, float("nan"), 0.04),
        row_occupancy=row_occ,
        col_occupancy=col_occ,
        reason="no_consensus",
    )
    resolved_reverse = _resolved_by_key([*dominant_32, lone_free])
    # Right border at 0.96 is trimmed cleanly instead of sliding into the right rebate.
    assert resolved_reverse["lone-free"].crop_rect == pytest.approx((0.04, 0.04, 0.96, 0.96), abs=3e-3)

    # Competing explicit groups (6x 3:2 and 6x 4:3) must not enrich a lone Free frame.
    resolved_ambiguous = _resolved_by_key([*dominant_32, *explicit_43, lone_free])
    assert resolved_ambiguous["lone-free"].crop_rect[2] > 0.97


def test_apply_target_ratio_slides_window_away_from_low_occupancy_border() -> None:
    shape = (1000, 1600)
    # Left 1380 cols are high-occupancy picture; rightmost 220 cols are low-occupancy border.
    col_occ = np.full(1600, 0.95, dtype=np.float32)
    col_occ[1380:] = 0.05
    row_occ = np.full(1000, 0.95, dtype=np.float32)
    roi = batch_autocrop._apply_target_ratio((50, 950, 0, 1600), shape, "3:2", row_occ, col_occ)
    # 900 px tall at 3:2 -> 1350 px wide; must slide left inside [0, 1380] instead of centering [125, 1475].
    y1, y2, x1, x2 = roi
    assert y2 - y1 == 900
    assert x2 - x1 == 1350
    assert x2 <= 1382


def test_sprocket_rail_angle_deskews_when_four_edge_fit_abstains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = np.zeros(600, dtype=np.float32)
    empty = SimpleNamespace(
        roi=None,
        correction_angle=0.0,
        confidence=0.0,
        supported_sides=frozenset(),
        supported_corners=frozenset(),
        evidence_sources=(),
        geometry_score=0.0,
        vertical_edge_contrast=0.0,
        vertical_edge_profile=profile,
    )
    monkeypatch.setattr(batch_autocrop, "detect_film_bounds_with_confidence", lambda _image: empty)
    monkeypatch.setattr(batch_autocrop, "apply_fine_rotation", lambda image, _angle: image)
    monkeypatch.setattr(batch_autocrop, "_edge_fit", lambda _image: None)
    monkeypatch.setattr(batch_autocrop, "_sprocket_rail_angle", lambda _image: 0.95)
    monkeypatch.setattr(
        batch_autocrop,
        "_border_without_a_film_box",
        lambda _image: ((0, 400, 0, 600), (0.02, 0.02, 0.02, 0.02), (0.0, 0.0, 0.0, 0.0)),
    )

    evidence = detect_crop_candidate("sprocket-skew", np.ones((400, 600, 3), dtype=np.float32))

    assert evidence.angle_confident is True
    assert evidence.correction_angle == pytest.approx(0.95)


def test_fallback_roll_preserves_each_frames_own_confirmed_tilt() -> None:
    shape = (1000, 1500)
    angles = (0.85, 0.92, 0.95, 1.02, 1.18, 1.22)
    roll = [
        _evidence(
            f"frame-{i}",
            canvas_shape=shape,
            roi=None,
            fallback_roi=(0, 1000, 0, 1500),
            correction_angle=ang,
            confidence=0.0,
            angle_confident=True,
            target_ratio="3:2",
            supported_sides=frozenset(),
            geometry_score=0.0,
            border=(0.03, 0.03, 0.03, 0.03),
            reason="no_consensus",
        )
        for i, ang in enumerate(angles)
    ]
    unconfirmed = _evidence(
        "flat-field",
        canvas_shape=shape,
        roi=None,
        fallback_roi=(0, 1000, 0, 1500),
        correction_angle=0.0,
        confidence=0.0,
        angle_confident=False,
        target_ratio="3:2",
        supported_sides=frozenset(),
        geometry_score=0.0,
        border=(0.03, 0.03, 0.03, 0.03),
        reason="no_consensus",
    )

    resolved = _resolved_by_key([*roll, unconfirmed])

    # Every frame with a confirmed fit keeps its own measured tilt; unconfirmed falls back to median.
    for i, ang in enumerate(angles):
        assert resolved[f"frame-{i}"].correction_angle == pytest.approx(ang, abs=1e-4)
    assert resolved["flat-field"].correction_angle == pytest.approx(np.median(angles), abs=1e-4)


def test_under_cropped_shifted_frame_anchors_on_bright_confirmed_side() -> None:
    shape = (1000, 1500)
    clean = [
        _evidence(
            f"clean-{i}",
            canvas_shape=shape,
            roi=None,
            fallback_roi=(0, 1000, 0, 1500),
            correction_angle=0.0,
            confidence=0.0,
            target_ratio="Free",
            supported_sides=frozenset(),
            geometry_score=0.0,
            border=(0.03, 0.03, 0.03, 0.03),
            reason="no_consensus",
        )
        for i in range(6)
    ]
    # Shifted left: clean left edge at 0.017 (below roll median 0.030 - 0.0075) proved by
    # bright_border, while right stopped shallow at a holder edge (0.010) with bright=NaN.
    shifted = _evidence(
        "shifted-bright-left",
        canvas_shape=shape,
        roi=None,
        fallback_roi=(0, 1000, 0, 1500),
        correction_angle=0.0,
        confidence=0.0,
        target_ratio="Free",
        supported_sides=frozenset(),
        geometry_score=0.0,
        border=(0.03, 0.03, 0.017, 0.010),
        bright_border=(0.03, 0.03, 0.015, float("nan")),
        reason="no_consensus",
    )

    resolved = _resolved_by_key([*clean, shifted])["shifted-bright-left"]

    assert resolved.crop_rect == pytest.approx((0.017, 0.03, 0.957, 0.97), abs=2e-3)


def test_over_cropped_shadow_walk_uses_proven_bright_border_candidate() -> None:
    shape = (1000, 1500)
    clean = [
        _evidence(
            f"clean-{i}",
            canvas_shape=shape,
            roi=None,
            fallback_roi=(0, 1000, 0, 1500),
            correction_angle=0.0,
            confidence=0.0,
            target_ratio="3:2",
            supported_sides=frozenset(),
            geometry_score=0.0,
            border=(0.03, 0.05, 0.04, 0.04),
            reason="no_consensus",
        )
        for i in range(6)
    ]
    # Bottom edge walk walked deep into a dark shadow (0.098), while the bright ring stop
    # found the exact bottom rebate at 0.050 and top stopped slightly deep at 0.042.
    row_occ = np.full(1000, 0.90, dtype=np.float32)
    row_occ[:30] = 0.05
    row_occ[950:] = 0.05
    col_occ = np.full(1500, 0.90, dtype=np.float32)
    col_occ[:60] = 0.05
    col_occ[1440:] = 0.05
    over_walk = CropEvidence(
        key="shadow-bottom",
        canvas_shape=shape,
        roi=None,
        fallback_roi=(0, 1000, 0, 1500),
        correction_angle=0.0,
        confidence=0.0,
        target_ratio="3:2",
        border=(0.042, 0.098, 0.04, 0.04),
        bright_border=(0.030, 0.050, 0.04, 0.04),
        row_occupancy=row_occ,
        col_occupancy=col_occ,
        reason="no_consensus",
    )

    resolved = _resolved_by_key([*clean, over_walk])["shadow-bottom"]

    # Anchors on the proven 0.050 bright bottom edge instead of pushing y2 to 0.962 into rebate.
    assert resolved.crop_rect[1] == pytest.approx(0.03, abs=3e-3)
    assert resolved.crop_rect[3] == pytest.approx(0.95, abs=3e-3)


def test_under_cropped_bare_light_side_does_not_override_clean_opposite_edge() -> None:
    shape = (1000, 1500)
    clean = [
        _evidence(
            f"clean-{i}",
            canvas_shape=shape,
            roi=None,
            fallback_roi=(0, 1000, 0, 1500),
            correction_angle=0.0,
            confidence=0.0,
            target_ratio="3:2",
            supported_sides=frozenset(),
            geometry_score=0.0,
            border=(0.04, 0.04, 0.04, 0.04),
            reason="no_consensus",
        )
        for i in range(6)
    ]
    # Left saw a bare-light-to-rebate drop at 0.010 (with bright=0.009) while right found the
    # true picture edge at 0.036 (bright=0.0). Occupancy must choose the clean right anchor.
    col_occ = np.full(1500, 0.92, dtype=np.float32)
    col_occ[:66] = 0.08
    col_occ[1446:] = 0.08
    row_occ = np.full(1000, 0.92, dtype=np.float32)
    row_occ[:40] = 0.08
    row_occ[960:] = 0.08
    frame = CropEvidence(
        key="bare-left",
        canvas_shape=shape,
        roi=None,
        fallback_roi=(0, 1000, 0, 1500),
        correction_angle=0.0,
        confidence=0.0,
        target_ratio="3:2",
        border=(0.04, 0.04, 0.010, 0.036),
        bright_border=(0.04, 0.04, 0.009, 0.0),
        row_occupancy=row_occ,
        col_occupancy=col_occ,
        reason="no_consensus",
    )

    resolved = _resolved_by_key([*clean, frame])["bare-left"]

    assert resolved.crop_rect[0] == pytest.approx(0.044, abs=3e-3)
    assert resolved.crop_rect[2] == pytest.approx(0.964, abs=3e-3)
