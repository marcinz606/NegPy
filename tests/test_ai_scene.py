"""The scene recognition: what kind of picture a frame shows."""

import numpy as np

from negpy.services.ai import scene as scene_module
from negpy.services.ai.scene import (
    MIN_TIME_CONFIDENCE,
    MIN_TIME_MARGIN,
    PROMPT_GROUPS,
    LightStats,
    _time_verdict,
    assess,
    measure_light,
)


def _light(median: float = 0.5, bright: float = 0.1, warm: float = 0.0, upper_warm: float = 0.0) -> LightStats:
    return LightStats(
        median_luma=median,
        p95_luma=median + 0.2,
        bright_fraction=bright,
        dark_fraction=0.1,
        warm_fraction=warm,
        upper_warm_fraction=upper_warm,
    )


def test_the_prompt_groups_cover_the_three_questions() -> None:
    assert set(PROMPT_GROUPS) == {"location", "theme", "time"}
    for group, prompts in PROMPT_GROUPS.items():
        assert len(prompts) >= 2, f"{group} needs at least two choices"
        for identifier, prompt in prompts:
            assert identifier and prompt


def test_the_light_of_a_picture_is_measured_from_it() -> None:
    """A bright picture has a high median and a high bright share."""
    bright = np.full((8, 8, 3), 0.9, dtype=np.float32)
    dark = np.full((8, 8, 3), 0.05, dtype=np.float32)
    assert measure_light(bright).median_luma > measure_light(dark).median_luma
    assert measure_light(bright).bright_fraction > measure_light(dark).bright_fraction


def test_a_warm_picture_is_one_with_more_red_than_blue() -> None:
    warm = np.zeros((4, 4, 3), dtype=np.float32)
    warm[:, :, 0] = 0.8
    warm[:, :, 1] = 0.4
    warm[:, :, 2] = 0.2
    cool = np.zeros((4, 4, 3), dtype=np.float32)
    cool[:, :, 0] = 0.2
    cool[:, :, 1] = 0.4
    cool[:, :, 2] = 0.8
    assert measure_light(warm).warm_fraction > measure_light(cool).warm_fraction


def test_a_bright_night_frame_is_not_a_night_frame() -> None:
    """CLIP says night, the light says otherwise: the answer stays unknown."""
    time_id, _label, _confidence, _margin, known = _time_verdict("night", 0.8, 0.3, _light(median=0.6, bright=0.4))
    assert time_id == "unknown"
    assert not known


def test_a_dark_frame_at_night_is_a_night_frame() -> None:
    time_id, label, _confidence, _margin, known = _time_verdict("night", 0.8, 0.3, _light(median=0.05, bright=0.0))
    assert time_id == "night"
    assert known
    assert label == "Night"


def test_golden_hour_needs_warm_light() -> None:
    """A neutral picture CLIP calls golden hour is not one."""
    time_id, _label, _confidence, _margin, known = _time_verdict("golden_hour", 0.8, 0.3, _light(median=0.4, warm=0.0, upper_warm=0.0))
    assert time_id == "unknown"
    assert not known


def test_a_warm_low_sun_is_golden_hour() -> None:
    time_id, _label, _confidence, _margin, known = _time_verdict("golden_hour", 0.8, 0.3, _light(median=0.4, warm=0.3, upper_warm=0.2))
    assert time_id == "golden_hour"
    assert known


def test_daylight_needs_a_bright_picture() -> None:
    time_id, _label, _confidence, _margin, known = _time_verdict("daylight", 0.8, 0.3, _light(median=0.5, bright=0.2))
    assert time_id == "daylight"
    assert known


def test_a_weak_score_does_not_make_a_scene() -> None:
    """A low score alone is not enough: the runner-up may be just as close."""
    time_id, _label, _confidence, _margin, known = _time_verdict("night", MIN_TIME_CONFIDENCE - 0.05, 0.3, _light(median=0.05))
    assert not known


def test_a_narrow_lead_does_not_make_a_scene() -> None:
    time_id, _label, _confidence, _margin, known = _time_verdict("night", 0.9, MIN_TIME_MARGIN - 0.005, _light(median=0.05))
    assert not known


def test_without_the_clip_model_the_scene_is_unknown(monkeypatch) -> None:
    """The panel must say the scene is unknown, not guess."""
    monkeypatch.setattr(scene_module, "clip_model_ready", lambda: False)
    image = np.full((8, 8, 3), 0.5, dtype=np.float32)
    result = assess(image)
    assert all(not label.is_known for label in result.labels)
    assert result.evidence


def test_the_assessment_reports_the_light_it_read() -> None:
    """The light is the second piece of evidence, so it is always reported."""
    image = np.full((8, 8, 3), 0.5, dtype=np.float32)
    result = assess(image)
    assert result.evidence
    assert any("Light" in line or "CLIP" in line for line in result.evidence)
