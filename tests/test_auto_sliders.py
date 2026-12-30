from dataclasses import replace

import numpy as np
import pytest

from negpy.desktop.auto_sliders import shown_masking, shown_values, stored_masking
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.auto_sliders import grade_at_softest, print_shown_values, print_stored_value
from negpy.features.exposure.logic import (
    auto_highlight_from_metrics,
    auto_shadow_from_metrics,
    curve_params_from_metrics,
)
from negpy.features.exposure.models import DEFAULT_TARGETS, ExposureConfig, apply_targets
from negpy.features.exposure.normalization import LogNegativeBounds
from negpy.features.process.models import ProcessMode
from negpy.features.transparency.logic import (
    transfer_auto_terms,
    transfer_curve_params,
    transfer_shown_values,
    transfer_stored_value,
)

MODE = ProcessMode.C41


def _metrics(**over):
    m = {
        "metered_anchor": 0.52,
        "textural_range": 0.8,
        "norm_density_range": 1.3,
        "shadow_point": 0.93,
        "highlight_point": 0.04,
        "final_bounds": LogNegativeBounds((0.2, 0.5, 0.8), (1.6, 1.9, 2.1)),
    }
    m.update(over)
    return m


def _edited(**over):
    """A frame with trims on top of both autos."""
    fields = dict(density=1.15, grade=105.0, shadow_density=-0.04, highlight_density=0.08)
    fields.update(over)
    return ExposureConfig(**fields)


def _printed(exposure, metrics):
    """What the print stage applies: curve params, the total shadow density, and the highlight
    density by the zone it burns in, which version 1 shares with the hold."""
    slopes, pivots, curvs = curve_params_from_metrics(exposure, MODE, metrics)
    hold = auto_highlight_from_metrics(exposure, MODE, metrics)
    hl = (exposure.highlight_density + hold, 0.0) if exposure.tone_version == 1 else (exposure.highlight_density, hold)
    sh = exposure.shadow_density + auto_shadow_from_metrics(exposure, MODE, metrics)
    return np.array([*slopes, *pivots, *curvs, *hl, sh])


@pytest.fixture
def retuned_target():
    apply_targets({"anchor_target_density": 0.95})
    yield
    apply_targets(DEFAULT_TARGETS)


@pytest.mark.parametrize("tone_version", [1, 2])
@pytest.mark.parametrize("shadow_point", [None, 0.93, 0.99])
def test_shown_values_are_what_prints(shadow_point, tone_version):
    metrics = _metrics(shadow_point=shadow_point)
    exposure = _edited(tone_version=tone_version)
    assert auto_highlight_from_metrics(exposure, MODE, metrics) > 0.05
    shown = print_shown_values(exposure, MODE, metrics)

    manual = replace(exposure, auto_exposure=False, auto_normalize_contrast=False, **shown)
    np.testing.assert_allclose(_printed(manual, metrics), _printed(exposure, metrics), atol=1e-9)
    expected = {"density", "grade", "highlight_density" if tone_version == 1 else "highlight_hold"} | (
        {"shadow_density"} if shadow_point is not None else set()
    )
    assert set(shown) == expected


@pytest.mark.usefixtures("retuned_target")
@pytest.mark.parametrize("shadow_point", [None, 0.93])
def test_shown_values_are_what_prints_at_a_retuned_target(shadow_point):
    test_shown_values_are_what_prints(shadow_point, 2)


def test_shown_values_follow_the_meter():
    exposure = ExposureConfig()
    dense = print_shown_values(exposure, MODE, _metrics(metered_anchor=0.56))
    thin = print_shown_values(exposure, MODE, _metrics(metered_anchor=0.40))
    assert dense["density"] != thin["density"]
    assert print_shown_values(exposure, MODE, _metrics(textural_range=1.2))["grade"] > dense["grade"]


@pytest.mark.parametrize("field", ["density", "grade", "shadow_density", "highlight_density"])
@pytest.mark.parametrize("tone_version", [1, 2])
def test_stored_value_inverts_shown(field, tone_version):
    metrics = _metrics()
    exposure = _edited(tone_version=tone_version)
    shown = print_shown_values(exposure, MODE, metrics).get(field, getattr(exposure, field))
    assert print_stored_value(exposure, MODE, metrics, field, shown) == pytest.approx(getattr(exposure, field), abs=1e-6)


# A flat negative (DSC_4822): Grade reaches the softest slope well before the soft end.
_FLAT = dict(metered_anchor=0.507, textural_range=0.221, norm_density_range=0.509, shadow_point=1.062, highlight_point=0.15)


@pytest.mark.parametrize("auto_grade", [True, False])
def test_flat_negative_reaches_the_softest_grade(auto_grade):
    exposure = ExposureConfig(paper_profile="pakon", auto_normalize_contrast=auto_grade, grade=170.0)
    assert grade_at_softest(exposure, MODE, _metrics(**_FLAT))


def test_normal_negative_can_go_softer():
    assert not grade_at_softest(ExposureConfig(), MODE, _metrics())


def test_slider_at_its_soft_end_is_no_warning():
    exposure = ExposureConfig(auto_normalize_contrast=False, grade=180.0)
    assert not grade_at_softest(exposure, MODE, _metrics(**_FLAT))


def test_unmetered_frame_is_no_warning():
    assert not grade_at_softest(ExposureConfig(), MODE, {})


def test_off_or_unmetered_autos_show_nothing():
    exposure = ExposureConfig(auto_exposure=False, auto_normalize_contrast=False)
    assert print_shown_values(exposure, MODE, _metrics()) == {}
    assert print_shown_values(ExposureConfig(), MODE, {}) == {}
    # A GPU render with Auto Grade just switched on publishes None for its meters.
    partial = print_shown_values(ExposureConfig(), MODE, _metrics(textural_range=None, shadow_point=None, highlight_point=None))
    assert set(partial) == {"density"}


def test_stored_value_passes_through_without_a_meter():
    exposure = ExposureConfig(auto_exposure=False)
    assert print_stored_value(exposure, MODE, _metrics(), "density", 1.4) == 1.4


def _transfer_printed(exposure, metrics):
    offset, contrast, _, _ = transfer_curve_params(exposure)
    offset, contrast, hl_auto, sh_auto = transfer_auto_terms(
        exposure,
        offset,
        contrast,
        metrics.get("textural_range"),
        metrics.get("metered_anchor"),
        metrics.get("shadow_point"),
        metrics.get("highlight_point"),
    )
    return np.array([offset, contrast, exposure.highlight_density + hl_auto, exposure.shadow_density + sh_auto])


@pytest.mark.parametrize("textural", [0.6, 1.4, 2.2])
def test_transfer_shown_values_are_what_prints(textural):
    metrics = _metrics(metered_anchor=0.3, textural_range=textural, shadow_point=0.7, highlight_point=0.05)
    exposure = ExposureConfig(density=0.9, grade=120.0, highlight_density=0.05)
    shown = transfer_shown_values(exposure, metrics)

    manual = replace(exposure, auto_exposure=False, auto_normalize_contrast=False, **shown)
    np.testing.assert_allclose(_transfer_printed(manual, metrics), _transfer_printed(exposure, metrics), atol=1e-9)


@pytest.mark.parametrize("field", ["density", "grade", "highlight_density"])
def test_transfer_stored_value_inverts_shown(field):
    metrics = _metrics(metered_anchor=0.3, textural_range=0.9, shadow_point=None, highlight_point=0.05)
    exposure = ExposureConfig(density=0.9, grade=120.0, highlight_density=0.05)
    shown = transfer_shown_values(exposure, metrics)[field]
    assert transfer_stored_value(exposure, metrics, field, shown) == pytest.approx(getattr(exposure, field), abs=1e-6)


def test_only_a_plain_render_of_the_open_frame_records_meters():
    from negpy.desktop.auto_sliders import record_meters

    store: dict = {}
    plain = {**_metrics(), "memo_key": "k", "source_hash": "frame"}
    record_meters(store, "frame", {**plain, "memo_key": ""})  # proxy, override or tool frame
    record_meters(store, "frame", {**plain, "source_hash": "other"})
    record_meters(store, "frame", {**plain, "diptych": True})
    assert store == {}
    record_meters(store, "frame", plain)
    assert store["frame"]["metered_anchor"] == plain["metered_anchor"]
    assert "memo_key" not in store["frame"]


def _masking_config(auto: bool, masking: float = 0.1) -> WorkspaceConfig:
    config = WorkspaceConfig()
    return replace(config, lab=replace(config.lab, sharpen_auto_masking=auto, sharpen_masking=masking))


def test_masking_shows_the_measured_value_plus_the_offset() -> None:
    meters = {"auto_masking": 0.31}
    assert shown_masking(_masking_config(True), meters) == pytest.approx(0.31)
    assert shown_masking(_masking_config(True, 0.19), meters) == pytest.approx(0.40)
    assert stored_masking(_masking_config(True), meters, 0.40) == pytest.approx(0.19)


def test_masking_off_or_unmetered_shows_the_stored_value() -> None:
    assert shown_masking(_masking_config(False, 0.19), {"auto_masking": 0.31}) == 0.19
    assert shown_masking(_masking_config(True, 0.19), {}) == 0.19
    assert stored_masking(_masking_config(False), {"auto_masking": 0.31}, 0.4) == 0.4


# A short shadow tail: Shadow Reach floors the meter's slope.
_SHORT = dict(shadow_point=0.7)


def _slope(exposure, metrics):
    return curve_params_from_metrics(exposure, MODE, metrics)[0][1]


def test_softer_hand_grade_prints_under_the_shadow_reach_floor():
    metrics = _metrics(**_SHORT)
    meter = _slope(ExposureConfig(), metrics)
    assert meter > _slope(ExposureConfig(), _metrics(shadow_point=None))
    softer = _slope(ExposureConfig(grade=140.0), metrics)
    assert softer == pytest.approx(meter * 115.0 / 140.0)
    assert _slope(ExposureConfig(grade=160.0), metrics) < softer


def test_shadow_reach_floor_holds_a_harder_grade():
    metrics = _metrics(**_SHORT)
    assert _slope(ExposureConfig(grade=110.0), metrics) == _slope(ExposureConfig(), metrics)


@pytest.mark.parametrize("grade", [100.0, 115.0, 130.0, 160.0])
def test_grade_is_continuous_across_the_meter_with_no_floor(grade):
    metrics = _metrics(shadow_point=None)
    unfloored = _slope(ExposureConfig(grade=grade), metrics)
    assert _slope(ExposureConfig(grade=grade), _metrics(shadow_point=0.99)) == pytest.approx(unfloored)


@pytest.mark.parametrize("stored", [130.0, 160.0])
def test_stored_grade_inverts_shown_under_the_shadow_reach_floor(stored):
    metrics = _metrics(**_SHORT)
    exposure = ExposureConfig(grade=stored)
    shown = print_shown_values(exposure, MODE, metrics)["grade"]
    assert shown > print_shown_values(ExposureConfig(), MODE, metrics)["grade"]
    assert print_stored_value(exposure, MODE, metrics, "grade", shown) == pytest.approx(stored, abs=1e-6)


@pytest.mark.parametrize("process_mode", [ProcessMode.C41, ProcessMode.E6])
@pytest.mark.parametrize("tone_version", [1, 2])
def test_the_values_of_some_sliders_are_those_of_all(process_mode, tone_version):
    config = WorkspaceConfig(exposure=_edited(tone_version=tone_version))
    config = replace(config, process=replace(config.process, process_mode=process_mode))
    shown = shown_values(config, _metrics())
    own_zone = tone_version == 2 and process_mode == ProcessMode.C41
    assert set(shown) == {"density", "grade", "shadow_density", "highlight_hold" if own_zone else "highlight_density"}
    for field, value in shown.items():
        assert shown_values(config, _metrics(), (field,)) == {field: value}
    assert shown_values(config, _metrics(), ()) == {}
