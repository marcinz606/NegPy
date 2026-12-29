from dataclasses import replace

from negpy.desktop.settings_catalog import meter_inputs_key
from negpy.features.process.models import ProcessMode
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG


def test_the_key_follows_what_metering_reads():
    cfg = DEFAULT_WORKSPACE_CONFIG
    key = meter_inputs_key(cfg)

    assert meter_inputs_key(replace(cfg, geometry=replace(cfg.geometry, crop_rect=(0.1, 0.1, 0.9, 0.9)))) != key
    assert meter_inputs_key(replace(cfg, process=replace(cfg.process, analysis_buffer=0.2))) != key
    assert meter_inputs_key(replace(cfg, process=replace(cfg.process, analysis_rect=(0.2, 0.2, 0.8, 0.8)))) != key


def test_the_average_flags_and_the_look_leave_it_alone():
    cfg = DEFAULT_WORKSPACE_CONFIG
    key = meter_inputs_key(cfg)

    assert meter_inputs_key(replace(cfg, process=replace(cfg.process, use_luma_average=True, use_color_average=True))) == key
    assert meter_inputs_key(replace(cfg, exposure=replace(cfg.exposure, density=cfg.exposure.density + 0.3))) == key


def _with(cfg, section, **changes):
    return replace(cfg, **{section: replace(getattr(cfg, section), **changes)})


def test_the_key_follows_the_bakes_ahead_of_the_meters():
    cfg = DEFAULT_WORKSPACE_CONFIG
    flat = _with(cfg, "flatfield", apply=True, profile_id="a")
    ir = _with(cfg, "retouch", ir_dust_remove=True)

    keys = [cfg, flat, _with(flat, "flatfield", profile_id="b"), ir, _with(ir, "retouch", ice_threshold=0.3)]
    assert len({meter_inputs_key(c) for c in keys}) == len(keys)


def test_a_bake_that_is_off_leaves_the_key_alone():
    """A roll average saved before the bakes were in the key then still matches its frames."""
    cfg = DEFAULT_WORKSPACE_CONFIG
    off = _with(_with(cfg, "flatfield", apply=False, profile_id="a"), "retouch", ice_threshold=0.3, ice_fine=True)

    assert meter_inputs_key(off) == meter_inputs_key(cfg)


def test_auto_white_balance_counts_only_while_it_is_on():
    """A roll average saved before ML AWB still matches its frames."""
    cfg = DEFAULT_WORKSPACE_CONFIG
    off = _with(cfg, "process", auto_wb_strength=0.4, auto_wb_contrast=(0.8, 1.2))
    on = _with(cfg, "process", auto_wb=True)

    assert meter_inputs_key(off) == meter_inputs_key(cfg)
    slide = _with(cfg, "process", process_mode=ProcessMode.E6)
    assert meter_inputs_key(_with(slide, "process", auto_wb=True)) == meter_inputs_key(slide)
    keys = [cfg, on, _with(on, "process", auto_wb_strength=0.4), _with(on, "process", auto_wb_contrast=(0.8, 1.2))]
    assert len({meter_inputs_key(c) for c in keys}) == len(keys)
