"""A tile runs its per-pixel stages as two passes, each joined from the shaders of the separate stages."""

import re
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.altprocess.models import AltProcess
from negpy.features.exposure.normalization import LogNegativeBounds
from negpy.features.local.models import LocalAdjustmentsConfig, LocalMask, MaskShape
from negpy.features.process.models import ProcessMode
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.shader_loader import ShaderLoader, join_stages, set_switches

STAGE = """struct Params { x: f32 };
@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: Params;
const GAIN = 2.0;
override PLACED: bool = false;
fn scaled(v: vec4<f32>) -> vec4<f32> { return v * GAIN * params.x; }
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(input_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let coords = vec2<i32>(i32(gid.x), i32(gid.y));
    let color = textureLoad(input_tex, coords, 0);
    textureStore(output_tex, coords, scaled(color));
}
"""


def test_joined_stages_keep_the_outer_textures_and_number_the_rest_in_order():
    last = STAGE.replace("const GAIN", "@group(0) @binding(3) var extra_tex: texture_2d<f32>;\nconst GAIN")
    joined = join_stages([STAGE.replace("override PLACED: bool = false;\n", ""), last])
    bindings = re.findall(r"@binding\((\d+)\) var\S* (\w+): (\w+)", joined)
    assert bindings == [
        ("0", "input_tex", "texture_2d"),
        ("1", "params_0", "Params_0"),
        ("2", "output_tex", "texture_storage_2d"),
        ("3", "params_1", "Params_1"),
        ("4", "extra_tex_1", "texture_2d"),
    ]


def test_joined_stages_pass_the_pixel_on_and_keep_their_own_names():
    joined = join_stages([STAGE.replace("override PLACED: bool = false;\n", ""), STAGE])
    assert joined.count("fn main") == 1
    for i in (0, 1):
        assert f"fn scaled_{i}(v: vec4<f32>) -> vec4<f32> {{ return v * GAIN_{i} * params_{i}.x; }}" in joined
    assert "carried = scaled_0(color);" in joined
    assert "let color = carried;" in joined
    assert joined.count("textureLoad(input_tex") == joined.count("textureStore(output_tex") == 1
    # Switches are set by name.
    assert "override PLACED: bool" in joined


@pytest.mark.parametrize(
    "stages",
    [
        # The second stage reads a neighbour too, which a single value cannot give it.
        [STAGE, STAGE.replace("let color = textureLoad(input_tex, coords, 0);", "let color = textureLoad(input_tex, coords + 1, 0);")],
        # The first has more to do after its write.
        [STAGE.replace("scaled(color));\n", "scaled(color));\n    let after = 1;\n"), STAGE],
    ],
)
def test_a_stage_that_is_not_per_pixel_is_refused(stages):
    with pytest.raises(ValueError):
        join_stages(stages)


def test_a_switch_becomes_a_constant_and_has_to_exist():
    assert "const PLACED: bool = true;" in set_switches(
        join_stages([STAGE, STAGE.replace("override PLACED: bool = false;\n", "")]), {"PLACED": True}
    )
    assert set_switches(STAGE, {}) == STAGE
    with pytest.raises(ValueError):
        set_switches(STAGE, {"MISSING": True})


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")
def test_every_derived_pass_has_a_shader_of_its_own():
    """On OpenGL, wgpu runs the program of the first pipeline made from a module for all of them."""
    from negpy.services.rendering.gpu_engine import _DERIVED_PASSES, GPUEngine

    engine, made = GPUEngine(), []
    engine.gpu = SimpleNamespace(device=SimpleNamespace(create_compute_pipeline=lambda layout, compute: made.append(compute)))
    for stages, switches in _DERIVED_PASSES.values():
        engine._create_pipeline(*(engine._shaders[stage] for stage in stages), switches=switches)
    assert len({id(compute["module"]) for compute in made}) == len(_DERIVED_PASSES)
    assert not any(compute.get("constants") for compute in made)
    path = engine._shaders["geometry"]
    assert ShaderLoader.load_joined((path,), {"PLACED": True}) is not ShaderLoader.load_joined((path,), {"PLACED": False})


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")
@pytest.mark.parametrize(
    "mode, alt, tile_passes",
    [
        (ProcessMode.C41, AltProcess.NONE, ["tile_exposure", "tile_lab"]),
        # An alternative process left set on a color picture does nothing.
        (ProcessMode.C41, AltProcess.LITH, ["tile_exposure", "tile_lab"]),
        (ProcessMode.BW, AltProcess.NONE, ["tile_exposure", "tile_lab"]),
        (ProcessMode.E6, AltProcess.NONE, ["tile_transfer", "tile_lab"]),
        (ProcessMode.BW, AltProcess.LITH, ["tile_exposure", "tile_lith"]),
        (ProcessMode.BW, AltProcess.CYANOTYPE, ["tile_exposure", "tile_cyanotype"]),
        (ProcessMode.BW, AltProcess.SABATTIER, ["tile_exposure", "tile_sabattier"]),
    ],
)
def test_a_tile_prints_what_the_separate_stages_print(mode, alt, tile_passes):
    """The tolerance is for drivers that round differently once the stages are one shader."""
    from negpy.services.rendering.gpu_engine import GPUEngine

    h, w = 90, 140
    img = np.random.default_rng(11).uniform(0.02, 0.8, (h, w, 3)).astype(np.float32)
    config = WorkspaceConfig()
    config = replace(
        config,
        process=replace(config.process, process_mode=mode, white_point_offset=0.05),
        exposure=replace(
            config.exposure,
            auto_exposure=False,
            auto_normalize_contrast=False,
            cast_removal_strength=0.0,
            wb_magenta=0.2,
            shadow_grade=10.0,
            preflash=0.2,
        ),
        local=LocalAdjustmentsConfig(masks=(LocalMask(vertices=((0.1, 0.2), (0.9, 0.7)), stops=1.5, shape=MaskShape.GRADIENT),)),
        lab=replace(config.lab, saturation=1.3, sharpen=0.5, chroma_denoise=5.0, glow_amount=0.3),
        altproc=replace(config.altproc, alt_process=alt),
        toning=replace(config.toning, selenium_strength=0.4, shadow_tint_strength=0.5, shadow_tint_hue=200.0),
        finish=replace(config.finish, vignette_stops=0.8, carrier_width=3.0),
    )
    bounds = LogNegativeBounds(floors=(-1.6, -1.5, -1.7), ceils=(-0.2, -0.1, -0.3))
    engine = GPUEngine()
    passes = []
    dispatch = engine._dispatch_pass
    engine._dispatch_pass = lambda enc, name, *args: (passes.append(name), dispatch(enc, name, *args))[1]
    renders = []
    try:
        for tiling in (False, True):
            passes.clear()
            tex, _ = engine.process_to_texture(
                img,
                config,
                tiling_mode=tiling,
                full_dims=(w, h) if tiling else None,
                bounds_override=bounds,
                apply_layout=False,
                readback_metrics=False,
            )
            renders.append(tex.readback()[:, :, :3].copy())
            assert [name for name in passes if name.startswith("tile_")] == (tile_passes if tiling else [])
            separate = {"geometry", "normalization", "toning", "finish", "output_encode"}
            assert separate & set(passes) == (set() if tiling else separate)
    finally:
        engine.destroy_all()
    assert renders[0].std() > 0.05
    np.testing.assert_allclose(renders[1], renders[0], rtol=0, atol=1e-5)
