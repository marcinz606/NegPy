// A finished print at a whole fraction of its size: each pixel is the average of `times` by `times` of the print.

struct ShrinkUniforms {
    origin: vec2<i32>,  // of the picture on the print
    size: vec2<i32>,    // of what is written
    times: i32,
};

@group(0) @binding(0) var print_tex: texture_2d<f32>;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: ShrinkUniforms;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let at = vec2<i32>(gid.xy);
    if (any(at >= params.size)) {
        return;
    }
    let first = params.origin + at * params.times;
    var sum = vec3<f32>(0.0);
    for (var y = 0; y < params.times; y++) {
        for (var x = 0; x < params.times; x++) {
            sum += textureLoad(print_tex, first + vec2<i32>(x, y), 0).rgb;
        }
    }
    textureStore(output_tex, at, vec4<f32>(sum / f32(params.times * params.times), 1.0));
}
