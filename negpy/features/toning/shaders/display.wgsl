// A finished print as the screen shows it: through the display's LUT, 8 bits each, 0xffRRGGBB. The
// picture is followed by one of half its size, for a view that draws it small.

struct DisplayUniforms {
    origin: vec2<i32>,  // of the picture on its paper
    size: vec2<i32>,
    small: vec2<i32>,
    lut_size: f32,
};

@group(0) @binding(0) var print_tex: texture_2d<f32>;
@group(0) @binding(1) var lut_tex: texture_3d<f32>;
@group(0) @binding(2) var lut_samp: sampler;
@group(0) @binding(3) var<storage, read_write> pixels: array<u32>;
@group(0) @binding(4) var<uniform> params: DisplayUniforms;

fn shown(at: vec2<i32>) -> vec3<f32> {
    let color = clamp(textureLoad(print_tex, params.origin + at, 0).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    // The nodes sit on texel centers.
    return textureSampleLevel(lut_tex, lut_samp, (color * (params.lut_size - 1.0) + 0.5) / params.lut_size, 0.0).rgb;
}

fn packed(color: vec3<f32>) -> u32 {
    return pack4x8unorm(vec4<f32>(color.bgr, 1.0));
}

// One invocation for a pixel of the small picture and the pixels it averages. Both cover the same area, so
// an odd side has a pixel over, which the averages share: each reaches into a third pixel.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let at = vec2<i32>(gid.xy);
    if (any(2 * at >= params.size)) {
        return;
    }
    let over = vec2<f32>(max(params.size - 2 * params.small, vec2<i32>(0))) / vec2<f32>(params.small);
    var weights = array<vec2<f32>, 3>(vec2<f32>(1.0) - vec2<f32>(at) * over, vec2<f32>(1.0), vec2<f32>(at + 1) * over);
    var sum = vec3<f32>(0.0);
    for (var y = 0; y < 3; y++) {
        for (var x = 0; x < 3; x++) {
            let weight = weights[x].x * weights[y].y;
            let own = x < 2 && y < 2;
            if (!own && weight == 0.0) {
                continue;
            }
            let p = 2 * at + vec2<i32>(x, y);
            let color = shown(min(p, params.size - 1));
            sum += weight * color;
            if (own && all(p < params.size)) {
                pixels[p.y * params.size.x + p.x] = packed(color);
            }
        }
    }
    if (all(at < params.small)) {
        let area = (2.0 + over.x) * (2.0 + over.y);
        pixels[params.size.x * params.size.y + at.y * params.small.x + at.x] = packed(sum / area);
    }
}
