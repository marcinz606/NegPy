// Averages a picture down and places it on its paper, a frame (RgbFrame): what resize_area and
// place_on_paper do for one assembled in host memory. `axis_x` and `axis_y` hold resize_area's taps,
// `taps + 1` floats for each output position: the first source pixel, then a weight for each
// pixel from there on.

struct PaperUniforms {
    color: vec4<f32>,
    offset: vec2<i32>,
    content: vec2<i32>,
    taps: vec2<i32>,
    source: vec2<i32>,
    paper: vec2<i32>,
    packed: i32,  // 1 to read `source`, 0 for `source_tex`
};

@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var source_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> paper: array<f32>;
@group(0) @binding(3) var<storage, read> axis_x: array<f32>;
@group(0) @binding(4) var<storage, read> axis_y: array<f32>;
@group(0) @binding(5) var<uniform> params: PaperUniforms;

fn source_at(at: vec2<i32>) -> vec3<f32> {
    if (params.packed == 0) {
        return textureLoad(source_tex, at, 0).rgb;
    }
    let i = 3 * (at.y * params.source.x + at.x);
    return vec3<f32>(source[i], source[i + 1], source[i + 2]);
}

fn put(at: vec2<i32>, color: vec3<f32>) {
    let i = 3 * (at.y * params.paper.x + at.x);
    paper[i] = color.r;
    paper[i + 1] = color.g;
    paper[i + 2] = color.b;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let at = vec2<i32>(gid.xy);
    if (any(at >= params.paper)) {
        return;
    }
    let p = at - params.offset;
    if (any(p < vec2<i32>(0)) || any(p >= params.content)) {
        put(at, params.color.rgb);
        return;
    }
    let last = params.source - 1;
    let ix = p.x * (params.taps.x + 1);
    let iy = p.y * (params.taps.y + 1);
    let first = vec2<i32>(i32(axis_x[ix]), i32(axis_y[iy]));
    var sum = vec3<f32>(0.0);
    for (var j = 0; j < params.taps.y; j++) {
        let wy = axis_y[iy + 1 + j];
        if (wy == 0.0) {
            continue;
        }
        let y = min(first.y + j, last.y);
        var row = vec3<f32>(0.0);
        for (var i = 0; i < params.taps.x; i++) {
            row += source_at(vec2<i32>(min(first.x + i, last.x), y)) * axis_x[ix + 1 + i];
        }
        sum += row * wy;
    }
    put(at, sum);
}
