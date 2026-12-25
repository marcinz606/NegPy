// Writes a rectangle of a texture into a frame (RgbFrame): red, green and blue of each pixel in a row.

struct PackUniforms {
    origin: vec2<u32>,  // in the texture
    at: vec2<u32>,      // in the frame
    size: vec2<u32>,
    width: u32,         // of the frame
};

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> frame: array<f32>;
@group(0) @binding(2) var<uniform> params: PackUniforms;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= params.size)) {
        return;
    }
    let color = textureLoad(input_tex, params.origin + gid.xy, 0).rgb;
    let p = params.at + gid.xy;
    let i = 3u * (p.y * params.width + p.x);
    frame[i] = color.r;
    frame[i + 1u] = color.g;
    frame[i + 2u] = color.b;
}
