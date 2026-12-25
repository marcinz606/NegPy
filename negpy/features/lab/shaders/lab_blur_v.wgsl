// Vertical half of the two blurs that lab_blur_h.wgsl starts, with the same taps. Writes (blurred L*,
// original L*, 0, 0) for sharpening and (blurred a*, blurred b*, 0, 0) for Chroma Denoise to a texture
// each, as either can be reused while the other changes. lab.wgsl reads both.
struct LabUniforms {
    sharpen: f32,
    chroma_denoise: f32,
    saturation: f32,
    glow_amount: f32,
    halation_strength: f32,
    scale_factor: f32,
    sharpen_radius_px: f32,
    sharpen_masking: f32,
    sharpen_method: f32,
    skin_protection: f32,
    chroma_radius_px: f32,
    _pad3: f32,
};

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: LabUniforms;
@group(0) @binding(3) var<storage, read> sharpen_w: array<f32>;
@group(0) @binding(4) var<storage, read> chroma_w: array<f32>;
@group(0) @binding(5) var chroma_out: texture_storage_2d<rgba32float, write>;

// Off where only the other blur is needed. Its outputs are then not written.
override SHARPEN: bool = true;
override CHROMA: bool = true;

// Each workgroup is a run of pixels along the blur. It loads the run and the taps past both ends once
// into workgroup memory, where every pixel finds its own taps; reading them from the texture per pixel
// takes twice as long.
const RUN: i32 = 128;
// The longest half-width gaussian_kernel_1d gives.
const REACH: i32 = 255;
var<workgroup> run_l: array<f32, RUN + 2 * REACH>;
var<workgroup> run_ab: array<vec2<f32>, RUN + 2 * REACH>;

// cv2's default border mode (BORDER_REFLECT_101) — mirrors the CPU blur.
fn reflect_101(c: i32, n: i32) -> i32 {
    var v = c;
    if (v < 0) { v = -v; }
    if (v >= n) { v = 2 * (n - 1) - v; }
    return clamp(v, 0, n - 1);
}

@compute @workgroup_size(1, 128)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let dims = vec2<i32>(textureDimensions(input_tex));
    let coords = vec2<i32>(i32(gid.x), i32(gid.y));
    let rs = i32(params.sharpen_radius_px);
    let rc = i32(params.chroma_radius_px);
    let r = max(select(0, rs, SHARPEN), select(0, rc, CHROMA));

    let first = i32(wid.y) * RUN - r;
    for (var k = i32(lid.y); k < RUN + 2 * r; k += RUN) {
        let sy = reflect_101(first + k, dims.y);
        let tap = textureLoad(input_tex, vec2<i32>(coords.x, sy), 0);
        run_l[k] = tap.x;
        run_ab[k] = tap.zw;
    }
    workgroupBarrier();
    if (coords.x >= dims.x || coords.y >= dims.y) { return; }

    let c = i32(lid.y) + r;
    var acc_l = 0.0;
    var acc_ab = vec2<f32>(0.0);
    if (SHARPEN) {
        for (var i = -rs; i <= rs; i++) { acc_l += run_l[c + i] * sharpen_w[u32(i + rs)]; }
    }
    if (CHROMA) {
        for (var i = -rc; i <= rc; i++) { acc_ab += run_ab[c + i] * chroma_w[u32(i + rc)]; }
    }
    if (SHARPEN) {
        textureStore(output_tex, coords, vec4<f32>(acc_l, textureLoad(input_tex, coords, 0).y, 0.0, 0.0));
    }
    if (CHROMA) {
        textureStore(chroma_out, coords, vec4<f32>(acc_ab, 0.0, 0.0));
    }
}
