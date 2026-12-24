// Horizontal half of two separable blurs: L* for sharpening, and CIELAB a*/b* for the Chroma Denoise
// low-pass. Taps come from gaussian_kernel_1d in features/lab/logic.py, uploaded verbatim (sharpen_k and
// chroma_k buffers), so kernel support and weights are bit-identical to the CPU cv2.sepFilter2D calls.
// Writes (h-blurred L*, original L*, h-blurred a*, h-blurred b*); lab_blur_v.wgsl finishes both.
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

// Working-space TRC (Adobe RGB 1998: pure 563/256 gamma) — mirrors oetf_decode in lab.wgsl.
fn oetf_decode(c: vec3<f32>) -> vec3<f32> {
    let e = max(c, vec3<f32>(0.0));
    return pow(e, vec3<f32>(2.19921875));
}

// CIELAB L* from linear Adobe RGB: L* depends only on Y, so just the Y row of
// the RGB->XYZ matrix (D65, Yn=1; matches rgb_to_lab in lab.wgsl / CPU kernel).
fn lab_l(rgb: vec3<f32>) -> f32 {
    var y = max(rgb.r, 0.0) * 0.2973769 + max(rgb.g, 0.0) * 0.6273491 + max(rgb.b, 0.0) * 0.0752741;
    if (y > 0.008856) { y = pow(y, 1.0 / 3.0); } else { y = (7.787 * y) + (16.0 / 116.0); }
    return (116.0 * y) - 16.0;
}

// CIELAB a*/b* of linear Adobe RGB (D65) — the chroma half of rgb_to_lab in lab.wgsl.
fn lab_ab(rgb: vec3<f32>) -> vec2<f32> {
    let r = max(rgb.r, 0.0);
    let g = max(rgb.g, 0.0);
    let b = max(rgb.b, 0.0);
    var x = (r * 0.5767309 + g * 0.1855540 + b * 0.1881852) / 0.95047;
    var y = r * 0.2973769 + g * 0.6273491 + b * 0.0752741;
    var z = (r * 0.0270343 + g * 0.0706872 + b * 0.9911085) / 1.08883;
    if (x > 0.008856) { x = pow(x, 1.0/3.0); } else { x = (7.787 * x) + (16.0 / 116.0); }
    if (y > 0.008856) { y = pow(y, 1.0/3.0); } else { y = (7.787 * y) + (16.0 / 116.0); }
    if (z > 0.008856) { z = pow(z, 1.0/3.0); } else { z = (7.787 * z) + (16.0 / 116.0); }
    return vec2<f32>(500.0 * (x - y), 200.0 * (y - z));
}

// cv2's default border mode (BORDER_REFLECT_101) — mirrors the CPU blur.
fn reflect_101(c: i32, n: i32) -> i32 {
    var v = c;
    if (v < 0) { v = -v; }
    if (v >= n) { v = 2 * (n - 1) - v; }
    return clamp(v, 0, n - 1);
}

@compute @workgroup_size(128, 1)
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

    let first = i32(wid.x) * RUN - r;
    for (var k = i32(lid.x); k < RUN + 2 * r; k += RUN) {
        let sx = reflect_101(first + k, dims.x);
        let rgb = oetf_decode(textureLoad(input_tex, vec2<i32>(sx, coords.y), 0).rgb);
        if (SHARPEN) { run_l[k] = lab_l(rgb); }
        if (CHROMA) { run_ab[k] = lab_ab(rgb); }
    }
    workgroupBarrier();
    if (coords.x >= dims.x || coords.y >= dims.y) { return; }

    let c = i32(lid.x) + r;
    var acc_l = 0.0;
    var acc_ab = vec2<f32>(0.0);
    if (SHARPEN) {
        for (var i = -rs; i <= rs; i++) { acc_l += run_l[c + i] * sharpen_w[u32(i + rs)]; }
    }
    if (CHROMA) {
        for (var i = -rc; i <= rc; i++) { acc_ab += run_ab[c + i] * chroma_w[u32(i + rc)]; }
    }
    textureStore(output_tex, coords, vec4<f32>(acc_l, run_l[c], acc_ab));
}
