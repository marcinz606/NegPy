// Proof Scopes: the content texture through the soft proof, back in scene-linear working
// space, for the scope passes to bin. Trilinear like negpy_core display::apply_lut_f32.
@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba32float, write>;
// lut[0] is the grid size n; then n*n*n RGB nodes indexed [r, g, b].
@group(0) @binding(2) var<storage, read> lut: array<f32>;

const ENCODE = 0.45470693; // 256 / 563, the working OETF of metrics.wgsl
const DECODE = 2.19921875; // 563 / 256

fn node(i: u32, c: u32) -> f32 {
    return lut[1u + i * 3u + c];
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(input_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coords = vec2<i32>(i32(gid.x), i32(gid.y));
    let src = textureLoad(input_tex, coords, 0);
    let n = u32(lut[0]);
    let pos = pow(clamp(src.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(ENCODE)) * f32(n - 1u);
    let idx = min(vec3<u32>(floor(pos)), vec3<u32>(n - 2u));
    let d = pos - vec3<f32>(idx);
    let base = (idx.x * n + idx.y) * n + idx.z;
    let sg = n;
    let sr = n * n;
    var out = vec3<f32>(0.0);
    for (var c = 0u; c < 3u; c++) {
        let c00 = mix(node(base, c), node(base + 1u, c), d.z);
        let c01 = mix(node(base + sg, c), node(base + sg + 1u, c), d.z);
        let c10 = mix(node(base + sr, c), node(base + sr + 1u, c), d.z);
        let c11 = mix(node(base + sr + sg, c), node(base + sr + sg + 1u, c), d.z);
        out[c] = mix(mix(c00, c01, d.y), mix(c10, c11, d.y), d.x);
    }
    textureStore(output_tex, coords, vec4<f32>(pow(clamp(out, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(DECODE)), src.a));
}
