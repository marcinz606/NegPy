struct GeometryUniforms {
    rotation: i32,      // 0, 1, 2, 3 (multipled by 90 deg)
    fine_rotation: f32, // degrees
    flip_h: i32,        // 0 or 1
    flip_v: i32,        // 0 or 1
    distortion: vec4<f32>, // (k1, scale_to_fill, warped, _) — radial lens correction, and 1 where a warp resamples the frame
    // Keystone inverse in [0,1] coords, rows packed as (h00,h01,h02,h10) and
    // (h11,h12,h20,h21); h22 is 1. Built by keystone_inverse_normalized on the CPU, so
    // the quad is never derived twice. All zeros = no keystone.
    keystone_a: vec4<f32>,
    keystone_b: vec4<f32>,
    place: vec4<i32>, // PLACED only: where the frame lies in the output, as x, y, width, height
};

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: GeometryUniforms;

// True in the pipeline for tiles, whose output can be larger than the frame. The rest of it repeats
// the frame's edge.
override PLACED: bool = false;

fn safeLoad(tex: texture_2d<f32>, coords: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    let x = clamp(coords.x, 0, dims.x - 1);
    let y = clamp(coords.y, 0, dims.y - 1);
    return textureLoad(tex, vec2<i32>(x, y), 0);
}

fn textureSampleBilinear(tex: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let udims = textureDimensions(tex);
    let dims = vec2<i32>(i32(udims.x), i32(udims.y));
    let fdims = vec2<f32>(f32(dims.x), f32(dims.y));
    
    let pixel = uv * fdims - 0.5;
    let c00 = floor(pixel);
    let c11 = c00 + 1.0;
    
    let t = pixel - c00;
    let w00 = (1.0 - t.x) * (1.0 - t.y);
    let w10 = t.x * (1.0 - t.y);
    let w01 = (1.0 - t.x) * t.y;
    let w11 = t.x * t.y;
    
    let i00 = vec2<i32>(i32(c00.x), i32(c00.y));
    let i10 = vec2<i32>(i32(c11.x), i32(c00.y));
    let i01 = vec2<i32>(i32(c00.x), i32(c11.y));
    let i11 = vec2<i32>(i32(c11.x), i32(c11.y));
    
    let v00 = safeLoad(tex, i00, dims);
    let v10 = safeLoad(tex, i10, dims);
    let v01 = safeLoad(tex, i01, dims);
    let v11 = safeLoad(tex, i11, dims);
    
    return v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11;
}

fn cubicWeights(t: f32) -> vec4<f32> {
    return vec4<f32>(
        ((-0.75 * t + 1.5) * t - 0.75) * t,
        (1.25 * t - 2.25) * t * t + 1.0,
        ((-1.25 * t + 1.5) * t + 0.75) * t,
        (0.75 * t - 0.75) * t * t,
    );
}

// Mirrors `straighten` in the core: bicubic, held to the range of the four pixels around the point.
fn textureSampleSharp(tex: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(tex));
    let pixel = uv * vec2<f32>(dims) - 0.5;
    let base = floor(pixel);
    let at = vec2<i32>(base);
    let wx = cubicWeights(pixel.x - base.x);
    let wy = cubicWeights(pixel.y - base.y);

    let v00 = safeLoad(tex, at, dims);
    let v10 = safeLoad(tex, at + vec2<i32>(1, 0), dims);
    let v01 = safeLoad(tex, at + vec2<i32>(0, 1), dims);
    let v11 = safeLoad(tex, at + vec2<i32>(1, 1), dims);
    var sum = (v00 * wx.y + v10 * wx.z) * wy.y + (v01 * wx.y + v11 * wx.z) * wy.z;
    for (var i = 0; i < 4; i++) {
        let x = at.x + i - 1;
        let y = at.y + i - 1;
        sum += (safeLoad(tex, vec2<i32>(x, at.y - 1), dims) * wy.x + safeLoad(tex, vec2<i32>(x, at.y + 2), dims) * wy.w) * wx[i];
        if (i == 1 || i == 2) {
            sum += (safeLoad(tex, vec2<i32>(at.x - 1, y), dims) * wx.x + safeLoad(tex, vec2<i32>(at.x + 2, y), dims) * wx.w) * wy[i];
        }
    }
    return clamp(sum, min(min(v00, v10), min(v01, v11)), max(max(v00, v10), max(v01, v11)));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var out_dims = textureDimensions(output_tex);
    if (gid.x >= out_dims.x || gid.y >= out_dims.y) {
        return;
    }

    let coords = vec2<i32>(i32(gid.x), i32(gid.y));
    var at = coords;
    if (PLACED) {
        out_dims = vec2<u32>(params.place.zw);
        at = coords - params.place.xy;
    }
    var out_uv = vec2<f32>(f32(at.x) + 0.5, f32(at.y) + 0.5) / vec2<f32>(f32(out_dims.x), f32(out_dims.y));

    // Inverse keystone. It is the last forward op, so it is undone first, before the
    // frame is centred. Mirrors apply_keystone on the CPU via the matrix it built.
    let ka = params.keystone_a;
    let kb = params.keystone_b;
    if (ka.x != 0.0 || ka.y != 0.0 || kb.z != 0.0 || kb.w != 0.0) {
        let den = kb.z * out_uv.x + kb.w * out_uv.y + 1.0;
        if (abs(den) > 1e-12) {
            out_uv = vec2<f32>(
                (ka.x * out_uv.x + ka.y * out_uv.y + ka.z) / den,
                (ka.w * out_uv.x + kb.x * out_uv.y + kb.y) / den,
            );
        }
    }

    // 1. Center UV
    var uv = out_uv - 0.5;

    let out_aspect = f32(out_dims.x) / f32(out_dims.y);

    // Inverse radial lens distortion (last forward op -> undone first). Mirrors
    // apply_radial_distortion on the CPU; half-diagonal normalized.
    let k1 = params.distortion.x;
    if (k1 != 0.0) {
        let dscale = params.distortion.y;
        var p = vec2<f32>(uv.x * out_aspect, uv.y) * dscale;
        let norm = 0.5 * sqrt(out_aspect * out_aspect + 1.0);
        let rn = length(p) / norm;
        p = p * (1.0 + k1 * rn * rn);
        uv = vec2<f32>(p.x / out_aspect, p.y);
    }

    // 2. Inverse Fine Rotation
    if (params.fine_rotation != 0.0) {
        let rad = radians(params.fine_rotation);
        let c = cos(rad);
        let s = sin(rad);
        let corrected_x = uv.x * out_aspect;
        let rx = corrected_x * c - uv.y * s;
        let ry = corrected_x * s + uv.y * c;
        uv.x = rx / out_aspect;
        uv.y = ry;
    }

    // 3. Inverse Flip
    if (params.flip_h == 1) { uv.x = -uv.x; }
    if (params.flip_v == 1) { uv.y = -uv.y; }

    // 4. Inverse 90-degree steps
    let k = params.rotation % 4;
    var temp_uv = uv;
    if (k == 1) {
        temp_uv.x = -uv.y;
        temp_uv.y = uv.x;
    } else if (k == 2) {
        temp_uv.x = -uv.x;
        temp_uv.y = -uv.y;
    } else if (k == 3) {
        temp_uv.x = uv.y;
        temp_uv.y = -uv.x;
    }
    uv = temp_uv;

    // 5. Un-center and sample
    uv = uv + 0.5;

    var color: vec4<f32>;
    if (params.distortion.z != 0.0) {
        color = textureSampleSharp(input_tex, uv);
    } else {
        color = textureSampleBilinear(input_tex, uv);
    }
    textureStore(output_tex, coords, color);
}
