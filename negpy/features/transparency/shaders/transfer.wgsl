// Transparency transfer curve — GPU mirror of features/transparency/logic.py.
// Replaces the print curve (exposure.wgsl) for every slide.
// Every term vanishes at its neutral value so the default render is an exact
// pass-through of the capture, matching the CPU path bit-for-bit closely enough
// for test_transparency_transfer.py's parity bound.

struct TransferUniforms {
    exposure_offset: f32,
    contrast: f32,
    density_range: f32,
    zone_k: f32,
    pivot: f32,
    toe_knee: f32,
    sh_knee: f32,
    baseline_gain: f32,
    // Per-channel knee heights (toe.w = the knee width of both knees) and WB density offsets.
    toe: vec4<f32>,
    shoulder: vec4<f32>,
    cmy: vec4<f32>,
    // Zone Density: (shadow ΔD, highlight ΔD, shadow centre, highlight centre).
    zone: vec4<f32>,
    // Shadows/Highlights WB: xyz = shadow CMY density offset, w = split centre.
    shadow_cmy: vec4<f32>,
    // Shadows/Highlights WB: xyz = highlight CMY density offset, w = split sharpness.
    highlight_cmy: vec4<f32>,
    // x = width of the black taper, in density. y = positive_source (nonzero skips
    // display_rendering below). z = Hue Trim in radians. w unused.
    zone_taper: vec4<f32>,
    // Cast Removal affine on density: per-channel gain and offset (w lane unused).
    cast_gain: vec4<f32>,
    cast_offset: vec4<f32>,
    // Dye Separation: xyz = per-channel k (global + trim; no paper matrix to compose
    // the trims into instead). w = Separation Damping (0 = off).
    separation: vec4<f32>,
    // B&W slide: xyz = collapse weights, w = on. Mirrors TransferProcessor's mono_weights.
    mono: vec4<f32>,
    // Dodge & Burn, mirroring negpy_core/src/transfer.rs: x = density of one stop, y = on,
    // z = the filter planes are in use. w unused.
    local: vec4<f32>,
    // xyz = density of one filtration stop, ahead of the contrast.
    filter_stop: vec4<f32>,
    // x = tone-limited masks, y = the frame's ISO-R grade, zw = the ladder it is clamped to.
    key_meta: vec4<f32>,
    // Per tone-limited mask: (stops, ISO-R delta, e0, e1), then its filtration stops.
    keyed: array<vec4<f32>, 4>,
    key_filter: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var input_tex: texture_2d<f32>;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> params: TransferUniforms;
// Dodge & Burn (compute_local_maps): r = stops (positive darkens), b = ISO-R deltas; g is the
// print's flash, always 0 here. Then the tone-limited masks' alphas and the filtration planes.
@group(0) @binding(3) var ev_tex: texture_2d<f32>;
@group(0) @binding(4) var key_tex: texture_2d<f32>;
@group(0) @binding(5) var filter_tex: texture_2d<f32>;

// width * log(1 + exp(x / width)), overflow-safe; mirrors softplus in negpy_core/src/transfer.rs.
fn softplus(x: f32, width: f32) -> f32 {
    let t = x / width;
    return width * (log(1.0 + exp(-abs(t))) + max(t, 0.0));
}

// Scene-linear -> display-linear: Narkowicz's closed-form fit to the ACES RRT + sRGB
// ODT. Mirrors logic.py::display_rendering — a published filmic curve with a real
// toe and shoulder, so highlights roll off to display white instead of stopping at
// wherever the sensor's white level fell.
fn display_rendering(v: f32) -> f32 {
    let x = max(v, 0.0);
    let num = x * (2.51 * x + 0.03);
    let den = x * (2.43 * x + 0.59) + 0.14;
    return clamp(num / max(den, 1e-8), 0.0, 1.0);
}

// Working-space OETF (Adobe RGB: pure 563/256 gamma). The GPU exposure stage emits
// display-encoded values — every stage behind it expects that — so the transfer curve
// has to encode here too. The CPU mirror encodes once at the end of the engine instead.
fn oetf_encode(t: f32) -> f32 {
    let x = max(t, 0.0);
    return pow(x, 0.45470693);
}

// Copy of lab.wgsl's rgb_to_lab/lab_to_rgb (Adobe RGB 1998, D65, scene-linear); WGSL has no includes,
// so a primaries or white-point change updates lab.wgsl, exposure.wgsl and transfer.wgsl.
fn hue_rgb_to_lab(rgb: vec3<f32>) -> vec3<f32> {
    let r = max(rgb.r, 0.0);
    let g = max(rgb.g, 0.0);
    let b = max(rgb.b, 0.0);

    var x = r * 0.5767309 + g * 0.1855540 + b * 0.1881852;
    var y = r * 0.2973769 + g * 0.6273491 + b * 0.0752741;
    var z = r * 0.0270343 + g * 0.0706872 + b * 0.9911085;

    x = x / 0.95047;
    y = y / 1.00000;
    z = z / 1.08883;

    if (x > 0.008856) { x = pow(x, 1.0/3.0); } else { x = (7.787 * x) + (16.0 / 116.0); }
    if (y > 0.008856) { y = pow(y, 1.0/3.0); } else { y = (7.787 * y) + (16.0 / 116.0); }
    if (z > 0.008856) { z = pow(z, 1.0/3.0); } else { z = (7.787 * z) + (16.0 / 116.0); }

    return vec3<f32>((116.0 * y) - 16.0, 500.0 * (x - y), 200.0 * (y - z));
}

fn hue_lab_to_rgb(lab: vec3<f32>) -> vec3<f32> {
    var y = (lab.x + 16.0) / 116.0;
    var x = lab.y / 500.0 + y;
    var z = y - lab.z / 200.0;

    if (pow(x, 3.0) > 0.008856) { x = pow(x, 3.0); } else { x = (x - 16.0 / 116.0) / 7.787; }
    if (pow(y, 3.0) > 0.008856) { y = pow(y, 3.0); } else { y = (y - 16.0 / 116.0) / 7.787; }
    if (pow(z, 3.0) > 0.008856) { z = pow(z, 3.0); } else { z = (z - 16.0 / 116.0) / 7.787; }

    x = x * 0.95047;
    y = y * 1.00000;
    z = z * 1.08883;

    let r = x * 2.0413690 + y * -0.5649464 + z * -0.3446944;
    let g = x * -0.9692660 + y * 1.8760108 + z * 0.0415560;
    let b = x * 0.0134474 + y * -0.1183897 + z * 1.0154096;

    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

// One pixel's effective dye-separation k; mirrors separation_damping_gain in
// exposure/logic.py. 0.35 mirrors separation_damping_ref_spread in models.py and
// the copy in exposure.wgsl -- change all three. Copied here because WGSL has no
// includes.
fn separation_damping_gain(k: f32, damping: f32, chroma: f32) -> f32 {
    if (k <= 0.0) {
        return 0.0;
    }
    let h = (0.35 - chroma) / (0.35 + chroma);
    return min(pow(k, (1.0 - damping) + damping * h), 3.0);
}

// A tone-limited mask's weight; mirrors exposure.wgsl's.
fn tone_key_weight(lum: f32, e0: f32, e1: f32) -> f32 {
    let t = clamp((lum - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// The masks at one pixel: xyz = density ahead of the contrast, w = a factor on the contrast.
// The frame's filtration and the masks' print the same at every Grade, so both are divided by it.
fn local_masks(norm: vec3<f32>, coords: vec2<i32>) -> vec4<f32> {
    if (params.local.y == 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let maps = textureLoad(ev_tex, coords, 0);
    var ev = maps.r;
    var dr = maps.b;
    var filtration = vec3<f32>(0.0);
    if (params.local.z != 0.0) {
        filtration = textureLoad(filter_tex, coords, 0).rgb;
    }
    let n_key = i32(params.key_meta.x);
    if (n_key > 0) {
        // The capture's own tone: no mask can move the pixels it selects.
        let lum = dot(norm, vec3<f32>(0.2974, 0.6273, 0.0753));
        let alphas = textureLoad(key_tex, coords, 0);
        for (var k = 0; k < n_key; k++) {
            let e = params.keyed[k];
            let a = alphas[k] * tone_key_weight(lum, e.z, e.w);
            ev = ev + e.x * a;
            dr = dr + e.y * a;
            filtration = filtration + params.key_filter[k].xyz * a;
        }
    }
    let r0 = params.key_meta.y;
    // r0 / r0 is not always 1 on a GPU, and would shift the slide outside the mask.
    var soft = 1.0;
    if (dr != 0.0) {
        soft = clamp(r0 + dr, params.key_meta.z, params.key_meta.w) / r0;
    }
    let add = vec3<f32>(ev * params.local.x) + filtration * params.filter_stop.xyz * soft
        + params.cmy.xyz * params.density_range * (soft - 1.0);
    return vec4<f32>(add, 1.0 / soft);
}

// One channel's capture density through every control above Dye Separation. Mirrors
// apply_transfer_curve's shape(); `masks` is local_masks at the pixel.
fn shape(d_in: f32, ch: i32, masks: vec4<f32>) -> f32 {
    var d = d_in;

    // Cast Removal: the channel's neutral refs onto green's. First, so every
    // control below shapes the corrected signal.
    d = d * params.cast_gain[ch] + params.cast_offset[ch];

    d = d - params.exposure_offset + params.cmy[ch] * params.density_range + masks[ch];
    d = params.pivot + (d - params.pivot) * (params.contrast * masks.w);

    // Shadows/Highlights WB: regional CMY, mirroring exposure.wgsl's own blend.
    if (params.shadow_cmy[ch] != 0.0 || params.highlight_cmy[ch] != 0.0) {
        let w_sh = 1.0 / (1.0 + exp(-params.highlight_cmy.w * (d - params.shadow_cmy.w)));
        let w_hi = 1.0 - w_sh;
        d = d + params.shadow_cmy[ch] * w_sh + params.highlight_cmy[ch] * w_hi;
    }

    // Zone Density: mid-sparing offsets on the print path's own weights. Positive
    // adds density, so it darkens. After contrast, before the knees — as on the print.
    if (params.zone.x != 0.0 || params.zone.y != 0.0) {
        // Fade the shadow lift out at the bottom of the window. A print bounds a
        // shadow burn at paper black; this curve has no paper, so without the taper a
        // lift walks the black point up with it and the frame stops having blacks.
        let t = clamp((params.density_range - d) / params.zone_taper.x, 0.0, 1.0);
        let taper = t * t * (3.0 - 2.0 * t);
        let w_sh = taper / (1.0 + exp(-params.zone_k * (d - params.zone.z)));
        let w_hi = 1.0 - 1.0 / (1.0 + exp(-params.zone_k * (d - params.zone.w)));
        d = d + params.zone.x * w_sh + params.zone.y * w_hi;
    }

    // Shadows sit at high density, highlights at low, so the toe compresses
    // above its knee and the shoulder below its own.
    let t = params.toe[ch];
    if (t != 0.0) {
        d = d - t * softplus(d - params.toe_knee, params.toe.w);
    }
    let s = params.shoulder[ch];
    if (s != 0.0) {
        d = d + s * softplus(params.sh_knee - d, params.toe.w);
    }

    return d;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(input_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }

    let coords = vec2<i32>(i32(gid.x), i32(gid.y));
    var norm = textureLoad(input_tex, coords, 0).rgb;
    // B&W: one weighted density before the curve, in matmul_3x3's fma order.
    if (params.mono.w != 0.0) {
        let v = fma(norm.b, params.mono.z, fma(norm.g, params.mono.y, norm.r * params.mono.x));
        norm = vec3<f32>(v, v, v);
    }

    var res: vec3<f32>;
    var dens: vec3<f32>;
    let capture = norm * params.density_range;
    let masks = local_masks(norm, coords);
    for (var ch = 0; ch < 3; ch++) {
        dens[ch] = shape(capture[ch], ch, masks);
    }

    // Dye Separation: each channel scales its own deviation from a reference density by
    // its own k: the mean of the channels, each softly capped on the capture and then
    // shaped. Mirrors logic.py (see apply_transfer_curve); 2.5, 1.5 and 0.15 mirror
    // SEPARATION_CAP_LEVEL/SPREAD/SOFTNESS.
    // Separation Damping makes each channel's k chroma-dependent per pixel, from the
    // same chroma but each channel's own k (see separation_damping_gain).
    if (any(params.separation.xyz != vec3<f32>(1.0))) {
        let d_lo = min(capture.x, min(capture.y, capture.z));
        let cap = 2.5 + softplus(d_lo + (1.5 - 2.5), 0.15);
        let capped = vec3<f32>(
            shape(cap - softplus(cap - capture.x, 0.15), 0, masks),
            shape(cap - softplus(cap - capture.y, 0.15), 1, masks),
            shape(cap - softplus(cap - capture.z, 0.15), 2, masks),
        );
        let d_ref = (capped.x + capped.y + capped.z) / 3.0;
        let e = dens - vec3<f32>(d_ref);
        if (params.separation.w > 0.0) {
            let c = capped - vec3<f32>(d_ref);
            let chroma = sqrt(((c.x - c.y) * (c.x - c.y) + (c.y - c.z) * (c.y - c.z) + (c.x - c.z) * (c.x - c.z)) / 3.0);
            let k_eff = vec3<f32>(
                separation_damping_gain(params.separation.x, params.separation.w, chroma),
                separation_damping_gain(params.separation.y, params.separation.w, chroma),
                separation_damping_gain(params.separation.z, params.separation.w, chroma),
            );
            dens = vec3<f32>(d_ref) + k_eff * e;
        } else {
            dens = vec3<f32>(d_ref) + params.separation.xyz * e;
        }
    }

    var lin: vec3<f32>;
    for (var ch = 0; ch < 3; ch++) {
        // Baseline + display rendering last: the controls above shape the scene. A
        // positive source skips both (baseline_gain arrives as 1.0), matching
        // logic.py::apply_transfer_curve.
        let scene = pow(10.0, -dens[ch]) * params.baseline_gain;
        if (params.zone_taper.y != 0.0) {
            lin[ch] = clamp(scene, 0.0, 1.0);
        } else {
            lin[ch] = display_rendering(scene);
        }
    }

    // B&W: luma after the curve, so per-channel trims cannot tint. Mirrors TransferProcessor.
    if (params.mono.w != 0.0) {
        let l = dot(lin, vec3<f32>(0.2974, 0.6273, 0.0753));
        lin = vec3<f32>(l, l, l);
    }

    // Hue Trim before the encode, as the CPU rotates this buffer (features/process/hue.py).
    if (params.zone_taper.z != 0.0) {
        let lab = hue_rgb_to_lab(lin);
        let c = cos(params.zone_taper.z);
        let s = sin(params.zone_taper.z);
        let rotated = vec3<f32>(lab.x, lab.y * c - lab.z * s, lab.y * s + lab.z * c);
        lin = clamp(hue_lab_to_rgb(rotated), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    for (var ch = 0; ch < 3; ch++) {
        res[ch] = oetf_encode(lin[ch]);
    }

    textureStore(output_tex, coords, vec4<f32>(res, 1.0));
}
