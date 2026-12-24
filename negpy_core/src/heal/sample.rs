//! Pixel sampling: reflected borders, interpolation, box filters and donor steps in log space.

use super::*;

#[inline]
pub(super) fn reflect101(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let mut m = idx % period;
    if m < 0 {
        m += period;
    }
    if m >= len as isize {
        m = period - m;
    }
    m as usize
}

#[inline]
pub(super) fn sanitize_trans(v: f32) -> f32 {
    if !v.is_finite() {
        if v.is_nan() || v <= 0.0 {
            LOG_FLOOR
        } else {
            LOG_CEIL
        }
    } else {
        v.clamp(LOG_FLOOR, LOG_CEIL)
    }
}

#[inline]
pub(super) fn luma_log(v: [f32; 3]) -> f32 {
    (v[0] * LUMA_R + v[1] * LUMA_G) + v[2] * LUMA_B
}

/// Deterministic SplitMix64 PRNG so PatchMatch random search produces identical bits on every OS.
pub(super) struct Rng64(pub(super) u64);

impl Rng64 {
    #[inline]
    pub(super) fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    pub(super) fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 32) as u32
    }

    #[inline]
    pub(super) fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
        if hi <= lo {
            return lo;
        }
        let span = (hi - lo + 1) as u32;
        lo + (self.next_u32() % span) as i32
    }
}

/// Separable `3x3` `[1, 2, 1] / 4` structure filter (`sigma ≈ 0.85 px`) used ONLY inside fine-level
/// `patch_distance` so PatchMatch compares underlying structure rather than penalizing authentic
/// donor film grain against the smooth Screened-Poisson hole interior.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
pub(super) fn smooth3_rgb(img: &[[f32; 3]], (h, w): (usize, usize)) -> Vec<[f32; 3]> {
    let n = h * w;
    let mut tmp = vec![[0.0f32; 3]; n];
    if w >= 2 {
        for y in 0..h {
            let row = y * w;
            let a0 = img[row];
            let c0 = img[row + 1];
            tmp[row] = [
                0.25 * (3.0 * a0[0] + c0[0]),
                0.25 * (3.0 * a0[1] + c0[1]),
                0.25 * (3.0 * a0[2] + c0[2]),
            ];
            for x in 1..w - 1 {
                let a = img[row + x - 1];
                let b = img[row + x];
                let c = img[row + x + 1];
                tmp[row + x] = [
                    0.25 * (a[0] + 2.0 * b[0] + c[0]),
                    0.25 * (a[1] + 2.0 * b[1] + c[1]),
                    0.25 * (a[2] + 2.0 * b[2] + c[2]),
                ];
            }
            let al = img[row + w - 2];
            let bl = img[row + w - 1];
            tmp[row + w - 1] = [
                0.25 * (al[0] + 3.0 * bl[0]),
                0.25 * (al[1] + 3.0 * bl[1]),
                0.25 * (al[2] + 3.0 * bl[2]),
            ];
        }
    } else {
        tmp.copy_from_slice(img);
    }
    let mut out = vec![[0.0f32; 3]; n];
    for y in 0..h {
        let ym = y.saturating_sub(1) * w;
        let yr = y * w;
        let yp = (y + 1).min(h - 1) * w;
        let sa = &tmp[ym..ym + w];
        let sb = &tmp[yr..yr + w];
        let sc = &tmp[yp..yp + w];
        let dst = &mut out[yr..yr + w];
        for (((d, &a), &b), &c) in dst.iter_mut().zip(sa).zip(sb).zip(sc) {
            *d = [
                0.25 * (a[0] + 2.0 * b[0] + c[0]),
                0.25 * (a[1] + 2.0 * b[1] + c[1]),
                0.25 * (a[2] + 2.0 * b[2] + c[2]),
            ];
        }
    }
    out
}

#[inline]
pub(super) fn bilerp_rgb(
    buf: &[[f32; 3]],
    (h, w): (usize, usize),
    sx_q8: i32,
    sy_q8: i32,
) -> [f32; 3] {
    let x0 = reflect101((sx_q8 >> 8) as isize, w);
    let x1 = reflect101(((sx_q8 >> 8) + 1) as isize, w);
    let y0 = reflect101((sy_q8 >> 8) as isize, h);
    let y1 = reflect101(((sy_q8 >> 8) + 1) as isize, h);
    let fx = (sx_q8 & 255) as f32 * (1.0 / 256.0);
    let fy = (sy_q8 & 255) as f32 * (1.0 / 256.0);
    let wx0 = 1.0 - fx;
    let wy0 = 1.0 - fy;
    let w00 = wy0 * wx0;
    let w01 = wy0 * fx;
    let w10 = fy * wx0;
    let w11 = fy * fx;
    let p00 = buf[y0 * w + x0];
    let p01 = buf[y0 * w + x1];
    let p10 = buf[y1 * w + x0];
    let p11 = buf[y1 * w + x1];
    [
        (w00 * p00[0] + w01 * p01[0]) + (w10 * p10[0] + w11 * p11[0]),
        (w00 * p00[1] + w01 * p01[1]) + (w10 * p10[1] + w11 * p11[1]),
        (w00 * p00[2] + w01 * p01[2]) + (w10 * p10[2] + w11 * p11[2]),
    ]
}

#[inline]
pub(super) fn bilerp_f32(buf: &[f32], (h, w): (usize, usize), sx_q8: i32, sy_q8: i32) -> f32 {
    let x0 = reflect101((sx_q8 >> 8) as isize, w);
    let x1 = reflect101(((sx_q8 >> 8) + 1) as isize, w);
    let y0 = reflect101((sy_q8 >> 8) as isize, h);
    let y1 = reflect101(((sy_q8 >> 8) + 1) as isize, h);
    let fx = (sx_q8 & 255) as f32 * (1.0 / 256.0);
    let fy = (sy_q8 & 255) as f32 * (1.0 / 256.0);
    let wx0 = 1.0 - fx;
    let wy0 = 1.0 - fy;
    (wy0 * wx0 * buf[y0 * w + x0] + wy0 * fx * buf[y0 * w + x1])
        + (fy * wx0 * buf[y1 * w + x0] + fy * fx * buf[y1 * w + x1])
}

#[inline]
pub(super) fn catmull_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

/// Monotonic `4x4` Catmull-Rom sampler, clamped to the `2x2` cell bounds so rotated edges do not ring.
#[inline]
pub(super) fn catmull_rom_rgb(
    buf: &[[f32; 3]],
    (h, w): (usize, usize),
    sx_q8: i32,
    sy_q8: i32,
) -> [f32; 3] {
    let ix = (sx_q8 >> 8) as isize;
    let iy = (sy_q8 >> 8) as isize;
    let fx = (sx_q8 & 255) as f32 * (1.0 / 256.0);
    let fy = (sy_q8 & 255) as f32 * (1.0 / 256.0);
    let wx = catmull_weights(fx);
    let wy = catmull_weights(fy);

    let xs = [
        reflect101(ix - 1, w),
        reflect101(ix, w),
        reflect101(ix + 1, w),
        reflect101(ix + 2, w),
    ];
    let mut acc = [0.0f32; 3];
    for (ky, &wy_k) in wy.iter().enumerate() {
        let ry = reflect101(iy + ky as isize - 1, h) * w;
        let p0 = buf[ry + xs[0]];
        let p1 = buf[ry + xs[1]];
        let p2 = buf[ry + xs[2]];
        let p3 = buf[ry + xs[3]];
        for c in 0..3 {
            let row_v = (wx[0] * p0[c] + wx[1] * p1[c]) + (wx[2] * p2[c] + wx[3] * p3[c]);
            acc[c] += wy_k * row_v;
        }
    }
    let y1 = reflect101(iy, h) * w;
    let y2 = reflect101(iy + 1, h) * w;
    let c00 = buf[y1 + xs[1]];
    let c01 = buf[y1 + xs[2]];
    let c10 = buf[y2 + xs[1]];
    let c11 = buf[y2 + xs[2]];
    for c in 0..3 {
        let lo = c00[c].min(c01[c]).min(c10[c].min(c11[c]));
        let hi = c00[c].max(c01[c]).max(c10[c].max(c11[c]));
        acc[c] = acc[c].clamp(lo, hi);
    }
    acc
}

/// Separable `(2*rad + 1) x (2*rad + 1)` sliding-window box filter in `O(N)` time, independent of `rad`.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
pub(super) fn smooth_box_rgb(
    img: &[[f32; 3]],
    rad: isize,
    (h, w): (usize, usize),
) -> Vec<[f32; 3]> {
    let r = rad.max(1);
    let inv = 1.0 / (2 * r + 1) as f32;
    let n = h * w;
    let mut tmp = vec![[0.0f32; 3]; n];
    for y in 0..h {
        let row = y * w;
        let mut acc = [0.0f32; 3];
        for k in -r..=r {
            let v = img[row + reflect101(k, w)];
            acc[0] += v[0];
            acc[1] += v[1];
            acc[2] += v[2];
        }
        tmp[row] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
        for x in 1..w {
            let v_out = img[row + reflect101(x as isize - r - 1, w)];
            let v_in = img[row + reflect101(x as isize + r, w)];
            acc[0] += v_in[0] - v_out[0];
            acc[1] += v_in[1] - v_out[1];
            acc[2] += v_in[2] - v_out[2];
            tmp[row + x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
        }
    }
    let mut out = vec![[0.0f32; 3]; n];
    for x in 0..w {
        let mut acc = [0.0f32; 3];
        for k in -r..=r {
            let v = tmp[reflect101(k, h) * w + x];
            acc[0] += v[0];
            acc[1] += v[1];
            acc[2] += v[2];
        }
        out[x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
        for y in 1..h {
            let v_out = tmp[reflect101(y as isize - r - 1, h) * w + x];
            let v_in = tmp[reflect101(y as isize + r, h) * w + x];
            acc[0] += v_in[0] - v_out[0];
            acc[1] += v_in[1] - v_out[1];
            acc[2] += v_in[2] - v_out[2];
            out[y * w + x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
        }
    }
    out
}

#[inline]
pub(super) fn entries_coherent(e_from: NnfEntry, sx: i32, sy: i32, e_to: NnfEntry) -> bool {
    let pred = e_from.step_target(sx, sy);
    if e_to.rot == 0 {
        pred == e_to
    } else {
        pred.rot == e_to.rot
            && (pred.qx_q8 - e_to.qx_q8).abs() <= 192
            && (pred.qy_q8 - e_to.qy_q8).abs() <= 192
    }
}

#[inline]
pub(super) fn sample_donor_step_l0(
    l0: &[[f32; 3]],
    clean_src: &[bool],
    (h, w): (usize, usize),
    de: NnfEntry,
    dx: i32,
    dy: i32,
) -> Option<[f32; 3]> {
    if de.rot == 0 {
        let sx = (de.qx_q8 >> 8) + dx;
        let sy = (de.qy_q8 >> 8) + dy;
        if sx < 0 || sx >= w as i32 || sy < 0 || sy >= h as i32 {
            return None;
        }
        let sp = sy as usize * w + sx as usize;
        if !clean_src[sp] {
            return None;
        }
        Some(l0[sp])
    } else {
        let spec = &XFORM_TABLE[de.rot as usize];
        let sx_q8 = de.qx_q8 + dx * spec.a_q8 - dy * spec.b_q8;
        let sy_q8 = de.qy_q8 + dx * spec.b_q8 + dy * spec.a_q8;
        let sx = (sx_q8 + 128) >> 8;
        let sy = (sy_q8 + 128) >> 8;
        if sx < 0 || sx >= w as i32 || sy < 0 || sy >= h as i32 {
            return None;
        }
        let ix = (sx_q8 >> 8) as isize;
        let iy = (sy_q8 >> 8) as isize;
        for ky in -1..=2 {
            let ry = reflect101(iy + ky, h) * w;
            for kx in -1..=2 {
                if !clean_src[ry + reflect101(ix + kx, w)] {
                    return None;
                }
            }
        }
        Some(catmull_rom_rgb(l0, (h, w), sx_q8, sy_q8))
    }
}

#[inline]
pub(super) fn sample_donor_step_smooth(
    sm: &[[f32; 3]],
    (h, w): (usize, usize),
    de: NnfEntry,
    dx: i32,
    dy: i32,
) -> [f32; 3] {
    if de.rot == 0 {
        let sx = reflect101(((de.qx_q8 >> 8) + dx) as isize, w);
        let sy = reflect101(((de.qy_q8 >> 8) + dy) as isize, h);
        sm[sy * w + sx]
    } else {
        let spec = &XFORM_TABLE[de.rot as usize];
        let sx_q8 = de.qx_q8 + dx * spec.a_q8 - dy * spec.b_q8;
        let sy_q8 = de.qy_q8 + dx * spec.b_q8 + dy * spec.a_q8;
        bilerp_rgb(sm, (h, w), sx_q8, sy_q8)
    }
}
