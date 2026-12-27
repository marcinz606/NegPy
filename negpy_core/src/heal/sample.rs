//! Pixel sampling: reflected borders, interpolation, box filters and donor steps in log space.

use super::*;

/// Run `f(y, row)` on each `w`-long row of `dst`, on the calling thread when the buffer is small.
pub(super) fn par_rows<T: Send>(dst: &mut [T], w: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    dst.par_chunks_mut(w)
        .with_min_len(MIN_JOB_PX.div_ceil(w))
        .enumerate()
        .for_each(|(y, row)| f(y, row));
}

#[inline]
pub(super) fn reflect101(idx: isize, len: usize) -> usize {
    if idx >= 0 && (idx as usize) < len {
        return idx as usize;
    }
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
pub(super) fn smooth3_rgb(img: &[[f32; 3]], (h, w): (usize, usize)) -> Vec<[f32; 3]> {
    let n = h * w;
    let mut tmp = vec![[0.0f32; 3]; n];
    par_rows(&mut tmp, w, |y, dst| smooth3_row(&img[y * w..][..w], dst));
    let mut out = vec![[0.0f32; 3]; n];
    par_rows(&mut out, w, |y, dst| {
        let row = |y: usize| &tmp[y * w..][..w];
        smooth3_col(
            row(y.saturating_sub(1)),
            row(y),
            row((y + 1).min(h - 1)),
            dst,
        );
    });
    out
}

#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn smooth3_row(src: &[[f32; 3]], dst: &mut [[f32; 3]]) {
    let w = src.len();
    if w < 2 {
        dst.copy_from_slice(src);
        return;
    }
    let (a0, c0) = (src[0], src[1]);
    dst[0] = [
        0.25 * (3.0 * a0[0] + c0[0]),
        0.25 * (3.0 * a0[1] + c0[1]),
        0.25 * (3.0 * a0[2] + c0[2]),
    ];
    for (d, s) in dst[1..w - 1].iter_mut().zip(src.windows(3)) {
        let (a, b, c) = (s[0], s[1], s[2]);
        *d = [
            0.25 * (a[0] + 2.0 * b[0] + c[0]),
            0.25 * (a[1] + 2.0 * b[1] + c[1]),
            0.25 * (a[2] + 2.0 * b[2] + c[2]),
        ];
    }
    let (al, bl) = (src[w - 2], src[w - 1]);
    dst[w - 1] = [
        0.25 * (al[0] + 3.0 * bl[0]),
        0.25 * (al[1] + 3.0 * bl[1]),
        0.25 * (al[2] + 3.0 * bl[2]),
    ];
}

#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn smooth3_col(sa: &[[f32; 3]], sb: &[[f32; 3]], sc: &[[f32; 3]], dst: &mut [[f32; 3]]) {
    for (((d, &a), &b), &c) in dst.iter_mut().zip(sa).zip(sb).zip(sc) {
        *d = [
            0.25 * (a[0] + 2.0 * b[0] + c[0]),
            0.25 * (a[1] + 2.0 * b[1] + c[1]),
            0.25 * (a[2] + 2.0 * b[2] + c[2]),
        ];
    }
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
pub(super) fn smooth_box_rgb(
    img: &[[f32; 3]],
    rad: isize,
    (h, w): (usize, usize),
) -> Vec<[f32; 3]> {
    let r = rad.max(1);
    let inv = 1.0 / (2 * r + 1) as f32;
    let n = h * w;
    let mut tmp = vec![[0.0f32; 3]; n];
    par_rows(&mut tmp, w, |y, dst| {
        box_row(&img[y * w..][..w], r, inv, dst);
    });
    let mut out = vec![[0.0f32; 3]; n];
    box_cols(&tmp, r, inv, (h, w), &mut out);
    out
}

#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn box_row(src: &[[f32; 3]], r: isize, inv: f32, dst: &mut [[f32; 3]]) {
    let w = src.len();
    let mut acc = [0.0f32; 3];
    for k in -r..=r {
        let v = src[reflect101(k, w)];
        acc[0] += v[0];
        acc[1] += v[1];
        acc[2] += v[2];
    }
    dst[0] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
    for x in 1..w {
        let v_out = src[reflect101(x as isize - r - 1, w)];
        let v_in = src[reflect101(x as isize + r, w)];
        acc[0] += v_in[0] - v_out[0];
        acc[1] += v_in[1] - v_out[1];
        acc[2] += v_in[2] - v_out[2];
        dst[x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
    }
}

/// One running sum per column, advanced a row at a time so that the walk stays in cache.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn box_cols(src: &[[f32; 3]], r: isize, inv: f32, (h, w): (usize, usize), dst: &mut [[f32; 3]]) {
    let row = |y: isize| src[reflect101(y, h) * w..][..w].as_flattened();
    let mut acc = vec![0.0f32; 3 * w];
    for k in -r..=r {
        for (a, &v) in acc.iter_mut().zip(row(k)) {
            *a += v;
        }
    }
    for (y, out) in dst.chunks_exact_mut(w).enumerate() {
        if y > 0 {
            let (v_out, v_in) = (row(y as isize - r - 1), row(y as isize + r));
            for ((a, &o), &i) in acc.iter_mut().zip(v_out).zip(v_in) {
                *a += i - o;
            }
        }
        for (d, &a) in out.as_flattened_mut().iter_mut().zip(&acc) {
            *d = a * inv;
        }
    }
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
