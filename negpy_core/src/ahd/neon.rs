//! NEON versions of the four AHD steps, operating on the 4-row L1D circular buffers of `super`.
//! Each function does one row of a strip in blocks of 16 (green, red/blue) or 8 (homogeneity,
//! combine) pixels and returns the column where the scalar code in `super` finishes the row;
//! both give exactly the same values.
//!
//! Bands share nothing they write: reads come only from the immutable input and this thread's
//! ring buffers, and writes go only to this thread's ring buffers and disjoint output rows.
//! Each row first asserts that every index its blocks touch lies inside those buffers, then
//! loads and stores through pointers without further checks.
//!
//! The caller finishes a row with one more block that ends at the row's end and repeats some
//! pixels. That gives the same values: each step writes only buffers it does not read.

use std::arch::aarch64::*;

use super::{Cielab, GS, LogCode, MS, RS, RingTile, Sample, TW};

// Every function here is `#[target_feature(enable = "neon")]`. NEON is part of the AArch64
// baseline, so the callers in `super` may call them (`unsafe` only for that reason).

/// Pixels per block of `homo_row` and `combine_row`.
pub(super) const BLOCK: usize = 8;

/// Output store for 8 RGB pixels into `Sample` (`[u16; 3]` or unit `[f32; 3]`).
pub(super) trait Store: Sample {
    /// # Safety
    /// `dst` must be valid for writing 8 `Self` elements.
    unsafe fn store_8(dst: *mut Self, r: uint16x8_t, g: uint16x8_t, b: uint16x8_t);
}

impl Store for [u16; 3] {
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store_8(dst: *mut Self, r: uint16x8_t, g: uint16x8_t, b: uint16x8_t) {
        unsafe { vst3q_u16(dst as *mut u16, uint16x8x3_t(r, g, b)) }
    }
}

impl Store for [f32; 3] {
    /// `(v as f32 as f64 * (1.0 / 65535.0)) as f32`, matching `convert::uint16_to_float32` to the bit.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store_8(dst: *mut Self, r: uint16x8_t, g: uint16x8_t, b: uint16x8_t) {
        unsafe {
            let inv = vdupq_n_f64(1.0f64 / 65535.0);
            let conv4 = |u: uint16x4_t| -> float32x4_t {
                let f = vcvtq_f32_u32(vmovl_u16(u));
                let lo = vmulq_f64(vcvt_f64_f32(vget_low_f32(f)), inv);
                let hi = vmulq_f64(vcvt_high_f64_f32(f), inv);
                vcvt_high_f32_f64(vcvt_f32_f64(lo), hi)
            };
            let p = dst as *mut f32;
            vst3q_f32(
                p,
                float32x4x3_t(
                    conv4(vget_low_u16(r)),
                    conv4(vget_low_u16(g)),
                    conv4(vget_low_u16(b)),
                ),
            );
            vst3q_f32(
                p.add(12),
                float32x4x3_t(
                    conv4(vget_high_u16(r)),
                    conv4(vget_high_u16(g)),
                    conv4(vget_high_u16(b)),
                ),
            );
        }
    }
}

// ---- 32-bit lane pairs (the scalar code's int arithmetic, eight lanes) ----

#[derive(Clone, Copy)]
struct I32x8(int32x4_t, int32x4_t);

#[inline]
#[target_feature(enable = "neon")]
fn wide(v: uint16x8_t) -> I32x8 {
    I32x8(
        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v))),
        vreinterpretq_s32_u32(vmovl_high_u16(v)),
    )
}

#[inline]
#[target_feature(enable = "neon")]
fn add(a: I32x8, b: I32x8) -> I32x8 {
    I32x8(vaddq_s32(a.0, b.0), vaddq_s32(a.1, b.1))
}

#[inline]
#[target_feature(enable = "neon")]
fn sub(a: I32x8, b: I32x8) -> I32x8 {
    I32x8(vsubq_s32(a.0, b.0), vsubq_s32(a.1, b.1))
}

/// wide(a) + wide(b), without widening first.
#[inline]
#[target_feature(enable = "neon")]
fn sum(a: uint16x8_t, b: uint16x8_t) -> I32x8 {
    I32x8(
        vreinterpretq_s32_u32(vaddl_u16(vget_low_u16(a), vget_low_u16(b))),
        vreinterpretq_s32_u32(vaddl_high_u16(a, b)),
    )
}

/// `>> N`, arithmetic, as on int.
#[inline]
#[target_feature(enable = "neon")]
fn shr<const N: i32>(a: I32x8) -> I32x8 {
    I32x8(vshrq_n_s32::<N>(a.0), vshrq_n_s32::<N>(a.1))
}

/// CLIP(wide(a) + b): clamped to 0..65535, narrowed.
#[inline]
#[target_feature(enable = "neon")]
fn clip_add(a: uint16x8_t, b: I32x8) -> uint16x8_t {
    let v = add(wide(a), b);
    vqmovun_high_s32(vqmovun_s32(v.0), v.1)
}

// ---- green ----

/// ULIM(((n1 + ctr + n2) * 2 - f1 - f2) >> 2, n1, n2). The bounds are 16-bit, so clamping to
/// 0..65535 first does not change the result.
#[inline]
#[target_feature(enable = "neon")]
fn green_est(
    n1: uint16x8_t,
    ctr: uint16x8_t,
    n2: uint16x8_t,
    f1: uint16x8_t,
    f2: uint16x8_t,
) -> uint16x8_t {
    let s = add(sum(n1, n2), wide(ctr));
    let v = shr::<2>(sub(add(s, s), sum(f1, f2)));
    let v = vqmovun_high_s32(vqmovun_s32(v.0), v.1);
    vmaxq_u16(vminq_u16(n1, n2), vminq_u16(v, vmaxq_u16(n1, n2)))
}

/// Green step for strip column `tc` (a red or blue pixel) up to `tclimit`, reading 5 rows of
/// `t.mos` (where strip column 0 sits at index 2) and writing both directions' green planes into
/// `t.green` at ring slot `gs_slot`. Writes all 16 pixels of a block: the estimate at red/blue
/// pixels and the raw green between them.
#[target_feature(enable = "neon")]
pub(super) fn green_row(
    mos: &[u16],
    m_rows: [usize; 5],
    mut tc: usize,
    tclimit: usize,
    gs_slot: usize,
    green: &mut [u16],
) -> usize {
    let end = tclimit.min(TW - 1);
    if tc + 15 > end {
        return tc;
    }
    let last = tc + (end - tc - 15) / 16 * 16;
    assert!(m_rows.iter().all(|&r| r + 2 + last + 18 <= mos.len()));
    assert!(gs_slot + TW + last + 16 <= green.len());
    // SAFETY: the asserts bound every access below.
    unsafe {
        let mp = mos.as_ptr();
        let [r_m2, r_m1, r_0, r_p1, r_p2] = m_rows;
        while tc <= last {
            let mo = 2 + tc;
            let p = mp.add(r_0 + mo);
            let c = vld2q_u16(p);
            let l = vld2q_u16(p.sub(2));
            let r = vld2q_u16(p.add(2)).0;
            let gh = green_est(l.1, c.0, c.1, l.0, r);
            let gv = green_est(
                vld2q_u16(mp.add(r_m1 + mo)).0,
                c.0,
                vld2q_u16(mp.add(r_p1 + mo)).0,
                vld2q_u16(mp.add(r_m2 + mo)).0,
                vld2q_u16(mp.add(r_p2 + mo)).0,
            );
            for (d, g) in [(0, gh), (1, gv)] {
                let q = green.as_mut_ptr().add(gs_slot + d * TW + tc);
                vst1q_u16(q, vzip1q_u16(g, c.1));
                vst1q_u16(q.add(8), vzip2q_u16(g, c.1));
            }
            tc += 16;
        }
    }
    tc
}

// ---- red/blue ----

/// A pixel's neighbours in one plane (the mosaic, or a direction's green plane), for 16 pixels
/// of a row whose green pixels are the even lanes (G = 0) or the odd ones (G = 1).
struct Nb {
    own_g: uint16x8_t,
    own_n: uint16x8_t,
    l: uint16x8_t,
    r: uint16x8_t,
    u: uint16x8_t,
    d: uint16x8_t,
    ul: uint16x8_t,
    ur: uint16x8_t,
    dl: uint16x8_t,
    dr: uint16x8_t,
}

/// `Nb` for 16 pixels from explicit `(up, p, dn)` row pointers.
///
/// # Safety
/// Reads `row - 1 ..= row + 17` on each of `up`, `p` and `dn`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn nb<const G: usize>(up: *const u16, p: *const u16, dn: *const u16) -> Nb {
    unsafe {
        let (c, u, d) = (vld2q_u16(p), vld2q_u16(up), vld2q_u16(dn));
        if G == 0 {
            Nb {
                own_g: c.0,
                own_n: c.1,
                l: vld2q_u16(p.sub(1)).0,
                r: c.1,
                u: u.0,
                d: d.0,
                ul: u.0,
                ur: vld2q_u16(up.add(2)).0,
                dl: d.0,
                dr: vld2q_u16(dn.add(2)).0,
            }
        } else {
            Nb {
                own_g: c.1,
                own_n: c.0,
                l: c.0,
                r: vld2q_u16(p.add(2)).0,
                u: u.1,
                d: d.1,
                ul: vld2q_u16(up.sub(1)).0,
                ur: u.1,
                dl: vld2q_u16(dn.sub(1)).0,
                dr: d.1,
            }
        }
    }
}

/// `Metric::triple` for 8 pixels.
pub(crate) trait SimdMetric {
    /// Constants held in registers over a row.
    type Regs: Copy;
    /// # Safety
    /// Needs NEON.
    unsafe fn regs(&self) -> Self::Regs;
    /// # Safety
    /// Needs NEON.
    unsafe fn triple8(
        &self,
        regs: Self::Regs,
        rgb: (uint16x8_t, uint16x8_t, uint16x8_t),
    ) -> (int16x8_t, int16x8_t, int16x8_t);
}

impl SimdMetric for Cielab {
    type Regs = [float32x4_t; 3];
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn regs(&self) -> Self::Regs {
        let [x, y, z] = &self.xyz_cam;
        // SAFETY: each row holds 4 values.
        unsafe {
            [
                vld1q_f32(x.as_ptr()),
                vld1q_f32(y.as_ptr()),
                vld1q_f32(z.as_ptr()),
            ]
        }
    }
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn triple8(
        &self,
        [xc0, xc1, xc2]: Self::Regs,
        (r, g, b): (uint16x8_t, uint16x8_t, uint16x8_t),
    ) -> (int16x8_t, int16x8_t, int16x8_t) {
        lab8(r, g, b, self.cbrt, xc0, xc1, xc2)
    }
}

impl SimdMetric for LogCode {
    type Regs = ();
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn regs(&self) -> Self::Regs {}
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn triple8(
        &self,
        _: Self::Regs,
        (r, g, b): (uint16x8_t, uint16x8_t, uint16x8_t),
    ) -> (int16x8_t, int16x8_t, int16x8_t) {
        // The halving add and subtract keep the 17th bit.
        let diff = |x| vshrq_n_s16::<1>(vreinterpretq_s16_u16(vhsubq_u16(x, g)));
        let l = vshrq_n_u16::<1>(vhaddq_u16(vhaddq_u16(r, b), g));
        (vreinterpretq_s16_u16(l), diff(r), diff(b))
    }
}

/// Red/blue and the metric for both directions from strip column `tc` up to `tclimit`; `G` is 0 when
/// `tc` is a green pixel, 1 when it is red or blue, and `f` is this row's red or blue colour.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(super) fn rb_row<const G: usize, M: SimdMetric>(
    f: usize,
    mut tc: usize,
    tclimit: usize,
    m_rows: [usize; 3],
    g_rows: [usize; 3],
    out_slot: usize,
    t: &mut RingTile,
    metric: &M,
) -> usize {
    if tc + 16 > tclimit {
        return tc;
    }
    let last = tc + (tclimit - tc - 16) / 16 * 16;
    assert!(tc >= 1 && m_rows.iter().all(|&r| r + 2 + last + 18 <= t.mos.len()));
    assert!(g_rows.iter().all(|&r| r + TW + last + 18 <= t.green.len()));
    assert!(out_slot + 5 * TW + last + 16 <= t.rgb.len() && t.rgb.len() == t.lab.len());
    let c = 2 - f;
    // SAFETY: the asserts bound every access below.
    unsafe {
        let regs = metric.regs();
        let one = vdupq_n_s32(1);
        let mp = t.mos.as_ptr();
        let gp = t.green.as_ptr();
        let [m_up, m_cur, m_dn] = m_rows;
        let [g_up, g_cur, g_dn] = g_rows;
        while tc <= last {
            let mo = 2 + tc;
            let m = nb::<G>(mp.add(m_up + mo), mp.add(m_cur + mo), mp.add(m_dn + mo));
            let side_m = sum(m.l, m.r);
            let vert_m = sum(m.u, m.d);
            let diag_m = add(sum(m.ul, m.ur), sum(m.dl, m.dr));
            for d in 0..2 {
                let go = d * TW + tc;
                let g = nb::<G>(gp.add(g_up + go), gp.add(g_cur + go), gp.add(g_dn + go));
                let g_f = clip_add(m.own_g, shr::<1>(sub(side_m, sum(g.l, g.r))));
                let g_c = clip_add(m.own_g, shr::<1>(sub(vert_m, sum(g.u, g.d))));
                let diag = sub(diag_m, add(sum(g.ul, g.ur), sum(g.dl, g.dr)));
                let n_c = clip_add(
                    g.own_n,
                    shr::<2>(I32x8(vaddq_s32(diag.0, one), vaddq_s32(diag.1, one))),
                );

                let (gr, gb) = if f == 0 { (g_f, g_c) } else { (g_c, g_f) };
                let (nr, nb_ch) = if c == 0 {
                    (n_c, m.own_n)
                } else {
                    (m.own_n, n_c)
                };
                let (a, z) = if G == 0 {
                    ((gr, m.own_g, gb), (nr, g.own_n, nb_ch))
                } else {
                    ((nr, g.own_n, nb_ch), (gr, m.own_g, gb))
                };
                let lo = (
                    vzip1q_u16(a.0, z.0),
                    vzip1q_u16(a.1, z.1),
                    vzip1q_u16(a.2, z.2),
                );
                let hi = (
                    vzip2q_u16(a.0, z.0),
                    vzip2q_u16(a.1, z.1),
                    vzip2q_u16(a.2, z.2),
                );
                let q = t.rgb.as_mut_ptr().add(out_slot + d * 3 * TW + tc);
                let l = t.lab.as_mut_ptr().add(out_slot + d * 3 * TW + tc);
                for (o, v) in [(0, lo), (8, hi)] {
                    vst1q_u16(q.add(o), v.0);
                    vst1q_u16(q.add(TW + o), v.1);
                    vst1q_u16(q.add(2 * TW + o), v.2);
                    let lab = metric.triple8(regs, v);
                    vst1q_s16(l.add(o), lab.0);
                    vst1q_s16(l.add(TW + o), lab.1);
                    vst1q_s16(l.add(2 * TW + o), lab.2);
                }
            }
            tc += 16;
        }
    }
    tc
}

/// cbrt[] for eight 16-bit indices (NEON has no gather): each entry loads directly into its lane.
#[inline]
#[target_feature(enable = "neon")]
fn cbrt8(t: &[f32; 0x10000], idx: uint16x8_t) -> (float32x4_t, float32x4_t) {
    let mut i = [0u16; 8];
    // SAFETY: `i` holds the 8 values the store writes; a u16 index is below the table's length.
    unsafe {
        vst1q_u16(i.as_mut_ptr(), idx);
        let at = |k: usize| t.as_ptr().add(i[k] as usize);
        let half = |k: usize| {
            let v = vld1q_dup_f32(at(k));
            let v = vld1q_lane_f32::<1>(at(k + 1), v);
            let v = vld1q_lane_f32::<2>(at(k + 2), v);
            vld1q_lane_f32::<3>(at(k + 3), v)
        };
        (half(0), half(4))
    }
}

/// cielab() for 8 pixels: the same FMAs in the same order (fused on AArch64, as `madd`), the
/// same truncations, the same table.
#[inline]
#[target_feature(enable = "neon")]
fn lab8(
    r: uint16x8_t,
    g: uint16x8_t,
    b: uint16x8_t,
    cbrt: &[f32; 0x10000],
    xc0: float32x4_t,
    xc1: float32x4_t,
    xc2: float32x4_t,
) -> (int16x8_t, int16x8_t, int16x8_t) {
    let f = |v: uint16x8_t| {
        (
            vcvtq_f32_u32(vmovl_u16(vget_low_u16(v))),
            vcvtq_f32_u32(vmovl_high_u16(v)),
        )
    };
    let (r, g, b) = (f(r), f(g), f(b));
    let half = vdupq_n_f32(0.5);
    let xyz = |row: float32x4_t, r: float32x4_t, g: float32x4_t, b: float32x4_t| {
        vfmaq_laneq_f32::<2>(
            vfmaq_laneq_f32::<1>(vfmaq_laneq_f32::<0>(half, r, row), g, row),
            b,
            row,
        )
    };
    // CLIP((int)xyz): truncate, then saturate to 0..65535; then the table.
    let look = |row: float32x4_t| {
        let i = vqmovun_high_s32(
            vqmovun_s32(vcvtq_s32_f32(xyz(row, r.0, g.0, b.0))),
            vcvtq_s32_f32(xyz(row, r.1, g.1, b.1)),
        );
        cbrt8(cbrt, i)
    };
    let (cx, cy, cz) = (look(xc0), look(xc1), look(xc2));
    let m16 = vdupq_n_f32(-16.0);
    // short(64 * fma(116, y, -16)): *64 is exact, so this is trunc(v * 2^6).
    let l = |y: float32x4_t| vcvtq_n_s32_f32::<6>(vfmaq_n_f32(m16, y, 116.0));
    let ab =
        |p: float32x4_t, q: float32x4_t, k: f32| vcvtq_s32_f32(vmulq_n_f32(vsubq_f32(p, q), k));
    // vuzp1q takes the low half of each int: the same truncation to short.
    let pack = |lo: int32x4_t, hi: int32x4_t| {
        vuzp1q_s16(vreinterpretq_s16_s32(lo), vreinterpretq_s16_s32(hi))
    };
    (
        pack(l(cy.0), l(cy.1)),
        pack(ab(cx.0, cy.0, 32000.0), ab(cx.1, cy.1, 32000.0)),
        pack(ab(cy.0, cz.0, 12800.0), ab(cy.1, cz.1, 12800.0)),
    )
}

// ---- homogeneity ----

/// ldiff (|L - L'|) and abdiff (SQR(a - a') + SQR(b - b'), pixels 0..3 and 4..7) against one
/// neighbour.
#[derive(Clone, Copy)]
struct Diff(uint16x8_t, uint32x4_t, uint32x4_t);

/// Lab of 8 pixels from `p`, channel 0 (channels are TW apart).
///
/// # Safety
/// Reads `p ..= p + 2 * TW + 7`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn ld_lab(p: *const i16) -> (int16x8_t, int16x8_t, int16x8_t) {
    unsafe { (vld1q_s16(p), vld1q_s16(p.add(TW)), vld1q_s16(p.add(2 * TW))) }
}

/// |x - y| of shorts fits 16 unsigned bits and its square 32, so this is the scalar int
/// arithmetic, the wrap of the sum past 2^32 included.
#[inline]
#[target_feature(enable = "neon")]
fn diff(p: (int16x8_t, int16x8_t, int16x8_t), q: (int16x8_t, int16x8_t, int16x8_t)) -> Diff {
    let ld = vreinterpretq_u16_s16(vabdq_s16(p.0, q.0));
    let ua = vreinterpretq_u16_s16(vabdq_s16(p.1, q.1));
    let ub = vreinterpretq_u16_s16(vabdq_s16(p.2, q.2));
    let lo = vmlal_u16(
        vmull_u16(vget_low_u16(ua), vget_low_u16(ua)),
        vget_low_u16(ub),
        vget_low_u16(ub),
    );
    let hi = vmlal_high_u16(vmull_high_u16(ua, ua), ub, ub);
    Diff(ld, lo, hi)
}

/// 1 per lane where ldiff <= leps && abdiff <= abeps, subtracted from `n` (a true mask is -1).
#[inline]
#[target_feature(enable = "neon")]
fn count(n: uint16x8_t, d: Diff, leps: uint16x8_t, el: uint32x4_t, eh: uint32x4_t) -> uint16x8_t {
    let ab = vuzp1q_u16(
        vreinterpretq_u16_u32(vcleq_u32(d.1, el)),
        vreinterpretq_u16_u32(vcleq_u32(d.2, eh)),
    );
    vsubq_u16(n, vandq_u16(vcleq_u16(d.0, leps), ab))
}

/// Homogeneity map from column `tc` up to `tclimit` using the 3 ring rows `lab_rows`.
///
/// Each pixel's left difference is its left neighbour's right difference, so the row computes
/// only right differences and shifts them by one lane.
#[target_feature(enable = "neon")]
pub(super) fn homo_row(
    lab: &[i16],
    lab_rows: [usize; 3],
    homo_slot: usize,
    homo: &mut [u8],
    mut tc: usize,
    tclimit: usize,
) -> usize {
    if tc + 8 > tclimit {
        return tc;
    }
    let last = tc + (tclimit - tc - 8) / 8 * 8;
    assert!(tc >= 1 && lab_rows.iter().all(|&r| r + 5 * TW + last + 9 <= lab.len()));
    assert!(homo_slot + TW + last + 8 <= homo.len());
    // SAFETY: the asserts bound every access below.
    unsafe {
        let lp = lab.as_ptr();
        let [l_up, l_cur, l_dn] = lab_rows;
        let base_cur = [0, 1].map(|d| lp.add(l_cur + d * 3 * TW));
        let base_up = [0, 1].map(|d| lp.add(l_up + d * 3 * TW));
        let base_dn = [0, 1].map(|d| lp.add(l_dn + d * 3 * TW));
        // Rotate lane 0 (diff between tc - 1 and tc) into the top lane for the first vextq shift.
        let mut prev = [0, 1].map(|d| {
            let d0 = diff(ld_lab(base_cur[d].add(tc - 1)), ld_lab(base_cur[d].add(tc)));
            Diff(vextq_u16::<1>(d0.0, d0.0), d0.1, vextq_u32::<1>(d0.1, d0.1))
        });
        while tc <= last {
            let mut h = [Diff(vdupq_n_u16(0), vdupq_n_u32(0), vdupq_n_u32(0)); 2];
            let mut v = h;
            let mut left = h;
            let mut right = h;
            for d in 0..2 {
                let p = base_cur[d].add(tc);
                let c = ld_lab(p);
                let r = diff(c, ld_lab(p.add(1)));
                left[d] = Diff(
                    vextq_u16::<7>(prev[d].0, r.0),
                    vextq_u32::<3>(prev[d].2, r.1),
                    vextq_u32::<3>(r.1, r.2),
                );
                right[d] = r;
                prev[d] = r;
                h[d] = diff(c, ld_lab(base_up[d].add(tc)));
                v[d] = diff(c, ld_lab(base_dn[d].add(tc)));
            }
            let leps = vminq_u16(vmaxq_u16(left[0].0, right[0].0), vmaxq_u16(h[1].0, v[1].0));
            let el = vminq_u32(vmaxq_u32(left[0].1, right[0].1), vmaxq_u32(h[1].1, v[1].1));
            let eh = vminq_u32(vmaxq_u32(left[0].2, right[0].2), vmaxq_u32(h[1].2, v[1].2));
            for d in 0..2 {
                let mut n = vdupq_n_u16(0);
                for q in [left[d], right[d], h[d], v[d]] {
                    n = count(n, q, leps, el, eh);
                }
                vst1_u8(homo.as_mut_ptr().add(homo_slot + d * TW + tc), vmovn_u16(n));
            }
            tc += 8;
        }
    }
    tc
}

// ---- combine ----

/// Combine from column `tc` up to `tclimit` into `out` (the image row's pixels from strip column
/// 0): the direction with the larger 3x3 homogeneity sum, or `(rgb0 + rgb1) >> 1` per channel on
/// a tie. Sums are at most 36, so they stay in u8.
#[target_feature(enable = "neon")]
pub(super) fn combine_row<P: Store>(
    rgb: &[u16],
    rgb_slot: usize,
    homo: &[u8],
    homo_rows: [usize; 3],
    mut tc: usize,
    tclimit: usize,
    out: &mut [P],
) -> usize {
    if tc + 8 > tclimit {
        return tc;
    }
    let last = tc + (tclimit - tc - 8) / 8 * 8;
    assert!(tc >= 1 && homo_rows.iter().all(|&r| r + TW + last + 15 <= homo.len()));
    assert!(rgb_slot + 5 * TW + last + 8 <= rgb.len() && last + 8 <= out.len());
    let _ = (MS, GS, RS);
    // SAFETY: the asserts bound every access below.
    unsafe {
        let hp = homo.as_ptr();
        let [h_up, h_cur, h_dn] = homo_rows;
        while tc <= last {
            let s = [0, 1].map(|d| {
                let off = d * TW + tc - 1;
                let v = vaddq_u8(
                    vaddq_u8(vld1q_u8(hp.add(h_up + off)), vld1q_u8(hp.add(h_cur + off))),
                    vld1q_u8(hp.add(h_dn + off)),
                );
                vadd_u8(
                    vadd_u8(vget_low_u8(v), vget_low_u8(vextq_u8::<1>(v, v))),
                    vget_low_u8(vextq_u8::<2>(v, v)),
                )
            });
            let eq = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vceq_u8(s[0], s[1]))));
            let gt = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vcgt_u8(s[1], s[0]))));
            let p = rgb.as_ptr().add(rgb_slot + tc);
            let pick = |k: usize| {
                let (a, b) = (vld1q_u16(p.add(k * TW)), vld1q_u16(p.add((3 + k) * TW)));
                vbslq_u16(eq, vhaddq_u16(a, b), vbslq_u16(gt, b, a))
            };
            P::store_8(out.as_mut_ptr().add(tc), pick(0), pick(1), pick(2));
            tc += 8;
        }
    }
    tc
}
