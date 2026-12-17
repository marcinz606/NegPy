//! NEON versions of the four AHD steps. Each function does one row of a tile in blocks of 16
//! (green, red/blue) or 8 (homogeneity, combine) pixels and returns the column where the scalar
//! code in `super` finishes the row; both give exactly the same values.
//!
//! The same data rules as the scalar code hold, so bands stay independent: reads come only from
//! `mosaic` (the immutable snapshot) and this band's tile buffers, and writes go only to this
//! band's tile buffers and output rows. Each row first asserts that every index its blocks touch
//! is inside those buffers, then loads and stores through pointers without further checks.
//!
//! The caller finishes a row with one more block that ends at the row's end and repeats some
//! pixels. That gives the same values: each step writes only buffers it does not read.

use std::arch::aarch64::*;

use super::{Ctx, GS, RS, TS, Tile, gi, ri};

// Every function here is `#[target_feature(enable = "neon")]`. NEON is part of the AArch64
// baseline, so the callers in `super` may call them (`unsafe` only for that reason).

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

// ---- red/blue ----

/// A pixel's neighbours in one plane (the mosaic, or a direction's green plane), for 16 pixels
/// of a row whose green pixels are the even lanes (G = 0) or the odd ones (G = 1). Each field
/// is 8 lanes: the value at that neighbour of each green pixel (`l`, `r`, `u`, `d`) or of each
/// red/blue pixel (`own_n` and the diagonals).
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

/// `Nb` for the 16 pixels from `p`, rows `stride` apart.
///
/// # Safety
/// Reads `p - stride - 1 ..= p + stride + 17`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn nb<const G: usize>(p: *const u16, stride: usize) -> Nb {
    unsafe {
        let (up, dn) = (p.sub(stride), p.add(stride));
        let (c, u, d) = (vld2q_u16(p), vld2q_u16(up), vld2q_u16(dn));
        if G == 0 {
            // Green at p + 2k, red/blue at p + 1 + 2k.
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
            // Green at p + 1 + 2k, red/blue at p + 2k.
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

impl Ctx<'_> {
    /// Green step for row `row` from `col` (a red or blue pixel) up to `collimit`, into both
    /// directions' green planes at tile row `tr`, column `col - left`. Writes all 16 pixels of
    /// a block: the estimate at red/blue pixels and the raw green between them. The scalar code
    /// writes only the estimates; the red/blue step reads the plane only there.
    #[target_feature(enable = "neon")]
    pub(super) fn green_row(
        &self,
        row: usize,
        left: usize,
        mut col: usize,
        collimit: usize,
        tr: usize,
        green: &mut [u16],
    ) -> usize {
        let (m, w) = (self.mosaic, self.width);
        // Blocks need targets up to col + 14 < collimit and tile columns up to col + 15.
        let end = collimit.min(left + TS - 1);
        if col + 15 > end {
            return col;
        }
        // Reads: rows row - 2 ..= row + 2, columns col - 2 ..= col + 17 of this row and
        // col ..= col + 15 of the others. Writes: green columns col - left ..= col - left + 15.
        let last = col + (end - col - 15) / 16 * 16;
        assert!(row >= 2 && col >= 2 && last + 17 < w + w && (row + 2) * w + last + 16 <= m.len());
        assert!(gi(1, tr, last - left) + 16 <= green.len());
        // SAFETY: the asserts bound every access below.
        unsafe {
            while col <= last {
                let p = m.as_ptr().add(row * w + col);
                let c = vld2q_u16(p); // .0: targets, .1: green to their right
                let l = vld2q_u16(p.sub(2)); // .0: same colour two left, .1: green to the left
                let r = vld2q_u16(p.add(2)).0; // same colour two right
                let gh = green_est(l.1, c.0, c.1, l.0, r);
                let gv = green_est(
                    vld2q_u16(p.sub(w)).0,
                    c.0,
                    vld2q_u16(p.add(w)).0,
                    vld2q_u16(p.sub(2 * w)).0,
                    vld2q_u16(p.add(2 * w)).0,
                );
                for (d, g) in [(0, gh), (1, gv)] {
                    let q = green.as_mut_ptr().add(gi(d, tr, col - left));
                    vst1q_u16(q, vzip1q_u16(g, c.1));
                    vst1q_u16(q.add(8), vzip2q_u16(g, c.1));
                }
                col += 16;
            }
        }
        col
    }

    /// Red/blue and CIELab for both directions of row `row` from `col` up to `collimit`; G is 0
    /// when `col` is a green pixel, 1 when it is red or blue. The mosaic sums are shared by the
    /// two directions; only the green estimates differ.
    #[target_feature(enable = "neon")]
    pub(super) fn rb_row<const G: usize>(
        &self,
        row: usize,
        tr: usize,
        left: usize,
        mut col: usize,
        collimit: usize,
        t: &mut Tile,
    ) -> usize {
        if col + 16 > collimit {
            return col;
        }
        let (m, w) = (self.mosaic, self.width);
        let last = col + (collimit - col - 16) / 16 * 16;
        let tc_last = last - left;
        // Reads in the mosaic: rows row - 1 ..= row + 1, columns col - 1 ..= col + 17; in the
        // green planes, the same around tile row tr. Writes: tile row tr, columns tc ..= tc + 15.
        assert!(row >= 1 && col >= 1 && (row + 1) * w + last + 18 <= m.len());
        assert!(tr >= 1 && col > left && gi(1, tr + 1, tc_last) + 18 <= t.green.len());
        assert!(ri(1, 2, tr, tc_last) + 16 <= t.rgb.len() && t.rgb.len() == t.lab.len());
        let f = self.fc(row, col + 1 - G); // this row's red or blue
        let c = 2 - f; // the other one: above and below the greens, diagonal to f
        // SAFETY: the asserts bound every access below.
        unsafe {
            let (xc0, xc1, xc2) = (
                vld1q_f32(self.xyz_cam[0].as_ptr()),
                vld1q_f32(self.xyz_cam[1].as_ptr()),
                vld1q_f32(self.xyz_cam[2].as_ptr()),
            );
            while col <= last {
                let tc = col - left;
                let m = nb::<G>(m.as_ptr().add(row * w + col), w);
                let side_m = sum(m.l, m.r);
                let vert_m = sum(m.u, m.d);
                let diag_m = add(sum(m.ul, m.ur), sum(m.dl, m.dr));
                for d in 0..2 {
                    let g = nb::<G>(t.green.as_ptr().add(gi(d, tr, tc)), GS);
                    // Green pixels: f from the row, c from above and below.
                    let g_f = clip_add(m.own_g, shr::<1>(sub(side_m, sum(g.l, g.r))));
                    let g_c = clip_add(m.own_g, shr::<1>(sub(vert_m, sum(g.u, g.d))));
                    // Red or blue pixels: c from the four diagonals.
                    let diag = sub(diag_m, add(sum(g.ul, g.ur), sum(g.dl, g.dr)));
                    let one = vdupq_n_s32(1);
                    let n_c = clip_add(
                        g.own_n,
                        shr::<2>(I32x8(vaddq_s32(diag.0, one), vaddq_s32(diag.1, one))),
                    );

                    // R, G, B at green pixels and at red/blue ones, then in pixel order.
                    let (gr, gb) = if f == 0 { (g_f, g_c) } else { (g_c, g_f) };
                    let (nr, nb) = if c == 0 {
                        (n_c, m.own_n)
                    } else {
                        (m.own_n, n_c)
                    };
                    let (a, z) = if G == 0 {
                        ((gr, m.own_g, gb), (nr, g.own_n, nb))
                    } else {
                        ((nr, g.own_n, nb), (gr, m.own_g, gb))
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
                    let q = t.rgb.as_mut_ptr().add(ri(d, 0, tr, tc));
                    let l = t.lab.as_mut_ptr().add(ri(d, 0, tr, tc));
                    for (o, v) in [(0, lo), (8, hi)] {
                        vst1q_u16(q.add(o), v.0);
                        vst1q_u16(q.add(TS + o), v.1);
                        vst1q_u16(q.add(2 * TS + o), v.2);
                        let lab = lab8(v.0, v.1, v.2, self.cbrt, xc0, xc1, xc2);
                        vst1q_s16(l.add(o), lab.0);
                        vst1q_s16(l.add(TS + o), lab.1);
                        vst1q_s16(l.add(2 * TS + o), lab.2);
                    }
                }
                col += 16;
            }
        }
        col
    }
}

/// cbrt[] for eight 16-bit indices (NEON has no gather): the indices go through memory, as
/// moving them to integer registers directly is slower, and each entry loads into its lane.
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

/// Lab of 8 pixels from `p`, channel 0 (channels are TS apart).
///
/// # Safety
/// Reads `p ..= p + 2 * TS + 7`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn ld_lab(p: *const i16) -> (int16x8_t, int16x8_t, int16x8_t) {
    unsafe { (vld1q_s16(p), vld1q_s16(p.add(TS)), vld1q_s16(p.add(2 * TS))) }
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

/// Homogeneity map for tile row `tr` from column `tc` up to `tclimit`.
///
/// Each pixel's left difference is its left neighbour's right difference, so the row computes
/// only right differences and shifts them by one lane.
#[target_feature(enable = "neon")]
pub(super) fn homo_row(
    lab: &[i16],
    homo: &mut [u8],
    tr: usize,
    mut tc: usize,
    tclimit: usize,
) -> usize {
    if tc + 8 > tclimit {
        return tc;
    }
    let last = tc + (tclimit - tc - 8) / 8 * 8;
    // Reads: tile rows tr - 1 ..= tr + 1, columns tc - 8 ..= last + 8 of each channel.
    assert!(tr >= 1 && ri(0, 0, tr, tc) >= 8 && ri(1, 2, tr + 1, last) + 8 <= lab.len());
    assert!(gi(1, tr, last) + 8 <= homo.len());
    // SAFETY: the asserts bound every access below.
    unsafe {
        let base = [0, 1].map(|d| lab.as_ptr().add(ri(d, 0, tr, 0)));
        // Right differences of the 8 pixels before tc: only lane 7 (pixel tc - 1) is used.
        let mut prev = base.map(|b| diff(ld_lab(b.add(tc).sub(8)), ld_lab(b.add(tc).sub(7))));
        while tc <= last {
            let mut h = [Diff(vdupq_n_u16(0), vdupq_n_u32(0), vdupq_n_u32(0)); 2];
            let mut v = h;
            let mut left = h;
            let mut right = h;
            for d in 0..2 {
                let p = base[d].add(tc);
                let c = ld_lab(p);
                let r = diff(c, ld_lab(p.add(1)));
                left[d] = Diff(
                    vextq_u16::<7>(prev[d].0, r.0),
                    vextq_u32::<3>(prev[d].2, r.1),
                    vextq_u32::<3>(r.1, r.2),
                );
                right[d] = r;
                prev[d] = r;
                h[d] = diff(c, ld_lab(p.sub(RS)));
                v[d] = diff(c, ld_lab(p.add(RS)));
            }
            // leps = MIN(MAX(direction 0 left/right), MAX(direction 1 up/down)); abeps likewise.
            let leps = vminq_u16(vmaxq_u16(left[0].0, right[0].0), vmaxq_u16(h[1].0, v[1].0));
            let el = vminq_u32(vmaxq_u32(left[0].1, right[0].1), vmaxq_u32(h[1].1, v[1].1));
            let eh = vminq_u32(vmaxq_u32(left[0].2, right[0].2), vmaxq_u32(h[1].2, v[1].2));
            for d in 0..2 {
                let mut n = vdupq_n_u16(0);
                for q in [left[d], right[d], h[d], v[d]] {
                    n = count(n, q, leps, el, eh);
                }
                vst1_u8(homo.as_mut_ptr().add(gi(d, tr, tc)), vmovn_u16(n));
            }
            tc += 8;
        }
    }
    tc
}

// ---- combine ----

/// Combine for tile row `tr` from column `tc` up to `tclimit`, into `out` (the image row's
/// pixels from tile column 0): the direction with the larger 3x3 homogeneity sum, or
/// (rgb0 + rgb1) >> 1 per channel on a tie. Sums are at most 36, so they stay in u8.
#[target_feature(enable = "neon")]
pub(super) fn combine_row(
    rgb: &[u16],
    homo: &[u8],
    tr: usize,
    mut tc: usize,
    tclimit: usize,
    out: &mut [[u16; 3]],
) -> usize {
    if tc + 8 > tclimit {
        return tc;
    }
    let last = tc + (tclimit - tc - 8) / 8 * 8;
    // Reads: map rows tr - 1 ..= tr + 1, columns tc - 1 ..= tc + 14; rgb row tr, tc ..= tc + 7.
    assert!(tr >= 1 && tc >= 1 && gi(1, tr + 1, last) + 15 <= homo.len());
    assert!(ri(1, 2, tr, last) + 8 <= rgb.len() && last + 8 <= out.len());
    // SAFETY: the asserts bound every access below.
    unsafe {
        while tc <= last {
            // Sum over the 3 rows for columns tc - 1 .. tc + 14, then over 3 columns.
            let s = [0, 1].map(|d| {
                let p = homo.as_ptr().add(gi(d, tr, tc) - 1);
                let v = vaddq_u8(
                    vaddq_u8(vld1q_u8(p.sub(GS)), vld1q_u8(p)),
                    vld1q_u8(p.add(GS)),
                );
                vadd_u8(
                    vadd_u8(vget_low_u8(v), vget_low_u8(vextq_u8::<1>(v, v))),
                    vget_low_u8(vextq_u8::<2>(v, v)),
                )
            });
            // 8-bit masks sign-extended to 16 bits.
            let eq = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vceq_u8(s[0], s[1]))));
            let gt = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vcgt_u8(s[1], s[0]))));
            let p = rgb.as_ptr().add(ri(0, 0, tr, tc));
            let pick = |k: usize| {
                let (a, b) = (vld1q_u16(p.add(k * TS)), vld1q_u16(p.add((3 + k) * TS)));
                vbslq_u16(eq, vhaddq_u16(a, b), vbslq_u16(gt, b, a))
            };
            let o = out.as_mut_ptr().add(tc) as *mut u16;
            vst3q_u16(o, uint16x8x3_t(pick(0), pick(1), pick(2)));
            tc += 8;
        }
    }
    tc
}
