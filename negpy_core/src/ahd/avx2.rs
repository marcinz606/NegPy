//! AVX2 versions of the four AHD steps, with the same functions as `neon`: each does one row of a
//! strip in blocks of 16 pixels and returns the column where the scalar code in `super` finishes
//! the row, and gives exactly the same values. As there, each row first asserts that every index
//! its blocks touch lies inside the buffers, and a last block may repeat some pixels.
//!
//! A row alternates between green and red or blue, and most sums need 32 bits. So 16 pixels load
//! as one register, and masking or shifting its 32-bit lanes gives the 8 even or the 8 odd
//! pixels, already widened (`even`, `odd`; `join` puts them back). Nothing moves between the two
//! 128-bit halves of a register, which is slow on AVX2.
//!
//! Multiply-adds are two instructions, never FMA: rawpy's x86 LibRaw rounds twice (`madd`).

use std::arch::x86_64::*;

use super::{Cielab, LogCode, RingTile, Sample, TW};

/// Pixels per block of `homo_row` and `combine_row`.
pub(super) const BLOCK: usize = 16;

/// Output store for 16 RGB pixels into `Sample` (`[u16; 3]` or unit `[f32; 3]`).
pub(super) trait Store: Sample {
    /// Writes 48 uint16 values, already in memory order.
    ///
    /// # Safety
    /// `dst` must be valid for writing 16 `Self` elements. Needs AVX2.
    unsafe fn store_16(dst: *mut Self, px: [__m256i; 3]);
}

impl Store for [u16; 3] {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_16(dst: *mut Self, px: [__m256i; 3]) {
        for (k, v) in px.into_iter().enumerate() {
            unsafe { _mm256_storeu_si256((dst as *mut __m256i).add(k), v) }
        }
    }
}

impl Store for [f32; 3] {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_16(dst: *mut Self, px: [__m256i; 3]) {
        for (k, v) in px.into_iter().enumerate() {
            let halves = [_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v)];
            for (j, h) in halves.into_iter().enumerate() {
                unsafe { _mm256_storeu_ps((dst as *mut f32).add(16 * k + 8 * j), unit(h)) }
            }
        }
    }
}

/// `(v as f32 as f64 * (1.0 / 65535.0)) as f32`, matching `convert::uint16_to_float32` to the bit
/// without leaving float32: v / 65535 is v * (2^-16 + 2^-32 + 2^-48 + ...), and only the sum
/// rounds. `unit_matches_the_float64_formula` checks all 65536 values.
#[inline]
#[target_feature(enable = "avx2")]
fn unit(v: __m128i) -> __m256 {
    const HI: f32 = 1.0 / 65536.0;
    const LO: f32 = HI * HI * (1.0 + HI);
    let v = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(v));
    _mm256_add_ps(
        _mm256_mul_ps(v, _mm256_set1_ps(HI)),
        _mm256_mul_ps(v, _mm256_set1_ps(LO)),
    )
}

/// `Metric::triple` for 16 pixels.
pub(crate) trait SimdMetric {
    /// # Safety
    /// Needs AVX2.
    unsafe fn triple16(&self, rgb: [__m256i; 3]) -> [__m256i; 3];
}

impl SimdMetric for Cielab {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn triple16(&self, rgb: [__m256i; 3]) -> [__m256i; 3] {
        lab16(rgb, self.cbrt, &self.xyz_cam)
    }
}

impl SimdMetric for LogCode {
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn triple16(&self, [r, g, b]: [__m256i; 3]) -> [__m256i; 3] {
        let ones = _mm256_set1_epi16(-1);
        let sign = _mm256_set1_epi16(i16::MIN);
        // avg rounds up, so avg(x, !g) is ((x - g) >> 1) + 2^15.
        let diff = |x| {
            let half = _mm256_avg_epu16(x, _mm256_xor_si256(g, ones));
            _mm256_srai_epi16::<1>(_mm256_xor_si256(half, sign))
        };
        let l = _mm256_srli_epi16::<1>(mean(mean(r, b), g));
        [l, diff(r), diff(b)]
    }
}

/// (a + b) >> 1 of unsigned shorts, without the 17th bit; _mm256_avg_epu16 would round up.
#[inline]
#[target_feature(enable = "avx2")]
fn mean(a: __m256i, b: __m256i) -> __m256i {
    let half = _mm256_srli_epi16::<1>(_mm256_xor_si256(a, b));
    _mm256_add_epi16(_mm256_and_si256(a, b), half)
}

// ---- 16 pixels as 8 even and 8 odd ones in 32-bit lanes ----

/// # Safety
/// `p` must be valid for reading 16 values.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load<T>(p: *const T) -> __m256i {
    const { assert!(size_of::<T>() == 2) };
    unsafe { _mm256_loadu_si256(p as *const __m256i) }
}

/// # Safety
/// `p` must be valid for writing 16 values.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store<T>(p: *mut T, v: __m256i) {
    const { assert!(size_of::<T>() == 2) };
    unsafe { _mm256_storeu_si256(p as *mut __m256i, v) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn even(v: __m256i) -> __m256i {
    _mm256_blend_epi16::<0xAA>(v, _mm256_setzero_si256())
}

#[inline]
#[target_feature(enable = "avx2")]
fn odd(v: __m256i) -> __m256i {
    _mm256_srli_epi32::<16>(v)
}

/// The even pixels of `e` and the odd pixels of `o`, both 16 pixels wide.
#[inline]
#[target_feature(enable = "avx2")]
fn weave(e: __m256i, o: __m256i) -> __m256i {
    _mm256_blend_epi16::<0xAA>(e, o)
}

/// Undoes `even` and `odd`. Keeps the low 16 bits of each lane, like a cast to a short.
#[inline]
#[target_feature(enable = "avx2")]
fn join(e: __m256i, o: __m256i) -> __m256i {
    weave(e, _mm256_slli_epi32::<16>(o))
}

#[inline]
#[target_feature(enable = "avx2")]
fn add(a: __m256i, b: __m256i) -> __m256i {
    _mm256_add_epi32(a, b)
}

#[inline]
#[target_feature(enable = "avx2")]
fn sub(a: __m256i, b: __m256i) -> __m256i {
    _mm256_sub_epi32(a, b)
}

/// CLIP: clamped to 0..65535.
#[inline]
#[target_feature(enable = "avx2")]
fn clip(v: __m256i) -> __m256i {
    _mm256_min_epi32(
        _mm256_max_epi32(v, _mm256_setzero_si256()),
        _mm256_set1_epi32(65535),
    )
}

// ---- green ----

/// ULIM(((n1 + ctr + n2) * 2 - f1 - f2) >> 2, n1, n2)
#[inline]
#[target_feature(enable = "avx2")]
fn green_est(n1: __m256i, ctr: __m256i, n2: __m256i, f1: __m256i, f2: __m256i) -> __m256i {
    let s = add(add(n1, n2), ctr);
    let v = _mm256_srai_epi32::<2>(sub(add(s, s), add(f1, f2)));
    let v = _mm256_min_epi32(v, _mm256_max_epi32(n1, n2));
    _mm256_max_epi32(v, _mm256_min_epi32(n1, n2))
}

/// Green step for strip column `tc` (a red or blue pixel) up to `tclimit`, reading 5 rows of
/// `mos` (where strip column 0 sits at index 2) and writing both directions' green planes into
/// `green` at ring slot `gs_slot`. Writes all 16 pixels of a block: the estimate at red/blue
/// pixels and the raw green between them.
#[target_feature(enable = "avx2")]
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
            let (l, c, r) = (load(p.sub(2)), load(p), load(p.add(2)));
            let ctr = even(c);
            let gh = green_est(odd(l), ctr, odd(c), even(l), even(r));
            let gv = green_est(
                even(load(mp.add(r_m1 + mo))),
                ctr,
                even(load(mp.add(r_p1 + mo))),
                even(load(mp.add(r_m2 + mo))),
                even(load(mp.add(r_p2 + mo))),
            );
            let q = green.as_mut_ptr().add(gs_slot + tc);
            store(q, weave(gh, c));
            store(q.add(TW), weave(gv, c));
            tc += 16;
        }
    }
    tc
}

// ---- red/blue ----

/// Sums of a pixel's neighbours in one plane (the mosaic, or a direction's green plane), for 16
/// pixels of a row whose green pixels are the even ones (G = 0) or the odd ones (G = 1).
struct Nb {
    /// The 16 pixels themselves.
    row: __m256i,
    /// Left and right of each green pixel.
    side: __m256i,
    /// Above and below each green pixel.
    vert: __m256i,
    /// The four diagonal neighbours of each red or blue pixel.
    diag: __m256i,
}

/// `Nb` for 16 pixels from `(up, p, dn)` row pointers.
///
/// # Safety
/// Reads `row - 1 ..= row + 17` on each of `up`, `p` and `dn`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn nb<const G: usize>(up: *const u16, p: *const u16, dn: *const u16) -> Nb {
    unsafe {
        let (row, u, d) = (load(p), load(up), load(dn));
        // The other diagonal pair is the one above and below the green pixel next to it.
        let (side, vert, pair) = if G == 0 {
            (
                add(even(load(p.sub(1))), odd(row)),
                add(even(u), even(d)),
                add(even(load(up.add(2))), even(load(dn.add(2)))),
            )
        } else {
            (
                add(even(row), even(load(p.add(2)))),
                add(odd(u), odd(d)),
                add(even(load(up.sub(1))), even(load(dn.sub(1)))),
            )
        };
        Nb {
            row,
            side,
            vert,
            diag: add(vert, pair),
        }
    }
}

/// Red/blue and the metric for both directions from strip column `tc` up to `tclimit`; `G` is 0 when
/// `tc` is a green pixel, 1 when it is red or blue, and `f` is this row's red or blue colour.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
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
    // SAFETY: the asserts bound every access below.
    unsafe {
        let one = _mm256_set1_epi32(1);
        let mp = t.mos.as_ptr();
        let gp = t.green.as_ptr();
        let [m_up, m_cur, m_dn] = m_rows;
        let [g_up, g_cur, g_dn] = g_rows;
        while tc <= last {
            let mo = 2 + tc;
            let m = nb::<G>(mp.add(m_up + mo), mp.add(m_cur + mo), mp.add(m_dn + mo));
            let own = if G == 0 { even(m.row) } else { odd(m.row) };
            for d in 0..2 {
                let go = d * TW + tc;
                let g = nb::<G>(gp.add(g_up + go), gp.add(g_cur + go), gp.add(g_dn + go));
                // At green pixels: this row's colour, and the other one.
                let g_f = clip(add(own, _mm256_srai_epi32::<1>(sub(m.side, g.side))));
                let g_c = clip(add(own, _mm256_srai_epi32::<1>(sub(m.vert, g.vert))));
                // At red and blue pixels: the other colour.
                let diag = _mm256_srai_epi32::<2>(add(sub(m.diag, g.diag), one));
                let n_c = clip(add(if G == 0 { odd(g.row) } else { even(g.row) }, diag));

                let (this, other, green) = if G == 0 {
                    (weave(g_f, m.row), join(g_c, n_c), weave(m.row, g.row))
                } else {
                    (
                        weave(m.row, _mm256_slli_epi32::<16>(g_f)),
                        join(n_c, g_c),
                        weave(g.row, m.row),
                    )
                };
                let rgb = if f == 0 {
                    [this, green, other]
                } else {
                    [other, green, this]
                };
                let lab = metric.triple16(rgb);
                let at = out_slot + d * 3 * TW + tc;
                for k in 0..3 {
                    store(t.rgb.as_mut_ptr().add(at + k * TW), rgb[k]);
                    store(t.lab.as_mut_ptr().add(at + k * TW), lab[k]);
                }
            }
            tc += 16;
        }
    }
    tc
}

/// cbrt[] for eight indices. Single loads, not a gather: on many Intel processors the microcode
/// fix for the "Downfall" flaw makes gathers slow, and AMD's gain little or nothing.
#[inline]
#[target_feature(enable = "avx2")]
fn cbrt8(t: &[f32; 0x10000], idx: __m256i) -> __m256 {
    let mut i = [0u32; 8];
    // SAFETY: `i` holds the 8 values the store writes.
    unsafe { _mm256_storeu_si256(i.as_mut_ptr() as *mut __m256i, idx) };
    // The mask changes nothing after CLIP, and removes the bounds check.
    let at = |k: usize| t[(i[k] & 0xffff) as usize];
    _mm256_setr_ps(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7))
}

/// cielab() for 16 pixels: the same float operations in the same order, the same truncations,
/// the same table.
#[inline]
#[target_feature(enable = "avx2")]
fn lab16(rgb: [__m256i; 3], cbrt: &[f32; 0x10000], xyz_cam: &[[f32; 4]; 3]) -> [__m256i; 3] {
    let e = lab8([even(rgb[0]), even(rgb[1]), even(rgb[2])], cbrt, xyz_cam);
    let o = lab8([odd(rgb[0]), odd(rgb[1]), odd(rgb[2])], cbrt, xyz_cam);
    [join(e[0], o[0]), join(e[1], o[1]), join(e[2], o[2])]
}

#[inline]
#[target_feature(enable = "avx2")]
fn lab8(rgb: [__m256i; 3], cbrt: &[f32; 0x10000], xyz_cam: &[[f32; 4]; 3]) -> [__m256i; 3] {
    let k = |v: f32| _mm256_set1_ps(v);
    let (r, g, b) = (
        _mm256_cvtepi32_ps(rgb[0]),
        _mm256_cvtepi32_ps(rgb[1]),
        _mm256_cvtepi32_ps(rgb[2]),
    );
    let look = |m: &[f32; 4]| {
        let v = _mm256_add_ps(_mm256_mul_ps(k(m[0]), r), k(0.5));
        let v = _mm256_add_ps(_mm256_mul_ps(k(m[1]), g), v);
        let v = _mm256_add_ps(_mm256_mul_ps(k(m[2]), b), v);
        cbrt8(cbrt, clip(_mm256_cvttps_epi32(v)))
    };
    let (x, y, z) = (look(&xyz_cam[0]), look(&xyz_cam[1]), look(&xyz_cam[2]));
    let l = _mm256_add_ps(_mm256_mul_ps(k(116.0), y), k(-16.0));
    [
        _mm256_cvttps_epi32(_mm256_mul_ps(k(64.0), l)),
        _mm256_cvttps_epi32(_mm256_mul_ps(k(32000.0), _mm256_sub_ps(x, y))),
        _mm256_cvttps_epi32(_mm256_mul_ps(k(12800.0), _mm256_sub_ps(y, z))),
    ]
}

// ---- homogeneity ----

/// ldiff (|L - L'|, 16 bits) and abdiff (SQR(a - a') + SQR(b - b'), 32 bits) of 16 pixels against
/// one neighbour. `lo` and `hi` are in unpack order: pixels 0-3 and 8-11, and 4-7 and 12-15.
#[derive(Clone, Copy)]
struct Diff {
    l: __m256i,
    lo: __m256i,
    hi: __m256i,
}

/// |x - y| of shorts, as 16 unsigned bits.
#[inline]
#[target_feature(enable = "avx2")]
fn abs_diff(x: __m256i, y: __m256i) -> __m256i {
    _mm256_sub_epi16(_mm256_max_epi16(x, y), _mm256_min_epi16(x, y))
}

/// Squares of 16 unsigned shorts, in unpack order.
#[inline]
#[target_feature(enable = "avx2")]
fn square(v: __m256i) -> (__m256i, __m256i) {
    let (l, h) = (_mm256_mullo_epi16(v, v), _mm256_mulhi_epu16(v, v));
    (_mm256_unpacklo_epi16(l, h), _mm256_unpackhi_epi16(l, h))
}

/// The scalar int arithmetic, the wrap of the sum past 2^32 included.
///
/// # Safety
/// Reads `p ..= p + 2 * TW + 15` and the same from `q` (Lab channels are TW apart).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn diff(p: *const i16, q: *const i16) -> Diff {
    let d = |k: usize| unsafe { abs_diff(load(p.add(k * TW)), load(q.add(k * TW))) };
    let (a, b) = (square(d(1)), square(d(2)));
    Diff {
        l: d(0),
        lo: add(a.0, b.0),
        hi: add(a.1, b.1),
    }
}

/// `min(max(a, b), max(c, d))`, unsigned: LibRaw's epsilon from the two directions' neighbours.
#[inline]
#[target_feature(enable = "avx2")]
fn epsilon(a: Diff, b: Diff, c: Diff, d: Diff) -> Diff {
    let of32 = |a, b, c, d| _mm256_min_epu32(_mm256_max_epu32(a, b), _mm256_max_epu32(c, d));
    Diff {
        l: _mm256_min_epu16(_mm256_max_epu16(a.l, b.l), _mm256_max_epu16(c.l, d.l)),
        lo: of32(a.lo, b.lo, c.lo, d.lo),
        hi: of32(a.hi, b.hi, c.hi, d.hi),
    }
}

/// -1 per pixel where ldiff <= leps && abdiff <= abeps.
#[inline]
#[target_feature(enable = "avx2")]
fn within(d: Diff, eps: Diff) -> __m256i {
    let le32 = |x, e| _mm256_cmpeq_epi32(_mm256_min_epu32(x, e), x);
    let l = _mm256_cmpeq_epi16(_mm256_min_epu16(d.l, eps.l), d.l);
    let ab = _mm256_packs_epi32(le32(d.lo, eps.lo), le32(d.hi, eps.hi));
    _mm256_and_si256(l, ab)
}

/// Homogeneity map from column `tc` up to `tclimit` using the 3 ring rows `lab_rows`.
///
/// Each pixel's left difference is its left neighbour's right difference, so the row computes
/// only right differences and shifts them by one pixel.
#[target_feature(enable = "avx2")]
pub(super) fn homo_row(
    lab: &[i16],
    lab_rows: [usize; 3],
    homo_slot: usize,
    homo: &mut [u8],
    mut tc: usize,
    tclimit: usize,
) -> usize {
    if tc + 16 > tclimit {
        return tc;
    }
    let last = tc + (tclimit - tc - 16) / 16 * 16;
    assert!(
        tc >= 1
            && lab_rows
                .iter()
                .all(|&r| r + 5 * TW + last + 17 <= lab.len())
    );
    assert!(homo_slot + TW + last + 16 <= homo.len());
    // SAFETY: the asserts bound every access below.
    unsafe {
        let lp = lab.as_ptr();
        let [up, cur, dn] = lab_rows.map(|r| [0, 1].map(|d| lp.add(r + d * 3 * TW)));
        // Only the last pixel of `prev` is used: before the first block, pixel tc - 1 against tc.
        let mut prev = [0, 1].map(|d| {
            let first = diff(cur[d].add(tc - 1), cur[d].add(tc));
            Diff {
                l: _mm256_broadcastw_epi16(_mm256_castsi256_si128(first.l)),
                lo: first.lo,
                hi: _mm256_broadcastd_epi32(_mm256_castsi256_si128(first.lo)),
            }
        });
        while tc <= last {
            let side = [0, 1].map(|d| {
                let p = cur[d].add(tc);
                let right = diff(p, p.add(1));
                let before_l = _mm256_permute2x128_si256::<0x21>(prev[d].l, right.l);
                let before_lo = _mm256_permute2x128_si256::<0x21>(prev[d].hi, right.hi);
                prev[d] = right;
                let left = Diff {
                    l: _mm256_alignr_epi8::<14>(right.l, before_l),
                    lo: _mm256_alignr_epi8::<12>(right.lo, before_lo),
                    hi: _mm256_alignr_epi8::<12>(right.hi, right.lo),
                };
                [left, right]
            });
            let vert = [0, 1].map(|d| {
                let p = cur[d].add(tc);
                [diff(p, up[d].add(tc)), diff(p, dn[d].add(tc))]
            });
            let eps = epsilon(side[0][0], side[0][1], vert[1][0], vert[1][1]);
            for d in 0..2 {
                let mut n = _mm256_setzero_si256();
                for q in [side[d][0], side[d][1], vert[d][0], vert[d][1]] {
                    n = _mm256_sub_epi16(n, within(q, eps));
                }
                let n =
                    _mm_packus_epi16(_mm256_castsi256_si128(n), _mm256_extracti128_si256::<1>(n));
                let q = homo.as_mut_ptr().add(homo_slot + d * TW + tc);
                _mm_storeu_si128(q as *mut __m128i, n);
            }
            tc += 16;
        }
    }
    tc
}

// ---- combine ----

/// 16 pixels of three planes as 48 values in memory order (r0 g0 b0 r1 ...).
#[inline]
#[target_feature(enable = "avx2")]
fn interleave(r: __m256i, g: __m256i, b: __m256i) -> [__m256i; 3] {
    // In each 128-bit half, a shuffle puts every value at its place within one of three output
    // registers, no two of which want the same place, and the blends sort them out.
    let shuffle = |v: __m256i, by: [i8; 16]| {
        // SAFETY: `by` is 16 bytes long.
        let by = unsafe { _mm_loadu_si128(by.as_ptr() as *const __m128i) };
        _mm256_shuffle_epi8(v, _mm256_broadcastsi128_si256(by))
    };
    let r = shuffle(r, [0, 1, 6, 7, 12, 13, 2, 3, 8, 9, 14, 15, 4, 5, 10, 11]);
    let g = shuffle(g, [10, 11, 0, 1, 6, 7, 12, 13, 2, 3, 8, 9, 14, 15, 4, 5]);
    let b = shuffle(b, [4, 5, 10, 11, 0, 1, 6, 7, 12, 13, 2, 3, 8, 9, 14, 15]);
    let mix = |x, y, z| _mm256_blend_epi16::<0x24>(_mm256_blend_epi16::<0x92>(x, y), z);
    let (p0, p1, p2) = (mix(r, g, b), mix(b, r, g), mix(g, b, r));
    [
        _mm256_permute2x128_si256::<0x20>(p0, p1),
        _mm256_permute2x128_si256::<0x30>(p2, p0),
        _mm256_permute2x128_si256::<0x31>(p1, p2),
    ]
}

/// Combine from column `tc` up to `tclimit` into `out` (the image row's pixels from strip column
/// 0): the direction with the larger 3x3 homogeneity sum, or `(rgb0 + rgb1) >> 1` per channel on
/// a tie. Sums are at most 36, so they stay in bytes.
#[target_feature(enable = "avx2")]
pub(super) fn combine_row<P: Store>(
    rgb: &[u16],
    rgb_slot: usize,
    homo: &[u8],
    homo_rows: [usize; 3],
    mut tc: usize,
    tclimit: usize,
    out: &mut [P],
) -> usize {
    if tc + 16 > tclimit {
        return tc;
    }
    let last = tc + (tclimit - tc - 16) / 16 * 16;
    assert!(tc >= 1 && homo_rows.iter().all(|&r| r + TW + last + 17 <= homo.len()));
    assert!(rgb_slot + 5 * TW + last + 16 <= rgb.len() && last + 16 <= out.len());
    // SAFETY: the asserts bound every access below.
    unsafe {
        while tc <= last {
            let [s0, s1] = [0, 1].map(|d| {
                let mut s = _mm_setzero_si128();
                for row in homo_rows {
                    let p = homo.as_ptr().add(row + d * TW + tc - 1);
                    for k in 0..3 {
                        s = _mm_add_epi8(s, _mm_loadu_si128(p.add(k) as *const __m128i));
                    }
                }
                s
            });
            let tie = _mm256_cvtepi8_epi16(_mm_cmpeq_epi8(s0, s1));
            let second = _mm256_cvtepi8_epi16(_mm_cmpgt_epi8(s1, s0));
            let p = rgb.as_ptr().add(rgb_slot + tc);
            let pick = |k: usize| {
                let (a, b) = (load(p.add(k * TW)), load(p.add((3 + k) * TW)));
                _mm256_blendv_epi8(_mm256_blendv_epi8(a, b, second), mean(a, b), tie)
            };
            P::store_16(
                out.as_mut_ptr().add(tc),
                interleave(pick(0), pick(1), pick(2)),
            );
            tc += 16;
        }
    }
    tc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_matches_the_float64_formula() {
        if !super::super::has_simd() {
            return;
        }
        for first in (0..65536).step_by(8) {
            let v: [u16; 8] = std::array::from_fn(|k| (first + k) as u16);
            let mut got = [0f32; 8];
            // SAFETY: AVX2 is there, and both arrays have 8 values.
            unsafe {
                let v = _mm_loadu_si128(v.as_ptr() as *const __m128i);
                _mm256_storeu_ps(got.as_mut_ptr(), unit(v));
            }
            let want = v.map(|v| (v as f32 as f64 * (1.0 / 65535.0)) as f32);
            assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "{first}");
        }
    }
}
