//! Port of LibRaw 0.22.1's AHD demosaic (`src/demosaic/ahd_demosaic.cpp`) and of the steps it
//! needs around it (`setup`). It must give the same image as rawpy's AHD decode bit for bit, so
//! it follows that code step by step: the same integer widths, shifts and clamps, and the same
//! float operations in the same order.
//!
//! The input is a mosaic after black subtraction and white balance, scaled on the fly per strip
//! from the raw sensor (`demosaic_sensor`) or unpacked from LibRaw's 2x2 four-colour cells
//! (`demosaic_cells`) where rawpy does not expose all black levels, or read from an existing
//! mosaic slice (`demosaic`). `negpy/infrastructure/loaders/ahd.py` chooses.
//!
//! Adaptive Homogeneity-Directed interpolation is based on the work of Keigo Hirakawa, Thomas
//! Parks and Paul Lee. LibRaw's implementation derives from dcraw.c by Dave Coffin; LibRaw is
//! copyright LibRaw LLC and licensed LGPL-2.1 or CDDL-1.0.
//!
//! It is organised differently, which changes no value:
//! - LibRaw demosaics in place and reads neighbours from pixels that earlier tiles overwrote.
//!   On a standard Bayer layout every read is of a pixel's own colour, which those tiles write
//!   back unchanged, so each band reads immutable input and writes disjoint output rows in
//!   parallel, including its own 5-pixel outer border margins.
//! - Within each strip (`TW` pixels wide), the four AHD steps pipeline row by row (`green(r)` →
//!   `r_and_b(r - 1)` → `homogeneity(r - 2)` → `combine(r - 3)`) through a 4-row circular
//!   buffer, so the intermediate planes stay in L1 cache.
//!
//! Where `has_simd`, `neon` (AArch64) or `avx2` (x86-64) does the rows in blocks of 8 or 16
//! pixels, and the scalar code what is too narrow for a block. `simd_matches_scalar` checks that
//! both give the same values.
//!
//! `Metric` is what the direction choice compares. `Cielab` is LibRaw's. `LogCode` is NegPy's own
//! demosaic: the same steps on a log code of the samples, with an integer metric.

use std::cell::Cell;
use std::cmp::Ordering;
use std::ops::Range;

use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
mod avx2;
mod log_code;
pub mod mosaic;
#[cfg(target_arch = "aarch64")]
mod neon;
pub mod setup;

#[cfg(target_arch = "x86_64")]
use avx2 as simd;
#[cfg(target_arch = "aarch64")]
use neon as simd;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod simd {
    pub(crate) trait SimdMetric {}
    impl<T> SimdMetric for T {}
}

pub(crate) use log_code::LogCode;

/// True where `neon` or `avx2` runs. The scalar code alone is slower per core than LibRaw's.
pub fn has_simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        cfg!(target_arch = "aarch64")
    }
}

/// Output pixel format of an AHD or half-size decode (`[u16; 3]` or unit `[f32; 3]`).
pub trait Sample: Copy + Send + Sync + sealed::Sealed {}

mod sealed {
    use super::log_code::Tables;

    #[allow(private_interfaces)]
    pub trait Sealed: Copy + Send + Sync {
        fn from_rgb(rgb: [u16; 3]) -> Self;
        /// Decodes three log codes, with `measured` (linear) in place of channel `own`.
        fn from_codes(codes: [u16; 3], t: &Tables, own: usize, measured: u16) -> Self;
        /// # Safety
        /// Needs `has_simd()`.
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        unsafe fn combine_simd(
            rgb: &[u16],
            rgb_slot: usize,
            homo: &[u8],
            homo_rows: [usize; 3],
            tc: usize,
            tclimit: usize,
            out: &mut [Self],
        ) -> usize;
    }
}

impl sealed::Sealed for [u16; 3] {
    #[inline(always)]
    fn from_rgb(rgb: [u16; 3]) -> Self {
        rgb
    }
    #[inline(always)]
    #[allow(private_interfaces)]
    fn from_codes(codes: [u16; 3], t: &log_code::Tables, own: usize, measured: u16) -> Self {
        let mut rgb = codes.map(|c| t.linear(c));
        rgb[own] = measured;
        rgb
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[inline(always)]
    unsafe fn combine_simd(
        rgb: &[u16],
        rgb_slot: usize,
        homo: &[u8],
        homo_rows: [usize; 3],
        tc: usize,
        tclimit: usize,
        out: &mut [Self],
    ) -> usize {
        unsafe { simd::combine_row(rgb, rgb_slot, homo, homo_rows, tc, tclimit, out) }
    }
}
impl Sample for [u16; 3] {}

impl sealed::Sealed for [f32; 3] {
    /// Matches `convert::uint16_to_float32` (`(v as f32 as f64 * (1.0 / 65535.0)) as f32`).
    #[inline(always)]
    fn from_rgb(rgb: [u16; 3]) -> Self {
        const INV: f64 = 1.0 / 65535.0;
        rgb.map(|v| (v as f32 as f64 * INV) as f32)
    }
    #[inline(always)]
    #[allow(private_interfaces)]
    fn from_codes(codes: [u16; 3], t: &log_code::Tables, own: usize, measured: u16) -> Self {
        let mut rgb = codes.map(|c| t.unit(c));
        rgb[own] = Self::from_rgb([measured; 3])[0];
        rgb
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[inline(always)]
    unsafe fn combine_simd(
        rgb: &[u16],
        rgb_slot: usize,
        homo: &[u8],
        homo_rows: [usize; 3],
        tc: usize,
        tclimit: usize,
        out: &mut [Self],
    ) -> usize {
        unsafe { simd::combine_row(rgb, rgb_slot, homo, homo_rows, tc, tclimit, out) }
    }
}
impl Sample for [f32; 3] {}

/// Strip width. 4 ring rows of `green`, `rgb`, `lab` and `homo` plus 8 rows of `mos` take 35 KB,
/// fitting inside a 64 KB efficiency-core L1D cache as well as a 128 KB performance-core one.
const TW: usize = 256;
/// Interior output columns per strip (`TW` minus the 3-pixel margin on each side). Even, so every
/// strip's mosaic origin `left - 2` starts on an even column.
const STEP_W: usize = TW - 6;
/// Interior output rows per parallel band.
const BH: usize = 154;

/// The outer pixels AHD does not reach; LibRaw fills them with border_interpolate.
const BORDER: usize = 5;

/// Row stride of `RingTile::mos` (`left - 2 .. left + TW + 2`).
const MS: usize = TW + 4;
/// Row stride of `RingTile::green` and `RingTile::homo` (`[2][TW]`).
const GS: usize = 2 * TW;
/// Row stride of `RingTile::rgb` and `RingTile::lab` (`[2][3][TW]`).
const RS: usize = 6 * TW;

/// LibRaw's FC(row, col): the colour of a pixel from the `filters` pattern.
#[inline(always)]
fn fc(filters: u32, row: usize, col: usize) -> usize {
    ((filters >> ((((row << 1) & 14) | (col & 1)) << 1)) & 3) as usize
}

/// True when `filters` is a regular 2x2 Bayer cell (R, G, B, G, greens on a diagonal) on every
/// row pair: the layouts on which LibRaw's AHD reads only each pixel's own colour.
pub fn is_standard_bayer(filters: u32) -> bool {
    if filters != (filters & 0xff).wrapping_mul(0x0101_0101) {
        return false;
    }
    let (a, b, c, d) = (
        fc(filters, 0, 0),
        fc(filters, 0, 1),
        fc(filters, 1, 0),
        fc(filters, 1, 1),
    );
    if a == 1 && d == 1 {
        return (b == 0 && c == 2) || (b == 2 && c == 0);
    }
    if b == 1 && c == 1 {
        return (a == 0 && d == 2) || (a == 2 && d == 0);
    }
    false
}

/// `a * b + c` the way the C++ compiler that built rawpy's LibRaw evaluates `c += a * b`:
/// fused on AArch64 (Clang and GCC contract it there), two roundings elsewhere (no FMA in the
/// baseline x86-64 target, so nothing to contract to). Rust itself never contracts.
#[inline(always)]
fn madd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a * b + c
    }
}

/// C's `(int)v` as LibRaw's compilers do it. Past an int, x86 gives INT_MIN, which CLIP turns
/// into 0, where AArch64 and Rust's `as` saturate.
#[inline(always)]
fn to_int(v: f32) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_cvttss_si32, _mm_set_ss};
        // SAFETY: SSE is part of x86-64.
        unsafe { _mm_cvttss_si32(_mm_set_ss(v)) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        v as i32
    }
}

/// LibRaw's CLIP: clamp to 0..65535.
#[inline(always)]
fn clip(x: i32) -> i32 {
    x.clamp(0, 65535)
}

/// LibRaw's ULIM(x, y, z): clamp x between y and z, in either order.
#[inline(always)]
fn ulim(x: i32, y: i32, z: i32) -> i32 {
    x.min(y.max(z)).max(y.min(z))
}

/// LibRaw's `cielab(rgb, lab)` after its table setup.
#[inline(always)]
fn cielab(rgb: [u16; 3], cbrt: &[f32], xyz_cam: &[[f32; 4]; 3]) -> [i16; 3] {
    let mut xyz = [0.5f32; 3];
    for (c, &v) in rgb.iter().enumerate() {
        let v = v as f32;
        for k in 0..3 {
            xyz[k] = madd(xyz_cam[k][c], v, xyz[k]);
        }
    }
    let x = cbrt[clip(to_int(xyz[0])) as usize];
    let y = cbrt[clip(to_int(xyz[1])) as usize];
    let z = cbrt[clip(to_int(xyz[2])) as usize];
    [
        to_int(64.0 * madd(116.0, y, -16.0)) as i16,
        to_int(32000.0 * (x - y)) as i16,
        to_int(12800.0 * (y - z)) as i16,
    ]
}

/// What AHD compares neighbouring pixels by, and the code its samples are in meanwhile.
pub(crate) trait Metric: simd::SimdMetric + Sync {
    /// Whether samples are encoded for the interpolation and decoded after it.
    const CODED: bool;
    fn encode(&self, v: u16) -> u16;
    /// Lightness and two colour differences.
    fn triple(&self, rgb: [u16; 3]) -> [i16; 3];
    /// How far a pixel is from a straight line, from the second differences of the triple
    /// (`markesteijn`).
    fn roughness(&self, second: [i32; 3]) -> f32;
    /// The output pixel; `measured` is the linear sample of its own channel `own`.
    fn output<P: Sample>(&self, rgb: [u16; 3], own: usize, measured: u16) -> P;
}

/// LibRaw's metric, on linear samples.
pub(crate) struct Cielab {
    cbrt: &'static [f32; 0x10000],
    xyz_cam: [[f32; 4]; 3],
}

impl Cielab {
    pub(crate) fn new(rgb_cam: &[[f32; 3]; 3]) -> Self {
        Cielab {
            cbrt: setup::cbrt_table(),
            xyz_cam: setup::xyz_cam(rgb_cam),
        }
    }
}

impl Metric for Cielab {
    const CODED: bool = false;
    #[inline(always)]
    fn encode(&self, v: u16) -> u16 {
        v
    }
    #[inline(always)]
    fn triple(&self, rgb: [u16; 3]) -> [i16; 3] {
        cielab(rgb, self.cbrt, &self.xyz_cam)
    }
    /// LibRaw's int math, its wrap included.
    #[inline(always)]
    fn roughness(&self, [l, a, b]: [i32; 3]) -> f32 {
        let sqr = |v: i32| v.wrapping_mul(v);
        sqr(l)
            .wrapping_add(sqr(a + l * 500 / 232))
            .wrapping_add(sqr(b - l * 500 / 580)) as f32
    }
    #[inline(always)]
    fn output<P: Sample>(&self, rgb: [u16; 3], _own: usize, _measured: u16) -> P {
        P::from_rgb(rgb)
    }
}

/// Per-thread L1D circular buffers: 8 rows of scaled mosaic (`mr & 7`) and 4 rows each of
/// `green`, `rgb`, `lab` and `homo` (`tr & 3`), with tail padding for full-vector loads.
struct RingTile {
    mos: [u16; 8 * MS + 32],
    green: [u16; 4 * GS + 32],
    rgb: [u16; 4 * RS + 16],
    lab: [i16; 4 * RS + 16],
    homo: [u8; 4 * GS + 32],
}

impl RingTile {
    fn new() -> Box<Self> {
        Box::new(RingTile {
            mos: [0; 8 * MS + 32],
            green: [0; 4 * GS + 32],
            rgb: [0; 4 * RS + 16],
            lab: [0; 4 * RS + 16],
            homo: [0; 4 * GS + 32],
        })
    }
}

thread_local! {
    static TILE_TLS: Cell<Option<Box<RingTile>>> = const { Cell::new(None) };
}

fn with_ring_tile<R>(f: impl FnOnce(&mut RingTile) -> R) -> R {
    let mut tile = TILE_TLS.with(|c| c.take()).unwrap_or_else(RingTile::new);
    let res = f(&mut tile);
    TILE_TLS.with(|c| c.set(Some(tile)));
    res
}

/// Input source for a mosaic strip or single border sample.
trait MosaicSource: Sync {
    fn width(&self) -> usize;
    fn height(&self) -> usize;
    /// Fills `dst` (`mos_len` values starting at even column `mos_col0` of `row`), returning
    /// `(any_above_black, any_rejected_zero)`.
    fn load_strip(&self, row: usize, mos_col0: usize, dst: &mut [u16]) -> (bool, bool);
    /// Single scaled mosaic sample at `(row, col)`, used only on the 5-pixel outer border.
    fn sample(&self, row: usize, col: usize) -> u16;
}

struct SliceSource<'a> {
    mosaic: &'a [u16],
    width: usize,
    height: usize,
}

impl MosaicSource for SliceSource<'_> {
    #[inline(always)]
    fn width(&self) -> usize {
        self.width
    }
    #[inline(always)]
    fn height(&self) -> usize {
        self.height
    }
    #[inline(always)]
    fn load_strip(&self, row: usize, mos_col0: usize, dst: &mut [u16]) -> (bool, bool) {
        dst.copy_from_slice(&self.mosaic[row * self.width + mos_col0..][..dst.len()]);
        (true, false)
    }
    #[inline(always)]
    fn sample(&self, row: usize, col: usize) -> u16 {
        self.mosaic[row * self.width + col]
    }
}

struct SensorSource<'a> {
    sensor: &'a [u16],
    win: mosaic::Window,
    pattern: [[u8; 2]; 2],
    black: [u16; 4],
    gains: [f32; 4],
    reject_zero: bool,
}

impl MosaicSource for SensorSource<'_> {
    #[inline(always)]
    fn width(&self) -> usize {
        self.win.width
    }
    #[inline(always)]
    fn height(&self) -> usize {
        self.win.height
    }
    #[inline(always)]
    fn load_strip(&self, row: usize, mos_col0: usize, dst: &mut [u16]) -> (bool, bool) {
        let src = &self.sensor[(self.win.top + row) * self.win.stride + self.win.left + mos_col0..]
            [..dst.len()];
        let c = self.pattern[row & 1].map(usize::from);
        let p0 = mos_col0 & 1;
        let pair = [c[p0], c[1 - p0]];
        let bl = pair.map(|i| self.black[i]);
        let gn = pair.map(|i| self.gains[i]);
        if self.reject_zero {
            mosaic::scale_row::<true>(src, dst, bl, gn)
        } else {
            mosaic::scale_row::<false>(src, dst, bl, gn)
        }
    }
    #[inline(always)]
    fn sample(&self, row: usize, col: usize) -> u16 {
        let raw = self.sensor[(self.win.top + row) * self.win.stride + self.win.left + col];
        let c = self.pattern[row & 1][col & 1] as usize;
        mosaic::scale_one(raw, self.black[c], self.gains[c]).1
    }
}

struct CellsSource<'a> {
    cells: &'a [[u16; 4]],
    width: usize,
    height: usize,
    cell_width: usize,
    pattern: [[u8; 2]; 2],
}

impl MosaicSource for CellsSource<'_> {
    #[inline(always)]
    fn width(&self) -> usize {
        self.width
    }
    #[inline(always)]
    fn height(&self) -> usize {
        self.height
    }
    #[inline(always)]
    fn load_strip(&self, row: usize, mos_col0: usize, dst: &mut [u16]) -> (bool, bool) {
        debug_assert_eq!(mos_col0 & 1, 0);
        let cell0 = mos_col0 / 2;
        let n_cells = dst.len().div_ceil(2);
        let row_cells = &self.cells[row / 2 * self.cell_width + cell0..][..n_cells];
        let c = self.pattern[row & 1].map(usize::from);
        mosaic::unfold_cells_row(row_cells, c, dst);
        (true, false)
    }
    #[inline(always)]
    fn sample(&self, row: usize, col: usize) -> u16 {
        let c = self.pattern[row & 1][col & 1] as usize;
        self.cells[row / 2 * self.cell_width + col / 2][c]
    }
}

struct Ctx<S: MosaicSource, M: Metric> {
    src: S,
    filters: u32,
    metric: M,
    /// Use `neon` or `avx2`; false runs everything in scalar code. Set only where `has_simd()`,
    /// which is what makes the calls into them sound.
    #[cfg_attr(
        not(any(target_arch = "aarch64", target_arch = "x86_64")),
        allow(dead_code)
    )]
    simd: bool,
}

impl<S: MosaicSource, M: Metric> Ctx<S, M> {
    #[inline(always)]
    fn fc(&self, row: usize, col: usize) -> usize {
        fc(self.filters, row, col)
    }

    /// border_interpolate(BORDER) over `cols` of `row`: each missing colour is the mean of its
    /// samples in the 3x3 neighbourhood.
    fn border_cols<P: Sample>(&self, row: usize, cols: Range<usize>, out_row: &mut [P]) {
        let (w, h) = (self.src.width(), self.src.height());
        for col in cols {
            let (mut sum, mut n) = ([0u32; 3], [0u32; 3]);
            for y in row.saturating_sub(1)..(row + 2).min(h) {
                for x in col.saturating_sub(1)..(col + 2).min(w) {
                    let f = self.fc(y, x);
                    sum[f] += self.metric.encode(self.src.sample(y, x)) as u32;
                    n[f] += 1;
                }
            }
            let own = self.fc(row, col);
            let measured = self.src.sample(row, col);
            let rgb = [0, 1, 2].map(|c| {
                if c == own {
                    measured
                } else {
                    match n[c] {
                        0 => 0,
                        1 => sum[c] as u16,
                        2 => (sum[c] >> 1) as u16,
                        3 => ((sum[c] as u64 * 0x5555_5556) >> 32) as u16,
                        4 => (sum[c] >> 2) as u16,
                        _ => (sum[c] / n[c]) as u16,
                    }
                }
            });
            out_row[col] = self.metric.output(rgb, own, measured);
        }
    }

    /// ahd_interpolate_green_h_and_v for one row `g_row` of a strip starting at `left`.
    fn green_step(&self, g_row: usize, left: usize, tclimit: usize, tr: usize, t: &mut RingTile) {
        let gs_slot = (tr & 3) * GS;
        let first = self.fc(g_row, left) & 1;
        let mut tc = first;
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if self.simd {
            let m_rows = [
                ((g_row - 2) & 7) * MS,
                ((g_row - 1) & 7) * MS,
                (g_row & 7) * MS,
                ((g_row + 1) & 7) * MS,
                ((g_row + 2) & 7) * MS,
            ];
            // SAFETY: `self.simd` is set only where `has_simd()`.
            tc = unsafe { simd::green_row(&t.mos, m_rows, first, tclimit, gs_slot, &mut t.green) };
            if tc > first {
                let last = tclimit.min(TW - 1) - 15;
                let last = last - (last - first) % 2;
                if last + 16 > tc {
                    tc = unsafe {
                        simd::green_row(&t.mos, m_rows, last, tclimit, gs_slot, &mut t.green)
                    };
                }
            }
        }
        while tc < tclimit {
            let m_at =
                |r: usize, dc: isize| t.mos[(r & 7) * MS + (2 + tc as isize + dc) as usize] as i32;
            let (l, ctr, r) = (m_at(g_row, -1), m_at(g_row, 0), m_at(g_row, 1));
            let val = ((l + ctr + r) * 2 - m_at(g_row, -2) - m_at(g_row, 2)) >> 2;
            t.green[gs_slot + tc] = ulim(val, l, r) as u16;
            let (u, d) = (m_at(g_row - 1, 0), m_at(g_row + 1, 0));
            let val = ((u + ctr + d) * 2 - m_at(g_row - 2, 0) - m_at(g_row + 2, 0)) >> 2;
            t.green[gs_slot + TW + tc] = ulim(val, u, d) as u16;
            tc += 2;
        }
    }

    /// ahd_interpolate_r_and_b_in_rgb_and_convert_to_cielab for one row `rb_r` of a strip.
    fn rb_step(&self, rb_r: usize, left: usize, tclimit: usize, rb_tr: usize, t: &mut RingTile) {
        let out_slot = (rb_tr & 3) * RS;
        #[allow(unused_mut)]
        let mut start = 1usize;
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if self.simd {
            let m_rows = [
                ((rb_r - 1) & 7) * MS,
                (rb_r & 7) * MS,
                ((rb_r + 1) & 7) * MS,
            ];
            let g_rows = [
                ((rb_tr - 1) & 3) * GS,
                (rb_tr & 3) * GS,
                ((rb_tr + 1) & 3) * GS,
            ];
            let mut run = |c: usize| {
                // SAFETY: `self.simd` is set only where `has_simd()`.
                unsafe {
                    if self.fc(rb_r, left + c) == 1 {
                        let f = self.fc(rb_r, left + c + 1);
                        simd::rb_row::<0, M>(
                            f,
                            c,
                            tclimit,
                            m_rows,
                            g_rows,
                            out_slot,
                            t,
                            &self.metric,
                        )
                    } else {
                        let f = self.fc(rb_r, left + c);
                        simd::rb_row::<1, M>(
                            f,
                            c,
                            tclimit,
                            m_rows,
                            g_rows,
                            out_slot,
                            t,
                            &self.metric,
                        )
                    }
                }
            };
            start = run(1);
            if start > 1 && start < tclimit {
                start = run(tclimit - 16);
            }
        }
        let mos_ref = &t.mos;
        let green_ref = &t.green;
        let m_at = |r: usize, c_tile: usize| mos_ref[(r & 7) * MS + 2 + c_tile] as i32;
        for d in 0..2 {
            for tc in start..tclimit {
                let col = left + tc;
                let g = |dr: isize, dc: isize| {
                    let r_slot = ((rb_tr as isize + dr) as usize) & 3;
                    green_ref[r_slot * GS + d * TW + (tc as isize + dc) as usize] as i32
                };
                let own = self.fc(rb_r, col);
                let mut px = [0u16; 3];
                if own == 1 {
                    let c = self.fc(rb_r + 1, col);
                    let t1 = 2 - c;
                    let ctr = m_at(rb_r, tc);
                    let v =
                        ctr + ((m_at(rb_r, tc - 1) + m_at(rb_r, tc + 1) - g(0, -1) - g(0, 1)) >> 1);
                    px[t1] = clip(v) as u16;
                    let v =
                        ctr + ((m_at(rb_r - 1, tc) + m_at(rb_r + 1, tc) - g(-1, 0) - g(1, 0)) >> 1);
                    px[c] = clip(v) as u16;
                    px[1] = ctr as u16;
                } else {
                    let c = 2 - own;
                    let v = g(0, 0)
                        + ((m_at(rb_r - 1, tc - 1)
                            + m_at(rb_r - 1, tc + 1)
                            + m_at(rb_r + 1, tc - 1)
                            + m_at(rb_r + 1, tc + 1)
                            - g(-1, -1)
                            - g(-1, 1)
                            - g(1, -1)
                            - g(1, 1)
                            + 1)
                            >> 2);
                    px[c] = clip(v) as u16;
                    px[own] = m_at(rb_r, tc) as u16;
                    px[1] = g(0, 0) as u16;
                }
                let lab = self.metric.triple(px);
                let base = out_slot + d * 3 * TW + tc;
                for k in 0..3 {
                    t.rgb[base + k * TW] = px[k];
                    t.lab[base + k * TW] = lab[k];
                }
            }
        }
    }

    /// ahd_interpolate_build_homogeneity_map for one row at ring index `h_tr`.
    fn homo_step(&self, tclimit: usize, h_tr: usize, t: &mut RingTile) {
        let homo_slot = (h_tr & 3) * GS;
        #[allow(unused_mut)]
        let mut start = 2usize;
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if self.simd {
            let lab_rows = [
                ((h_tr - 1) & 3) * RS,
                (h_tr & 3) * RS,
                ((h_tr + 1) & 3) * RS,
            ];
            // SAFETY: `self.simd` is set only where `has_simd()`.
            start = unsafe { simd::homo_row(&t.lab, lab_rows, homo_slot, &mut t.homo, 2, tclimit) };
            if start > 2 && start < tclimit {
                start = unsafe {
                    simd::homo_row(
                        &t.lab,
                        lab_rows,
                        homo_slot,
                        &mut t.homo,
                        tclimit - simd::BLOCK,
                        tclimit,
                    )
                };
            }
        }
        for tc in start..tclimit {
            let mut ldiff = [[0u32; 4]; 2];
            let mut abdiff = [[0u32; 4]; 2];
            let lab_at = |d: usize, r_slot: usize, c_idx: usize| {
                [0, 1, 2].map(|k| t.lab[r_slot * RS + (d * 3 + k) * TW + c_idx])
            };
            let neighbors = [
                (h_tr & 3, tc - 1),
                (h_tr & 3, tc + 1),
                ((h_tr - 1) & 3, tc),
                ((h_tr + 1) & 3, tc),
            ];
            for d in 0..2 {
                let lix = lab_at(d, h_tr & 3, tc);
                for (k, &(rs, cs)) in neighbors.iter().enumerate() {
                    let adj = lab_at(d, rs, cs);
                    ldiff[d][k] = (lix[0] as i32 - adj[0] as i32).unsigned_abs();
                    // SQR in int: the sum can pass 2^31 and wraps (the C code's int math).
                    let da = lix[1] as i32 - adj[1] as i32;
                    let db = lix[2] as i32 - adj[2] as i32;
                    abdiff[d][k] = da.wrapping_mul(da).wrapping_add(db.wrapping_mul(db)) as u32;
                }
            }
            let leps = ldiff[0][0]
                .max(ldiff[0][1])
                .min(ldiff[1][2].max(ldiff[1][3]));
            let abeps = abdiff[0][0]
                .max(abdiff[0][1])
                .min(abdiff[1][2].max(abdiff[1][3]));
            for d in 0..2 {
                t.homo[homo_slot + d * TW + tc] = (0..4)
                    .filter(|&k| ldiff[d][k] <= leps && abdiff[d][k] <= abeps)
                    .count() as u8;
            }
        }
    }

    /// ahd_interpolate_combine_homogeneous_pixels for one row at ring index `c_tr`.
    fn combine_step<P: Sample>(
        &self,
        left: usize,
        tclimit: usize,
        c_tr: usize,
        t: &RingTile,
        row_out: &mut [P],
    ) {
        let rgb_slot = (c_tr & 3) * RS;
        #[allow(unused_mut)]
        let mut start = 3usize;
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if self.simd {
            let homo_rows = [
                ((c_tr - 1) & 3) * GS,
                (c_tr & 3) * GS,
                ((c_tr + 1) & 3) * GS,
            ];
            let mut run = |c: usize| {
                let out = &mut row_out[left..];
                // SAFETY: `self.simd` is set only where `has_simd()`.
                unsafe { P::combine_simd(&t.rgb, rgb_slot, &t.homo, homo_rows, c, tclimit, out) }
            };
            start = run(3);
            if start > 3 && start < tclimit {
                start = run(tclimit - simd::BLOCK);
            }
        }
        for tc in start..tclimit {
            let mut hm = [0i32; 2];
            for (d, h) in hm.iter_mut().enumerate() {
                for dr in [-1isize, 0, 1] {
                    let rs = ((c_tr as isize + dr) as usize) & 3;
                    for c in tc - 1..=tc + 1 {
                        *h += t.homo[rs * GS + d * TW + c] as i32;
                    }
                }
            }
            let base = rgb_slot + tc;
            let a = [0, 1, 2].map(|k| t.rgb[base + k * TW]);
            let b = [0, 1, 2].map(|k| t.rgb[base + (3 + k) * TW]);
            let rgb = match hm[0].cmp(&hm[1]) {
                Ordering::Greater => a,
                Ordering::Less => b,
                Ordering::Equal => [0, 1, 2].map(|c| ((a[c] as i32 + b[c] as i32) >> 1) as u16),
            };
            row_out[left + tc] = P::from_rgb(rgb);
        }
    }
}

/// The smallest side this handles; LibRaw's border fill and tiles overlap oddly below it.
pub const MIN_SIDE: usize = 16;

/// AHD demosaic of a `width` pixel wide Bayer `mosaic` into `out`. `pattern[row & 1][col & 1]`
/// is each pixel's colour: 0 (R), 1 (G), 2 (B) or 3 (second G). `rgb_cam` is LibRaw's camera
/// matrix (`setup::rgb_cam`), or None for NegPy's demosaic: the interpolation runs on `log_code`,
/// and each pixel keeps its measured sample.
///
/// # Panics
/// If the sizes do not match, a side is below `MIN_SIDE`, or `pattern` is not standard Bayer
/// with a second green (`cell_filters`).
pub fn demosaic<P: Sample>(
    mosaic: &[u16],
    width: usize,
    pattern: [[u8; 2]; 2],
    rgb_cam: Option<&[[f32; 3]; 3]>,
    out: &mut [P],
) {
    let height = mosaic.len() / width;
    assert!(mosaic.len() == width * height);
    let src = SliceSource {
        mosaic,
        width,
        height,
    };
    run(src, pattern, rgb_cam, out, has_simd());
}

/// Fused black-level subtraction, white-balance scaling and AHD demosaic directly from a raw
/// `sensor` window into `out` (`[u16; 3]` or `[f32; 3]`), without allocating a full-frame mosaic.
/// Returns false when no visible pixel is above black, or when `reject_zero` is set and any
/// visible sensor value is 0.
#[allow(clippy::too_many_arguments)]
pub fn demosaic_sensor<P: Sample>(
    sensor: &[u16],
    win: mosaic::Window,
    pattern: [[u8; 2]; 2],
    black: [u16; 4],
    gains: [f32; 4],
    reject_zero: bool,
    rgb_cam: Option<&[[f32; 3]; 3]>,
    out: &mut [P],
) -> bool {
    assert!(
        win.left + win.width <= win.stride && (win.top + win.height) * win.stride <= sensor.len()
    );
    let src = SensorSource {
        sensor,
        win,
        pattern,
        black,
        gains,
        reject_zero,
    };
    run(src, pattern, rgb_cam, out, has_simd())
}

/// Fused 2x2 cell unpack and AHD demosaic into `out` (`[u16; 3]` or `[f32; 3]`), without
/// allocating a full-frame mosaic.
pub fn demosaic_cells<P: Sample>(
    cells: &[[u16; 4]],
    width: usize,
    height: usize,
    pattern: [[u8; 2]; 2],
    rgb_cam: Option<&[[f32; 3]; 3]>,
    out: &mut [P],
) {
    let cell_width = width.div_ceil(2);
    assert_eq!(cells.len(), cell_width * height.div_ceil(2));
    let src = CellsSource {
        cells,
        width,
        height,
        cell_width,
        pattern,
    };
    run(src, pattern, rgb_cam, out, has_simd());
}

/// LibRaw's `filters` for a 2x2 pattern once the second green counts as green, or None unless
/// the pattern holds each of R, G, B and second G once, with the greens on a diagonal.
pub fn cell_filters(pattern: [[u8; 2]; 2]) -> Option<u32> {
    let [[a, b], [c, d]] = pattern;
    let mut seen = [a, b, c, d];
    seen.sort();
    if seen != [0, 1, 2, 3] {
        return None;
    }
    let cell = [a, b, c, d]
        .iter()
        .rev()
        .fold(0u32, |f, &c| f << 2 | if c == 3 { 1 } else { c as u32 });
    let filters = cell * 0x0101_0101;
    // The pattern repeats every 2 rows, filters every 8 rows of 2 columns.
    is_standard_bayer(filters).then_some(filters)
}

fn run<S: MosaicSource, P: Sample>(
    src: S,
    pattern: [[u8; 2]; 2],
    rgb_cam: Option<&[[f32; 3]; 3]>,
    out: &mut [P],
    simd: bool,
) -> bool {
    match rgb_cam {
        Some(m) => run_metric(src, pattern, Cielab::new(m), out, simd),
        None => run_metric(src, pattern, LogCode::new(), out, simd),
    }
}

fn run_metric<S: MosaicSource, M: Metric, P: Sample>(
    src: S,
    pattern: [[u8; 2]; 2],
    metric: M,
    out: &mut [P],
    simd: bool,
) -> bool {
    let filters = cell_filters(pattern).expect("a standard Bayer pattern");
    let (w, h) = (src.width(), src.height());
    assert!(w >= MIN_SIDE && h >= MIN_SIDE && out.len() == w * h);
    assert!(!simd || has_simd());

    let ctx = Ctx {
        src,
        filters,
        metric,
        simd,
    };

    // Partition all output rows 0..h into disjoint bands so border fill and interior combine
    // fault and write each band's pages in parallel.
    let interior_h = h - 2 * BORDER;
    let num_bands = interior_h.div_ceil(BH);
    let mut bands: Vec<(usize, usize, &mut [P])> = Vec::with_capacity(num_bands);
    let mut rem = out;
    for b in 0..num_bands {
        let out_r0 = BORDER + b * BH;
        let out_r1 = (out_r0 + BH).min(h - BORDER);
        let slice_r0 = if b == 0 { 0 } else { out_r0 };
        let slice_r1 = if b + 1 == num_bands { h } else { out_r1 };
        let (head, tail) = rem.split_at_mut((slice_r1 - slice_r0) * w);
        bands.push((slice_r0, out_r0, head));
        rem = tail;
    }

    let (lit, zero) = bands
        .into_par_iter()
        .map(|(slice_r0, out_r0, band_out)| {
            let slice_r1 = slice_r0 + band_out.len() / w;
            let out_r1 = if slice_r1 == h { h - BORDER } else { slice_r1 };

            for r in slice_r0..out_r0 {
                ctx.border_cols(r, 0..w, &mut band_out[(r - slice_r0) * w..][..w]);
            }

            let (mut lit, mut zero) = (false, false);
            // The linear samples of the rows in `RingTile::mos`, and one row of combined codes.
            let mut measured = [0u16; 8 * MS];
            let mut codes = [[0u16; 3]; TW];
            with_ring_tile(|t| {
                let top = out_r0 - 3;
                let g_end = out_r1 + 3;
                let mut left = 2usize;
                while left < w - BORDER {
                    let is_first = left == 2;
                    let is_last = left + STEP_W >= w - BORDER;
                    let collimit_g = (left + TW).min(w - 2);
                    let collimit_rb = (left + TW - 1).min(w - 3);
                    let collimit_h = (left + TW - 2).min(w - 4);
                    let collimit_c = (left + TW - 3).min(w - 5);
                    let mos_col0 = left - 2;
                    let mos_len = (collimit_g + 2) - mos_col0;
                    let mut load = |mr: usize, measured: &mut [u16], t: &mut RingTile| {
                        let at = (mr & 7) * MS;
                        let mos = &mut t.mos[at..][..mos_len];
                        let (l, z) = if M::CODED {
                            let linear = &mut measured[at..][..mos_len];
                            let found = ctx.src.load_strip(mr, mos_col0, linear);
                            for (code, &v) in mos.iter_mut().zip(linear.iter()) {
                                *code = ctx.metric.encode(v);
                            }
                            found
                        } else {
                            ctx.src.load_strip(mr, mos_col0, mos)
                        };
                        lit |= l;
                        zero |= z;
                    };

                    for mr in (top - 2)..(top + 2) {
                        load(mr, &mut measured, t);
                    }

                    for g_row in top..g_end {
                        let mr = g_row + 2;
                        load(mr, &mut measured, t);

                        let tr = g_row - top;
                        ctx.green_step(g_row, left, collimit_g - left, tr, t);

                        if tr >= 2 {
                            ctx.rb_step(g_row - 1, left, collimit_rb - left, tr - 1, t);
                        }
                        if tr >= 4 {
                            ctx.homo_step(collimit_h - left, tr - 2, t);
                        }
                        if tr >= 6 {
                            let c_r = g_row - 3;
                            let row_out = &mut band_out[(c_r - slice_r0) * w..][..w];
                            if is_first {
                                ctx.border_cols(c_r, 0..BORDER, row_out);
                            }
                            if M::CODED {
                                let end = collimit_c - left;
                                ctx.combine_step(0, end, tr - 3, t, &mut codes);
                                let linear = &measured[(c_r & 7) * MS + 2..][..end];
                                for tc in 3..end {
                                    let own = ctx.fc(c_r, left + tc);
                                    row_out[left + tc] =
                                        ctx.metric.output(codes[tc], own, linear[tc]);
                                }
                            } else {
                                ctx.combine_step(left, collimit_c - left, tr - 3, t, row_out);
                            }
                            if is_last {
                                ctx.border_cols(c_r, (w - BORDER)..w, row_out);
                            }
                        }
                    }
                    left += STEP_W;
                }
            });

            for r in out_r1..slice_r1 {
                ctx.border_cols(r, 0..w, &mut band_out[(r - slice_r0) * w..][..w]);
            }
            (lit, zero)
        })
        .reduce(|| (false, false), |a, b| (a.0 | b.0, a.1 | b.1));
    lit && !zero
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_bayer_layouts() {
        // RGGB, BGGR, GRBG, GBRG after G2 is merged into G.
        for f in [0x94949494u32, 0x16161616, 0x61616161, 0x49494949] {
            assert!(is_standard_bayer(f), "{f:08x}");
        }
        // G2 not merged, a pattern that changes over 8 rows, and an all-green cell.
        for f in [0xb4b4b4b4u32, 0x94949416, 0x55555555] {
            assert!(!is_standard_bayer(f), "{f:08x}");
        }
    }

    const LAYOUTS: [[[u8; 2]; 2]; 4] = [
        [[0, 1], [3, 2]],
        [[2, 3], [1, 0]],
        [[1, 0], [2, 3]],
        [[1, 2], [0, 3]],
    ];

    /// A camera matrix of typical size.
    const RGB_CAM: [[f32; 3]; 3] = [[1.8, -0.7, -0.1], [-0.2, 1.6, -0.4], [0.0, -0.6, 1.6]];
    /// One that sends X and Y to opposite ends, so that Lab differences pass a signed short.
    const WILD_CAM: [[f32; 3]; 3] = [[20.0, -20.0, 0.0], [-10.0, 10.0, 0.0], [0.0, 0.0, 1.0]];

    #[test]
    fn cell_patterns() {
        assert_eq!(cell_filters(LAYOUTS[0]), Some(0x9494_9494));
        assert_eq!(cell_filters(LAYOUTS[1]), Some(0x1616_1616));
        assert_eq!(cell_filters(LAYOUTS[2]), Some(0x6161_6161));
        assert_eq!(cell_filters(LAYOUTS[3]), Some(0x4949_4949));
        // One green index for both greens (the cell then lost one), greens side by side, 4 colours.
        for p in [[[0, 1], [1, 2]], [[1, 3], [0, 2]], [[0, 1], [4, 2]]] {
            assert_eq!(cell_filters(p), None, "{p:?}");
        }
    }

    /// A w x h mosaic: noise, or a smooth scene with hard edges and clipped areas.
    fn input(w: usize, h: usize, noise: bool) -> Vec<u16> {
        let mut s = (w * 31 + h) as u64 | 1;
        (0..w * h)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let (r, c) = (i / w, i % w);
                if noise {
                    ((s >> 48) as u16).max(1)
                } else if (c / 9 + r / 11) % 5 == 0 {
                    65535
                } else {
                    (((r * 37 + c * 91) % 30000) as u16 + (s >> 58) as u16).max(1)
                }
            })
            .collect()
    }

    fn demosaiced(
        mosaic: &[u16],
        w: usize,
        pattern: [[u8; 2]; 2],
        rgb_cam: Option<&[[f32; 3]; 3]>,
        simd: bool,
    ) -> Vec<[u16; 3]> {
        let height = mosaic.len() / w;
        let mut out = vec![[0; 3]; mosaic.len()];
        let src = SliceSource {
            mosaic,
            width: w,
            height,
        };
        super::run(src, pattern, rgb_cam, &mut out, simd);
        out
    }

    /// Bands share no data, so the result cannot depend on how many threads run them or in what
    /// order (LibRaw's own OpenMP AHD can: its tiles read rows a neighbouring band is writing).
    #[test]
    fn same_result_on_one_thread_and_many() {
        let (w, h) = (1500, 1300); // several bands of several strips
        let mosaic = input(w, h, true);
        let run = |threads: usize, cam| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| demosaiced(&mosaic, w, LAYOUTS[2], cam, has_simd()))
        };
        for cam in [Some(&RGB_CAM), None] {
            let one = run(1, cam);
            for _ in 0..3 {
                assert!(run(8, cam) == one);
            }
        }
    }

    /// The NEON or AVX2 code against the scalar code: all four layouts, and widths and heights
    /// that leave every remainder after the blocks, strips and bands.
    #[test]
    fn simd_matches_scalar() {
        if !has_simd() {
            // CI is where the AVX2 code meets a real x86 processor, so it must not skip this.
            assert!(
                std::env::var_os("CI").is_none(),
                "this CI runner lacks AVX2"
            );
            return;
        }
        for pattern in LAYOUTS {
            for w in (MIN_SIDE..52)
                .chain(TW - 4..TW + 24)
                .chain([STEP_W * 2 + 11])
            {
                for (noise, cam) in [
                    (true, Some(&RGB_CAM)),
                    (false, Some(&RGB_CAM)),
                    (true, Some(&WILD_CAM)),
                    (true, None),
                    (false, None),
                ] {
                    if cam == Some(&WILD_CAM) && w > 52 {
                        continue;
                    }
                    let h = MIN_SIDE + w % 37 + if w % 3 == 0 { BH + 10 } else { 0 };
                    let mosaic = input(w, h, noise);
                    let [a, b] =
                        [true, false].map(|simd| demosaiced(&mosaic, w, pattern, cam, simd));
                    assert!(a == b, "{pattern:?} {w}x{h} noise {noise} {cam:?}");
                }
            }
        }
    }

    #[test]
    fn fused_sensor_and_cells_match_demosaic_and_f32() {
        let black = [200, 210, 190, 205];
        let gains = mosaic::gains([2.1, 1.0, 1.6, 1.04], 16000);
        for pat in LAYOUTS {
            for (h, w) in [(17, 19), (170, 263)] {
                let stride = w + 5;
                let mut sensor = input(stride, h + 4, false);
                for v in &mut sensor {
                    *v = (*v % 15000) + 220;
                }
                let win = mosaic::Window {
                    stride,
                    top: 1,
                    left: 3,
                    width: w,
                    height: h,
                };
                let mos = mosaic::from_sensor(&sensor, win, pat, black, gains).unwrap();
                let mut want = vec![[0u16; 3]; w * h];
                demosaic(&mos, w, pat, Some(&RGB_CAM), &mut want);

                let mut got_u16 = vec![[0u16; 3]; w * h];
                assert!(demosaic_sensor(
                    &sensor,
                    win,
                    pat,
                    black,
                    gains,
                    true,
                    Some(&RGB_CAM),
                    &mut got_u16
                ));
                assert_eq!(got_u16, want);

                let mut got_f32 = vec![[0.0f32; 3]; w * h];
                assert!(demosaic_sensor(
                    &sensor,
                    win,
                    pat,
                    black,
                    gains,
                    false,
                    Some(&RGB_CAM),
                    &mut got_f32
                ));
                let mut want_f32 = vec![0.0f32; w * h * 3];
                crate::convert::uint16_to_float32(want.as_flattened(), &mut want_f32);
                assert_eq!(
                    got_f32
                        .as_flattened()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    want_f32.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                );

                // A zero in any visible pixel is rejected: here the corners and a strip's edge.
                for (r, c) in [
                    (0, 0),
                    (0, w - 1),
                    (h - 1, 0),
                    (h - 1, w - 1),
                    (h / 2, STEP_W.min(w - 1)),
                ] {
                    let mut with_zero = sensor.clone();
                    with_zero[(win.top + r) * stride + win.left + c] = 0;
                    assert!(
                        !demosaic_sensor(
                            &with_zero,
                            win,
                            pat,
                            black,
                            gains,
                            true,
                            Some(&RGB_CAM),
                            &mut got_u16
                        ),
                        "zero at {r}, {c}"
                    );
                }

                // Cells route
                let cw = w.div_ceil(2);
                let ch = h.div_ceil(2);
                let mut cells = vec![[0u16; 4]; cw * ch];
                for r in 0..h {
                    for c in 0..w {
                        cells[r / 2 * cw + c / 2][pat[r & 1][c & 1] as usize] = mos[r * w + c];
                    }
                }
                let mut from_c = vec![[0u16; 3]; w * h];
                demosaic_cells(&cells, w, h, pat, Some(&RGB_CAM), &mut from_c);
                assert_eq!(from_c, want);
            }
        }
    }

    /// NegPy's demosaic from each source, and what it promises: measured samples stay as they are,
    /// and scaling one channel moves no other.
    #[test]
    fn log_code_keeps_samples_and_ignores_the_source() {
        for pat in LAYOUTS {
            for (h, w) in [(17, 19), (170, 263)] {
                let mos = input(w, h, false);
                let mut want = vec![[0u16; 3]; w * h];
                demosaic(&mos, w, pat, None, &mut want);
                let color = |r: usize, c: usize| pat[r & 1][c & 1] as usize;
                for (i, px) in want.iter().enumerate() {
                    assert_eq!(
                        px[color(i / w, i % w) % 3 + color(i / w, i % w) / 3],
                        mos[i]
                    );
                }

                let cw = w.div_ceil(2);
                let mut cells = vec![[0u16; 4]; cw * h.div_ceil(2)];
                for (i, &v) in mos.iter().enumerate() {
                    let (r, c) = (i / w, i % w);
                    cells[r / 2 * cw + c / 2][color(r, c)] = v;
                }
                let mut got = vec![[0u16; 3]; w * h];
                demosaic_cells(&cells, w, h, pat, None, &mut got);
                assert_eq!(got, want);

                let mut unit = vec![[0f32; 3]; w * h];
                demosaic(&mos, w, pat, None, &mut unit);
                for (u, v) in unit.as_flattened().iter().zip(want.as_flattened()) {
                    assert!((u * 65535.0 - *v as f32).abs() <= 0.51, "{u} {v}");
                }
            }
        }
    }

    #[test]
    fn ulim_matches_libraw() {
        let lim = |x: i32, lo: i32, hi: i32| lo.max(x.min(hi));
        for x in -3..70 {
            for y in [0, 5, 64] {
                for z in [0, 7, 64] {
                    let want = if y < z { lim(x, y, z) } else { lim(x, z, y) };
                    assert_eq!(ulim(x, y, z), want, "{x} {y} {z}");
                }
            }
        }
    }
}
