//! Port of LibRaw 0.22.1's AHD demosaic (`src/demosaic/ahd_demosaic.cpp`) and of the steps it
//! needs around it (`setup`). It must give the same image as rawpy's AHD decode bit for bit, so
//! it follows that code step by step: the same integer widths, shifts and clamps, and the same
//! float operations in the same order.
//!
//! The input is a mosaic after black subtraction and white balance. `mosaic::from_sensor` makes
//! it from the sensor values as LibRaw does. Where rawpy does not expose all that takes,
//! `mosaic::from_cells` takes LibRaw's own, which rawpy returns from a `half_size`,
//! `four_color_rgb` decode: one pixel per 2x2 cell holding its R, G, B and second G.
//! `negpy/infrastructure/loaders/ahd.py` chooses.
//!
//! Adaptive Homogeneity-Directed interpolation is based on the work of Keigo Hirakawa, Thomas
//! Parks and Paul Lee. LibRaw's implementation derives from dcraw.c by Dave Coffin; LibRaw is
//! copyright LibRaw LLC and licensed LGPL-2.1 or CDDL-1.0.
//!
//! It is organised differently, which changes no value:
//! - LibRaw demosaics in place and reads neighbours from pixels that earlier tiles overwrote.
//!   On a standard Bayer layout every read is of a pixel's own colour, which those tiles write
//!   back unchanged, so this reads a separate `mosaic` that nothing writes. Bands of tiles can
//!   then run in parallel.
//! - The tile starting at row `top` writes rows `top + 3 .. top + TS - 3`. A band is one row of
//!   tiles, so it owns its output rows.
//! - Tiles are smaller than LibRaw's, and their buffers hold planes, not interleaved pixels.
//!
//! So bands share nothing they write: each reads only `mosaic` (complete before any band starts)
//! and its own tile buffers, and writes only its own tiles and output rows, which it gets as
//! disjoint `&mut` slices. LibRaw's OpenMP build parallelises the same loop without this: its
//! tiles read `image` rows that the neighbouring band's combine step is writing.
//! `same_result_on_one_thread_and_many` checks the result does not depend on scheduling.
//!
//! On AArch64, `neon` does the rows in blocks of 8 or 16 pixels, and the scalar code what is too
//! narrow for a block. `neon_matches_scalar` checks that both give the same values.

use std::cmp::Ordering;

use rayon::prelude::*;

pub mod mosaic;
#[cfg(target_arch = "aarch64")]
mod neon;
pub mod setup;

/// True where `neon` runs. The scalar code alone is slower per core than LibRaw's.
pub const HAS_SIMD: bool = cfg!(target_arch = "aarch64");

/// Tile size. LibRaw uses 512 (LIBRAW_AHD_TILE); the result does not depend on it, since each
/// tile computes the 3-pixel margin its own output needs. Small tiles stay in cache and give
/// more, evener bands to share between threads.
const TS: usize = 160;
/// Tiles overlap by those margins.
const STEP: usize = TS - 6;

/// The outer pixels AHD does not reach; LibRaw fills them with border_interpolate.
const BORDER: usize = 5;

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
    // (int)x truncates toward zero, as `as` does (in range here).
    let x = cbrt[clip(xyz[0] as i32) as usize];
    let y = cbrt[clip(xyz[1] as i32) as usize];
    let z = cbrt[clip(xyz[2] as i32) as usize];
    // short(64 * (116 * y - 16)): 116 * y - 16 contracts like `c += a * b` above.
    // 64 * 500 and 64 * 200 are int constants, so a and b are one multiply each.
    // short(float) truncates; the values are within i16 since cbrt[] lies in [16/116, 1].
    [
        (64.0 * madd(116.0, y, -16.0)) as i32 as i16,
        (32000.0 * (x - y)) as i32 as i16,
        (12800.0 * (y - z)) as i32 as i16,
    ]
}

/// Per-band scratch: LibRaw's 26 * TS * TS byte tile buffer, split by type.
struct Tile {
    /// The green step's output: LibRaw keeps it in channel 1 of `rgb`; a plane of its own is
    /// the same values, cheaper to read in the red/blue step.
    green: Vec<u16>, // [TS][2][TS]: row, direction, column (`gi`)
    /// LibRaw interleaves R, G, B (and L, a, b) per pixel; as planes they load and store without
    /// shuffles. Planes are interleaved by row, not stacked: planes TS * TS apart would share
    /// cache sets and evict each other.
    rgb: Vec<u16>, // [TS][2][3][TS]: row, direction, channel, column (`ri`)
    lab: Vec<i16>, // as rgb
    homo: Vec<u8>, // as green
}

/// Row stride of `Tile::green` and `Tile::homo`.
const GS: usize = 2 * TS;
/// Row stride of `Tile::rgb` and `Tile::lab`.
const RS: usize = 6 * TS;

/// Index of direction `d` at tile row `tr`, column `tc` in `Tile::green` and `Tile::homo`.
#[inline(always)]
fn gi(d: usize, tr: usize, tc: usize) -> usize {
    tr * GS + d * TS + tc
}

/// Index of channel `k` of direction `d` at tile row `tr`, column `tc` in `Tile::rgb`, `lab`.
#[inline(always)]
fn ri(d: usize, k: usize, tr: usize, tc: usize) -> usize {
    tr * RS + (d * 3 + k) * TS + tc
}

impl Tile {
    fn new() -> Self {
        Tile {
            // Padding: NEON blocks load whole vectors, so on the last row they read (but never
            // use) a couple of values past the last column.
            green: vec![0; 2 * TS * TS + 16],
            rgb: vec![0; 6 * TS * TS],
            lab: vec![0; 6 * TS * TS],
            homo: vec![0; 2 * TS * TS],
        }
    }
}

struct Ctx<'a> {
    mosaic: &'a [u16],
    width: usize,
    height: usize,
    filters: u32,
    cbrt: &'a [f32; 0x10000],
    xyz_cam: &'a [[f32; 4]; 3],
    /// Use the NEON code (AArch64 only); false runs everything in scalar code.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    simd: bool,
}

impl Ctx<'_> {
    /// image[row * width + col][own colour].
    #[inline(always)]
    fn m(&self, row: usize, col: usize) -> i32 {
        self.mosaic[row * self.width + col] as i32
    }

    #[inline(always)]
    fn fc(&self, row: usize, col: usize) -> usize {
        fc(self.filters, row, col)
    }

    /// ahd_interpolate_green_h_and_v.
    fn green(&self, top: usize, left: usize, t: &mut Tile) {
        let rowlimit = (top + TS).min(self.height - 2);
        let collimit = (left + TS).min(self.width - 2);
        for row in top..rowlimit {
            let mut col = left + (self.fc(row, left) & 1);
            #[cfg(target_arch = "aarch64")]
            if self.simd {
                // SAFETY: NEON is always present on AArch64.
                let mut run =
                    |c| unsafe { self.green_row(row, left, c, collimit, row - top, &mut t.green) };
                let first = col;
                col = run(first);
                // Finish with one block overlapping the last (same red/blue columns, so the same
                // parity as `first`); see `neon` on why repeating pixels is safe.
                if col > first {
                    let last = collimit.min(left + TS - 1) - 15;
                    let last = last - (last - first) % 2;
                    if last + 16 > col {
                        col = run(last);
                    }
                }
            }
            while col < collimit {
                let (l, ctr, r) = (self.m(row, col - 1), self.m(row, col), self.m(row, col + 1));
                let val = ((l + ctr + r) * 2 - self.m(row, col - 2) - self.m(row, col + 2)) >> 2;
                let (tr, tc) = (row - top, col - left);
                t.green[gi(0, tr, tc)] = ulim(val, l, r) as u16;
                let (u, d) = (self.m(row - 1, col), self.m(row + 1, col));
                let val = ((u + ctr + d) * 2 - self.m(row - 2, col) - self.m(row + 2, col)) >> 2;
                t.green[gi(1, tr, tc)] = ulim(val, u, d) as u16;
                col += 2;
            }
        }
    }

    /// ahd_interpolate_r_and_b_in_rgb_and_convert_to_cielab, for both directions.
    fn r_and_b(&self, top: usize, left: usize, t: &mut Tile) {
        let rowlimit = (top + TS - 1).min(self.height - 3);
        let collimit = (left + TS - 1).min(self.width - 3);
        for row in top + 1..rowlimit {
            #[allow(unused_mut)]
            let mut start = left + 1;
            #[cfg(target_arch = "aarch64")]
            if self.simd {
                // SAFETY: NEON is always present on AArch64.
                let mut run = |c| unsafe {
                    if self.fc(row, c) == 1 {
                        self.rb_row::<0>(row, row - top, left, c, collimit, t)
                    } else {
                        self.rb_row::<1>(row, row - top, left, c, collimit, t)
                    }
                };
                let first = start;
                start = run(first);
                if start > first && start < collimit {
                    start = run(collimit - 16); // one block overlapping the last
                }
            }
            for d in 0..2 {
                for col in start..collimit {
                    let (tr, tc) = (row - top, col - left);
                    // Green estimates from the green step, `dr` rows and `dc` columns away.
                    let i = gi(d, tr, tc) as isize;
                    let g =
                        |dr: isize, dc: isize| t.green[(i + dr * GS as isize + dc) as usize] as i32;
                    let own = self.fc(row, col);
                    let mut px = [0u16; 3];
                    if own == 1 {
                        // Green pixel: the colour beside it (t1) and the colour above and below (c).
                        let c = self.fc(row + 1, col);
                        let t1 = 2 - c;
                        let ctr = self.m(row, col);
                        let v = ctr
                            + ((self.m(row, col - 1) + self.m(row, col + 1) - g(0, -1) - g(0, 1))
                                >> 1);
                        px[t1] = clip(v) as u16;
                        let v = ctr
                            + ((self.m(row - 1, col) + self.m(row + 1, col) - g(-1, 0) - g(1, 0))
                                >> 1);
                        px[c] = clip(v) as u16;
                        px[1] = ctr as u16;
                    } else {
                        // Red or blue pixel: the other one, from the four diagonal neighbours.
                        let c = 2 - own;
                        let v = g(0, 0)
                            + ((self.m(row - 1, col - 1)
                                + self.m(row - 1, col + 1)
                                + self.m(row + 1, col - 1)
                                + self.m(row + 1, col + 1)
                                - g(-1, -1)
                                - g(-1, 1)
                                - g(1, -1)
                                - g(1, 1)
                                + 1)
                                >> 2);
                        px[c] = clip(v) as u16;
                        px[own] = self.m(row, col) as u16;
                        px[1] = g(0, 0) as u16;
                    }
                    let lab = cielab(px, self.cbrt, self.xyz_cam);
                    for k in 0..3 {
                        t.rgb[ri(d, k, tr, tc)] = px[k];
                        t.lab[ri(d, k, tr, tc)] = lab[k];
                    }
                }
            }
        }
    }

    /// ahd_interpolate_build_homogeneity_map.
    fn homogeneity(&self, top: usize, left: usize, t: &mut Tile) {
        // LibRaw clears the map first. Combine reads only entries this writes (rows top + 2 ..
        // rowlimit - 1, columns left + 2 .. collimit - 1), so the clear changes nothing it reads.
        let rowlimit = (top + TS - 2).min(self.height - 4);
        let collimit = (left + TS - 2).min(self.width - 4);
        let dir: [isize; 4] = [-1, 1, -(RS as isize), RS as isize];
        for row in top + 2..rowlimit {
            #[allow(unused_mut)]
            let mut start = left + 2;
            #[cfg(target_arch = "aarch64")]
            if self.simd {
                let (first, limit) = (start - left, collimit - left);
                // SAFETY: NEON is always present on AArch64.
                let mut run =
                    |c| unsafe { neon::homo_row(&t.lab, &mut t.homo, row - top, c, limit) };
                let mut tc = run(first);
                if tc > first && tc < limit {
                    tc = run(limit - 8); // one block overlapping the last
                }
                start = left + tc;
            }
            for col in start..collimit {
                let (tr, tc) = (row - top, col - left);
                let mut ldiff = [[0u32; 4]; 2];
                let mut abdiff = [[0u32; 4]; 2];
                let lab = |d: usize, off: isize| {
                    [0, 1, 2].map(|k| t.lab[ri(d, k, tr, tc).wrapping_add_signed(off)])
                };
                for d in 0..2 {
                    let lix = lab(d, 0);
                    for k in 0..4 {
                        let adj = lab(d, dir[k]);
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
                    t.homo[gi(d, tr, tc)] = (0..4)
                        .filter(|&k| ldiff[d][k] <= leps && abdiff[d][k] <= abeps)
                        .count() as u8;
                }
            }
        }
    }

    /// border_interpolate(BORDER): in the outer pixels, which no tile writes, each missing colour
    /// is the mean of its samples in the 3x3 neighbourhood.
    fn border(&self, out: &mut [[u16; 3]]) {
        let (w, h) = (self.width, self.height);
        for row in 0..h {
            let mut col = 0;
            while col < w {
                if col == BORDER && (BORDER..h - BORDER).contains(&row) {
                    col = w - BORDER;
                }
                let (mut sum, mut n) = ([0u32; 3], [0u32; 3]);
                for y in row.saturating_sub(1)..(row + 2).min(h) {
                    for x in col.saturating_sub(1)..(col + 2).min(w) {
                        let f = self.fc(y, x);
                        sum[f] += self.m(y, x) as u32;
                        n[f] += 1;
                    }
                }
                let own = self.fc(row, col);
                out[row * w + col] = [0, 1, 2].map(|c| {
                    if c == own {
                        self.m(row, col) as u16
                    } else {
                        sum[c].checked_div(n[c]).unwrap_or(0) as u16
                    }
                });
                col += 1;
            }
        }
    }

    /// ahd_interpolate_combine_homogeneous_pixels. `out` holds image rows from `out_row0`.
    fn combine(&self, top: usize, left: usize, t: &Tile, out: &mut [[u16; 3]], out_row0: usize) {
        let rowlimit = (top + TS - 3).min(self.height - 5);
        let collimit = (left + TS - 3).min(self.width - 5);
        for row in top + 3..rowlimit {
            let tr = row - top;
            #[allow(unused_mut)]
            let mut start = left + 3;
            #[cfg(target_arch = "aarch64")]
            if self.simd {
                let o = (row - out_row0) * self.width + left;
                let (first, limit) = (start - left, collimit - left);
                // SAFETY: NEON is always present on AArch64.
                let mut run =
                    |c| unsafe { neon::combine_row(&t.rgb, &t.homo, tr, c, limit, &mut out[o..]) };
                let mut tc = run(first);
                if tc > first && tc < limit {
                    tc = run(limit - 8); // one block overlapping the last
                }
                start = left + tc;
            }
            for col in start..collimit {
                let tc = col - left;
                let mut hm = [0i32; 2];
                for (d, h) in hm.iter_mut().enumerate() {
                    for r in tr - 1..=tr + 1 {
                        for c in tc - 1..=tc + 1 {
                            *h += t.homo[gi(d, r, c)] as i32;
                        }
                    }
                }
                let (a, b) = (
                    [0, 1, 2].map(|k| t.rgb[ri(0, k, tr, tc)]),
                    [0, 1, 2].map(|k| t.rgb[ri(1, k, tr, tc)]),
                );
                out[(row - out_row0) * self.width + col] = match hm[0].cmp(&hm[1]) {
                    Ordering::Greater => a,
                    Ordering::Less => b,
                    Ordering::Equal => [0, 1, 2].map(|c| ((a[c] as i32 + b[c] as i32) >> 1) as u16),
                };
            }
        }
    }
}

/// The smallest side this handles; LibRaw's border fill and tiles overlap oddly below it.
pub const MIN_SIDE: usize = 16;

/// AHD demosaic of a `width` pixel wide Bayer `mosaic` into `out`. `pattern[row & 1][col & 1]`
/// is each pixel's colour: 0 (R), 1 (G), 2 (B) or 3 (second G). `rgb_cam` is LibRaw's camera
/// matrix (`setup::rgb_cam`).
///
/// # Panics
/// If the sizes do not match, a side is below `MIN_SIDE`, or `pattern` is not standard Bayer
/// with a second green (`cell_filters`).
pub fn demosaic(
    mosaic: &[u16],
    width: usize,
    pattern: [[u8; 2]; 2],
    rgb_cam: &[[f32; 3]; 3],
    out: &mut [[u16; 3]],
) {
    run(mosaic, width, pattern, rgb_cam, out, true)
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

fn run(
    mosaic: &[u16],
    width: usize,
    pattern: [[u8; 2]; 2],
    rgb_cam: &[[f32; 3]; 3],
    out: &mut [[u16; 3]],
    simd: bool,
) {
    let filters = cell_filters(pattern).expect("a standard Bayer pattern");
    let height = mosaic.len() / width;
    assert!(width >= MIN_SIDE && height >= MIN_SIDE);
    assert!(mosaic.len() == width * height && out.len() == mosaic.len());

    let ctx = Ctx {
        mosaic,
        width,
        height,
        filters,
        cbrt: setup::cbrt_table(),
        xyz_cam: &setup::xyz_cam(rgb_cam),
        simd,
    };
    ctx.border(out);

    // Band k is the tiles at `top = 2 + STEP * k`, which write rows top + 3 .. top + TS - 3.
    let (_, rows) = out.split_at_mut(BORDER * width);
    rows.par_chunks_mut(STEP * width)
        .enumerate()
        .for_each(|(k, out)| {
            let top = 2 + STEP * k;
            if top >= height - BORDER {
                return;
            }
            let mut t = Tile::new();
            let mut left = 2;
            while left < width - BORDER {
                ctx.green(top, left, &mut t);
                ctx.r_and_b(top, left, &mut t);
                ctx.homogeneity(top, left, &mut t);
                ctx.combine(top, left, &t, out, top + 3);
                left += STEP;
            }
        });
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
                    (s >> 48) as u16
                } else if (c / 9 + r / 11) % 5 == 0 {
                    65535
                } else {
                    ((r * 37 + c * 91) % 30000) as u16 + (s >> 58) as u16
                }
            })
            .collect()
    }

    fn demosaiced(mosaic: &[u16], w: usize, pattern: [[u8; 2]; 2], simd: bool) -> Vec<[u16; 3]> {
        let mut out = vec![[0; 3]; mosaic.len()];
        super::run(mosaic, w, pattern, &RGB_CAM, &mut out, simd);
        out
    }

    /// Bands share no data, so the result cannot depend on how many threads run them or in what
    /// order (LibRaw's own OpenMP AHD can: its tiles read rows a neighbouring band is writing).
    #[test]
    fn same_result_on_one_thread_and_many() {
        let (w, h) = (1500, 1300); // several bands of several tiles
        let mosaic = input(w, h, true);
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| demosaiced(&mosaic, w, LAYOUTS[2], true))
        };
        let one = run(1);
        for _ in 0..3 {
            assert!(run(8) == one);
        }
    }

    /// The NEON code against the scalar code, which other architectures run: all four layouts,
    /// and widths that leave every remainder after the blocks and tiles.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_matches_scalar() {
        for pattern in LAYOUTS {
            for w in (MIN_SIDE..52).chain(TS - 4..TS + 24).chain([STEP * 2 + 11]) {
                for noise in [true, false] {
                    let h = MIN_SIDE + w % 37 + if w % 3 == 0 { TS } else { 0 };
                    let mosaic = input(w, h, noise);
                    let [a, b] = [true, false].map(|simd| demosaiced(&mosaic, w, pattern, simd));
                    assert!(a == b, "{pattern:?} {w}x{h} noise {noise}");
                }
            }
        }
    }

    #[test]
    fn ulim_matches_libraw() {
        // ULIM(x, y, z) = y < z ? LIM(x, y, z) : LIM(x, z, y), LIM(x, lo, hi) = MAX(lo, MIN(x, hi)).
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
