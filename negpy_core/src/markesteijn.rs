//! Port of LibRaw 0.22.1's 3-pass Markesteijn demosaic for X-Trans sensors
//! (`src/demosaic/xtrans_demosaic.cpp`), with `ahd::Metric` in place of `cielab`.
//!
//! LibRaw demosaics in place, so a tile reads pixels its neighbours may have changed, and the
//! rows where tiles meet depend on the thread order. Here tiles read immutable input and write
//! disjoint pixels. Where one LibRaw tile covers the image, `Cielab` gives LibRaw's values.
//!
//! A tile row is stored as six segments, one per column modulo 6. Every pixel of a segment has
//! the same colour and neighbour offsets, so each step is a loop over whole segments.
//!
//! Frank Markesteijn's algorithm. LibRaw is copyright LibRaw LLC and licensed LGPL-2.1 or
//! CDDL-1.0.

use std::ops::Range;

use multiversion::multiversion;
use rayon::prelude::*;

use crate::ahd::mosaic::{Window, gains, scale_one};
use crate::ahd::{Cielab, LogCode, Metric, Sample};

/// The X-Trans cell as colours (0 R, 1 G, 2 B) from the first photosite.
pub type Pattern = [[u8; 6]; 6];

/// The outer pixels filled from their 3x3 neighbourhood.
const BORDER: usize = 8;
/// Directions: 4 from the first pass, 4 from the last.
const DIRS: usize = 8;
const PASSES: usize = 3;
/// Below this the tiles and the border overlap.
pub const MIN_SIDE: usize = 32;

/// Pixels at each tile edge that the tile does not output: wide enough that the tile side does
/// not change the output.
const MARGIN: usize = 16;
/// The tile side, a multiple of 6.
const SIDE: usize = 264;
/// How far outside the tile the first step reads the mosaic.
const REACH: usize = 3;

/// (row, column) offsets of the eight green neighbours of a red or blue pixel, or of the red and
/// blue neighbours of a green one, by row and column modulo 3.
type Hex = [[[(isize, isize); 8]; 3]; 3];

/// What the CFA gives: the solitary green of each 3x3 block and the neighbour offsets.
struct Layout {
    pattern: Pattern,
    /// Row and column, modulo 3, of the green pixels with no green beside them.
    solitary: (usize, usize),
    hex: Hex,
}

impl Layout {
    #[inline(always)]
    fn color(&self, row: usize, col: usize) -> usize {
        self.pattern[row % 6][col % 6] as usize
    }

    /// None if `pattern` is no X-Trans cell.
    fn new(pattern: Pattern) -> Option<Self> {
        const ORTH: [isize; 12] = [1, 0, 0, 1, -1, 0, 0, -1, 1, 0, 0, 1];
        const PATT: [[isize; 16]; 2] = [
            [0, 1, 0, -1, 2, 0, -1, 0, 1, 1, 1, -1, 0, 0, 0, 0],
            [0, 1, 0, -2, 1, 0, -2, 0, 1, 1, -2, -2, 1, -1, -1, 1],
        ];
        let mut count = [0; 3];
        for &c in pattern.as_flattened() {
            *count.get_mut(c as usize)? += 1;
        }
        if count != [8, 20, 8] {
            return None;
        }
        let color =
            |r: isize, c: isize| pattern[r.rem_euclid(6) as usize][c.rem_euclid(6) as usize];
        let mut hex = [[[None; 8]; 3]; 3];
        let mut solitary = None;
        for row in 0..3 {
            for col in 0..3 {
                let g = (color(row, col) == 1) as usize;
                let mut ng = 0;
                for d in (0..10).step_by(2) {
                    if color(row + ORTH[d], col + ORTH[d + 2]) == 1 {
                        ng = 0;
                    } else {
                        ng += 1;
                    }
                    if ng == 4 {
                        solitary = Some((row as usize, col as usize));
                    }
                    if ng == g + 1 {
                        for c in 0..8 {
                            let (p, q) = (PATT[g][c * 2], PATT[g][c * 2 + 1]);
                            let v = ORTH[d] * p + ORTH[d + 1] * q;
                            let h = ORTH[d + 2] * p + ORTH[d + 3] * q;
                            hex[row as usize][col as usize][c ^ ((g * 2) & d)] = Some((v, h));
                        }
                    }
                }
            }
        }
        let solitary = solitary?;
        let mut found = [[[(0, 0); 8]; 3]; 3];
        for (to, from) in found
            .as_flattened_mut()
            .as_flattened_mut()
            .iter_mut()
            .zip(hex.as_flattened().as_flattened())
        {
            *to = (*from)?;
        }
        // Beside a solitary green are red and blue pixels only, in every one of the four blocks.
        let (sr, sc) = solitary;
        for row in (sr..6).step_by(3) {
            for col in (sc..6).step_by(3) {
                if pattern[row][col] != 1 || pattern[row][(col + 1) % 6] == 1 {
                    return None;
                }
            }
        }
        Some(Layout {
            pattern,
            solitary,
            hex: found,
        })
    }
}

/// True for an X-Trans cell this can demosaic.
pub fn is_xtrans(pattern: Pattern) -> bool {
    Layout::new(pattern).is_some()
}

/// Planes whose rows are six segments of `seg` pixels, one per column modulo 6.
#[derive(Clone, Copy)]
struct Grid {
    seg: usize,
}

impl Grid {
    #[inline(always)]
    fn at(self, row: usize, col: usize) -> usize {
        (row * 6 + col % 6) * self.seg + col / 6
    }

    /// The pixels `(dr, dc)` away from the `len` pixels at `row` and `col`, `col + 6`, ...
    #[inline(always)]
    fn near(
        self,
        (row, col): (usize, usize),
        (dr, dc): (isize, isize),
        len: usize,
    ) -> Range<usize> {
        let i = self.at(row.wrapping_add_signed(dr), col.wrapping_add_signed(dc));
        i..i + len
    }
}

/// The first column and the length of each run of columns with one phase in `cols`.
fn runs(cols: Range<usize>) -> impl Iterator<Item = (usize, usize)> {
    let end = cols.end;
    (cols.start..end.min(cols.start + 6)).map(move |c| (c, (end - c).div_ceil(6)))
}

/// A tile's planes, each `side * side`.
struct Tile {
    /// The mosaic's codes, with `REACH` rows and 6 columns more at each side.
    mosaic: Vec<u16>,
    /// `DIRS` images of 3 planes.
    rgb: Vec<u16>,
    /// Range of the green neighbours of each red or blue pixel.
    low: Vec<u16>,
    high: Vec<u16>,
    lab: [Vec<i16>; 3],
    drv: Vec<f32>,
    homo: Vec<u8>,
    /// One row of each.
    limit: Vec<f32>,
    columns: Vec<u8>,
    sums: [Vec<u8>; DIRS],
    mean: [Vec<u16>; 3],
    /// Segments on their way to a plane that the same step reads.
    out: [Vec<u16>; 2],
}

impl Tile {
    fn new(side: usize) -> Self {
        let n = side * side;
        Tile {
            mosaic: vec![0; (side + 2 * REACH) * (side + 12)],
            rgb: vec![0; DIRS * 3 * n],
            low: vec![0; n],
            high: vec![0; n],
            lab: [const { Vec::new() }; 3].map(|_: Vec<i16>| vec![0; n]),
            drv: vec![0.0; DIRS * n],
            homo: vec![0; DIRS * n],
            limit: vec![0.0; side],
            columns: vec![0; side],
            mean: [const { Vec::new() }; 3].map(|_: Vec<u16>| vec![0; side]),
            out: [const { Vec::new() }; 2].map(|_: Vec<u16>| vec![0; side / 6]),
            sums: [const { Vec::new() }; DIRS].map(|_: Vec<u8>| vec![0; side]),
        }
    }
}

/// The balanced samples of a photosite's own channel.
#[derive(Clone, Copy)]
pub enum Source<'a> {
    /// An image of which only each photosite's own channel is read.
    Linear(&'a [[u16; 3]]),
    /// Sensor values with the black level, white balance multipliers and white level above black
    /// of LibRaw's scale_colors().
    Sensor {
        sensor: &'a [u16],
        window: Window,
        black: [u16; 4],
        multipliers: [f32; 4],
        maximum: u32,
    },
}

struct Ctx<'a, M: Metric> {
    /// The balanced samples, `width` per row.
    mosaic: &'a [u16],
    width: usize,
    height: usize,
    layout: Layout,
    side: usize,
    grid: Grid,
    metric: M,
}

#[inline(always)]
fn clip(v: i32) -> u16 {
    v.clamp(0, 65535) as u16
}

/// LibRaw's LIM(v, low, high), for low <= high.
#[inline(always)]
fn lim(v: i32, low: u16, high: u16) -> u16 {
    v.min(high as i32).max(low as i32) as u16
}

/// The range of six neighbours.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn range(low: &mut [u16], high: &mut [u16], near: [&[u16]; 6]) {
    let n = low.len();
    let (high, near) = (&mut high[..n], near.map(|s| &s[..n]));
    for i in 0..n {
        let v = near.map(|s| s[i]);
        low[i] = v[0].min(v[1]).min(v[2]).min(v[3]).min(v[4]).min(v[5]);
        high[i] = v[0].max(v[1]).max(v[2]).max(v[3]).max(v[4]).max(v[5]);
    }
}

/// The sum of `near` by weight, over 256, within the range.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn estimate(out: &mut [u16], near: [&[u16]; 5], weights: [i32; 5], low: &[u16], high: &[u16]) {
    let n = out.len();
    let (low, high, near) = (&low[..n], &high[..n], near.map(|s| &s[..n]));
    for i in 0..n {
        let mut sum = 0;
        for k in 0..5 {
            sum += weights[k] * near[k][i] as i32;
        }
        out[i] = lim(sum >> 8, low[i], high[i]);
    }
}

/// Green from a near and a far neighbour, as (green, own colour) each, and the own sample.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn regreen(
    out: &mut [u16],
    far: [&[u16]; 2],
    near: [&[u16]; 2],
    own: &[u16],
    low: &[u16],
    high: &[u16],
) {
    let n = out.len();
    let (low, high, own) = (&low[..n], &high[..n], &own[..n]);
    let (far, near) = (far.map(|s| &s[..n]), near.map(|s| &s[..n]));
    for i in 0..n {
        let v = far[0][i] as i32 + 2 * near[0][i] as i32 - far[1][i] as i32 - 2 * near[1][i] as i32
            + 3 * own[i] as i32;
        out[i] = lim(v / 3, low[i], high[i]);
    }
}

/// A line through a pixel: green and the colour there, at both sides.
#[derive(Clone, Copy)]
struct Line<'a> {
    green: [&'a [u16]; 2],
    color: [&'a [u16]; 2],
}

impl Line<'_> {
    #[inline(always)]
    fn cut(self, n: usize) -> Self {
        Line {
            green: self.green.map(|s| &s[..n]),
            color: self.color.map(|s| &s[..n]),
        }
    }

    /// Twice the colour at the middle, and how far the line is from smooth.
    #[inline(always)]
    fn fit(&self, i: usize, green: u16) -> (i32, f32) {
        let ([gp, gq], [p, q]) = (
            self.green.map(|s| s[i] as i32),
            self.color.map(|s| s[i] as i32),
        );
        let g = 2 * green as i32 - gp - gq;
        let e = (gp - gq - p + q) as f32;
        (g + p + q, e * e + g as f32 * g as f32)
    }

    /// The change of green along the line.
    #[inline(always)]
    fn rough(&self, i: usize, green: u16) -> i32 {
        let [p, q] = self.green.map(|s| s[i] as i32);
        (green as i32 - p).abs() + (green as i32 - q).abs()
    }
}

/// A colour from the line through its samples.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn along(out: &mut [u16], green: &[u16], line: Line) {
    let n = out.len();
    let (green, line) = (&green[..n], line.cut(n));
    for i in 0..n {
        out[i] = clip(line.fit(i, green[i]).0 / 2);
    }
}

/// Both colours from the smoother of two directions, each a line per colour.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn smoother(out: [&mut [u16]; 2], green: &[u16], across: [Line; 2], down: [Line; 2]) {
    let [a, b] = out;
    let n = a.len();
    let (b, green) = (&mut b[..n], &green[..n]);
    let (across, down) = (across.map(|l| l.cut(n)), down.map(|l| l.cut(n)));
    for i in 0..n {
        let g = green[i];
        let ((x0, dx0), (x1, dx1)) = (across[0].fit(i, g), across[1].fit(i, g));
        let ((y1, dy1), (y0, dy0)) = (down[1].fit(i, g), down[0].fit(i, g));
        let keep = dx0 + dx1 < dy1 + dy0;
        a[i] = clip(if keep { x0 } else { y0 } / 2);
        b[i] = clip(if keep { x1 } else { y1 } / 2);
    }
}

/// `along` the near line, or the far one where green changes less than half as much there.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn along_smoother(out: &mut [u16], green: &[u16], near: Line, far: Line) {
    let n = out.len();
    let (green, near, far) = (&green[..n], near.cut(n), far.cut(n));
    for i in 0..n {
        let g = green[i];
        let (a, b) = (near.fit(i, g).0, far.fit(i, g).0);
        let keep = near.rough(i, g) < 2 * far.rough(i, g);
        out[i] = clip(if keep { a } else { b } / 2);
    }
}

/// A colour from two neighbours, the first counted `W` times.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn between<const W: i32>(out: &mut [u16], green: &[u16], line: Line) {
    let n = out.len();
    let (green, line) = (&green[..n], line.cut(n));
    for i in 0..n {
        let ([gp, gq], [p, q]) = (
            line.green.map(|s| s[i] as i32),
            line.color.map(|s| s[i] as i32),
        );
        let g = (W + 1) * green[i] as i32 - W * gp - gq;
        out[i] = clip((g + W * p + q) / (W + 1));
    }
}

#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn triples<M: Metric>(metric: &M, rgb: [&[u16]; 3], lab: [&mut [i16]; 3]) {
    let [l, a, b] = lab;
    let n = l.len();
    let (a, b, rgb) = (&mut a[..n], &mut b[..n], rgb.map(|s| &s[..n]));
    for i in 0..n {
        [l[i], a[i], b[i]] = metric.triple(rgb.map(|s| s[i]));
    }
}

/// The roughness between each pixel and its neighbours at two sides, per plane of the triple.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn derivative<M: Metric>(metric: &M, out: &mut [f32], lab: [[&[i16]; 3]; 3]) {
    let n = out.len();
    let lab = lab.map(|p| p.map(|s| &s[..n]));
    for i in 0..n {
        out[i] =
            metric.roughness(lab.map(|[mid, p, q]| 2 * mid[i] as i32 - p[i] as i32 - q[i] as i32));
    }
}

#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn lower(limit: &mut [f32], v: &[f32]) {
    for (m, &v) in limit.iter_mut().zip(v) {
        *m = if *m > v { v } else { *m };
    }
}

/// How many of the 3x3 neighbours are within the limit.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn smooth(out: &mut [u8], near: [&[f32]; 9], limit: &[f32]) {
    let n = out.len();
    let (limit, near) = (&limit[..n], near.map(|s| &s[..n]));
    for i in 0..n {
        let mut count = 0i32;
        for s in near {
            count += (s[i] <= limit[i]) as i32;
        }
        out[i] = count as u8;
    }
}

#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn sum5(out: &mut [u8], v: [&[u8]; 5]) {
    let n = out.len();
    let v = v.map(|s| &s[..n]);
    for i in 0..n {
        out[i] = v[0][i] + v[1][i] + v[2][i] + v[3][i] + v[4][i];
    }
}

/// Clears the weaker of each direction's first and last pass, then every direction more than an
/// eighth below the best. What is left is 255.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn choose(sums: &mut [Vec<u8>; DIRS], n: usize) {
    let [a, b, c, d, e, f, g, h] = sums.each_mut().map(|s| s[..n].iter_mut());
    let halves = a.zip(b).zip(c.zip(d)).zip(e.zip(f).zip(g.zip(h)));
    for (((a, b), (c, d)), ((e, f), (g, h))) in halves {
        let sums = [a, b, c, d, e, f, g, h];
        let v = sums.each_ref().map(|s| **s);
        let kept: [u8; DIRS] = std::array::from_fn(|d| if v[d] < v[d ^ 4] { 0 } else { v[d] });
        let max = kept.iter().fold(0, |m: u8, &v| m.max(v));
        let least = max - (max >> 3);
        for (s, v) in sums.into_iter().zip(kept) {
            *s = if v >= least { 255 } else { 0 };
        }
    }
}

/// The mean of the chosen directions.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn mean(out: &mut [u16], rgb: [&[u16]; DIRS], chosen: [&[u8]; DIRS]) {
    let n = out.len();
    let (rgb, chosen) = (rgb.map(|s| &s[..n]), chosen.map(|s| &s[..n]));
    for i in 0..n {
        let (mut sum, mut count) = (0i32, 0i32);
        for d in 0..DIRS {
            let one = (chosen[d][i] & 1) as i32;
            sum += rgb[d][i] as i32 * one;
            count += one;
        }
        // At most 8 of 16 bits: the quotient is exact enough to truncate, and 2^23 puts it in
        // the low bits.
        let v = (sum as f32 / count as f32).trunc();
        out[i] = (v + 8_388_608.0).to_bits() as u16;
    }
}

impl<M: Metric> Ctx<'_, M> {
    /// Interpolates the tile at (`top`, `left`) and passes each output pixel's code to `out`, for
    /// `rows` and `cols` of the image.
    fn tile(
        &self,
        (top, left): (usize, usize),
        rows: Range<usize>,
        cols: Range<usize>,
        t: &mut Tile,
        out: impl FnMut(usize, usize, [u16; 3]),
    ) {
        // Tile rows and columns in use.
        let size = (
            self.side.min(self.height - 3 - top),
            self.side.min(self.width - 3 - left),
        );
        let origin = (top, left);
        self.first_green(origin, size, t);
        let n = self.side * self.side;
        for pass in 0..PASSES {
            let base = if pass == 0 { 0 } else { 4 };
            if pass == 1 {
                t.rgb.copy_within(0..4 * 3 * n, 4 * 3 * n);
            }
            if pass > 0 {
                self.green_again(origin, size, base, t);
            }
            self.at_solitary_green(origin, size, base, t);
            self.red_at_blue(origin, size, base, t);
            self.at_green_blocks(origin, size, base, t);
        }
        self.homogeneity(size, t);
        self.combine(origin, rows, cols, t, out);
    }

    /// The colour, the offsets and whether the row holds solitary greens, where the directions
    /// swap, at a tile pixel.
    #[inline(always)]
    fn site(
        &self,
        origin: (usize, usize),
        r: usize,
        c: usize,
    ) -> (usize, &[(isize, isize); 8], usize) {
        let (row, col) = (origin.0 + r, origin.1 + c);
        (
            self.layout.color(row, col),
            &self.layout.hex[row % 3][col % 3],
            (row % 3 == self.layout.solitary.0) as usize,
        )
    }

    /// Copies the mosaic to the four directions and interpolates green in each.
    fn first_green(&self, origin: (usize, usize), (nr, nc): (usize, usize), t: &mut Tile) {
        let (grid, n) = (self.grid, self.side * self.side);
        let wide = Grid { seg: grid.seg + 2 };
        // The pixels at the edge of the image use colours that no step fills in there.
        t.rgb[..4 * 3 * n].fill(0);
        for r in 0..nr + 2 * REACH {
            let from = (origin.0 - REACH + r) * self.width + origin.1 - REACH;
            for (i, &v) in self.mosaic[from..][..nc + 2 * REACH].iter().enumerate() {
                t.mosaic[wide.at(r, i + 6 - REACH)] = self.metric.encode(v);
            }
        }
        for r in 0..nr {
            for (c, len) in runs(0..nc) {
                let (f, hex, flip) = self.site(origin, r, c);
                let m = |k: isize, (v, h): (isize, isize)| {
                    &t.mosaic[wide.near((r + REACH, c + 6), (k * v, k * h), len)]
                };
                let at = grid.near((r, c), (0, 0), len);
                let own = m(0, (0, 0));
                for d in 0..4 {
                    t.rgb[(d * 3 + f) * n..][at.clone()].copy_from_slice(own);
                }
                if f == 1 {
                    continue;
                }
                let (low, high) = (&mut t.low[at.clone()], &mut t.high[at.clone()]);
                range(low, high, std::array::from_fn(|k| m(1, hex[k])));
                let diagonal = |h| [m(1, h), m(-2, h), own, m(3, h), m(-3, h)];
                let lines = [
                    (
                        [m(1, hex[1]), m(1, hex[0]), m(2, hex[1]), m(2, hex[0]), own],
                        [174, 174, -46, -46, 0],
                    ),
                    (
                        [m(1, hex[3]), m(1, hex[2]), own, m(-1, hex[2]), own],
                        [223, 33, 92, -92, 0],
                    ),
                    (diagonal(hex[4]), [164, 92, 66, -33, -33]),
                    (diagonal(hex[5]), [164, 92, 66, -33, -33]),
                ];
                for (d, (near, weights)) in lines.into_iter().enumerate() {
                    let out = &mut t.rgb[((d ^ flip) * 3 + 1) * n..][at.clone()];
                    estimate(out, near, weights, low, high);
                }
            }
        }
    }

    /// Recalculates green from the interpolated values of closer pixels.
    fn green_again(
        &self,
        origin: (usize, usize),
        (nr, nc): (usize, usize),
        base: usize,
        t: &mut Tile,
    ) {
        let (grid, n) = (self.grid, self.side * self.side);
        for r in 2..nr - 2 {
            for (c, len) in runs(2..nc - 2) {
                let (f, hex, flip) = self.site(origin, r, c);
                if f == 1 {
                    continue;
                }
                let at = grid.near((r, c), (0, 0), len);
                for (d, &(v, h)) in hex[3..6].iter().enumerate() {
                    let img = &mut t.rgb[(base + ((d + 1) ^ flip)) * 3 * n..][..3 * n];
                    let near = |k: isize| {
                        let i = grid.near((r, c), (k * v, k * h), len);
                        [1, f].map(|p| &img[p * n..][i.clone()])
                    };
                    let out = &mut t.out[0][..len];
                    let own = &img[f * n..][at.clone()];
                    regreen(
                        out,
                        near(-2),
                        near(1),
                        own,
                        &t.low[at.clone()],
                        &t.high[at.clone()],
                    );
                    img[n..][at.clone()].copy_from_slice(out);
                }
            }
        }
    }

    /// The line from a tile pixel to the offsets `p` and `q` in one direction's image.
    #[inline(always)]
    fn line<'a>(
        &self,
        img: &'a [u16],
        color: usize,
        site: (usize, usize),
        [p, q]: [(isize, isize); 2],
        len: usize,
    ) -> Line<'a> {
        let n = self.side * self.side;
        let ends = [p, q].map(|o| self.grid.near(site, o, len));
        Line {
            green: ends.clone().map(|i| &img[n..][i]),
            color: ends.map(|i| &img[color * n..][i]),
        }
    }

    /// Red and blue at the solitary green pixels.
    fn at_solitary_green(
        &self,
        origin: (usize, usize),
        (nr, nc): (usize, usize),
        base: usize,
        t: &mut Tile,
    ) {
        let (grid, n) = (self.grid, self.side * self.side);
        let (sr, sc) = self.layout.solitary;
        for r in (2..nr - 2).filter(|r| (origin.0 + r) % 3 == sr) {
            for (c, len) in runs(2..nc - 2).filter(|(c, _)| (origin.1 + c) % 3 == sc) {
                // Red and blue swap places between the row and the column.
                let near = self.layout.color(origin.0 + r, origin.1 + c + 1);
                let far = 2 - near;
                let at = grid.near((r, c), (0, 0), len);
                let [first, second] = &mut t.out;
                let (first, second) = (&mut first[..len], &mut second[..len]);
                for d in 0..4 {
                    let img = &mut t.rgb[(base + d) * 3 * n..][..3 * n];
                    // The two lines of an axis, for `near` and then `far`.
                    let across = [(near, 1), (far, 2)]
                        .map(|(f, s)| self.line(img, f, (r, c), [(0, s), (0, -s)], len));
                    let down = [(near, 2), (far, 1)]
                        .map(|(f, s)| self.line(img, f, (r, c), [(s, 0), (-s, 0)], len));
                    let green = &img[n..][at.clone()];
                    if d < 2 {
                        let [a, b] = if d == 0 { across } else { down };
                        along(first, green, a);
                        along(second, green, b);
                    } else {
                        smoother([&mut *first, &mut *second], green, across, down);
                    }
                    img[near * n..][at.clone()].copy_from_slice(first);
                    img[far * n..][at.clone()].copy_from_slice(second);
                }
            }
        }
    }

    /// Red at blue pixels and blue at red ones.
    fn red_at_blue(
        &self,
        origin: (usize, usize),
        (nr, nc): (usize, usize),
        base: usize,
        t: &mut Tile,
    ) {
        let (grid, n) = (self.grid, self.side * self.side);
        for r in 3..nr - 3 {
            for (c, len) in runs(3..nc - 3) {
                let (own, _, flip) = self.site(origin, r, c);
                if own == 1 {
                    continue;
                }
                let f = 2 - own;
                let (near, far) = if flip == 1 {
                    ((0, 1), (3, 0))
                } else {
                    ((1, 0), (0, 3))
                };
                let at = grid.near((r, c), (0, 0), len);
                let out = &mut t.out[0][..len];
                for d in 0..4 {
                    let img = &mut t.rgb[(base + d) * 3 * n..][..3 * n];
                    let line =
                        |(v, h): (isize, isize)| self.line(img, f, (r, c), [(v, h), (-v, -h)], len);
                    let green = &img[n..][at.clone()];
                    if d > 1 || (d ^ flip) & 1 == 1 {
                        along(out, green, line(near));
                    } else {
                        along_smoother(out, green, line(near), line(far));
                    }
                    img[f * n..][at.clone()].copy_from_slice(out);
                }
            }
        }
    }

    /// Red and blue in the 2x2 blocks of green.
    fn at_green_blocks(
        &self,
        origin: (usize, usize),
        (nr, nc): (usize, usize),
        base: usize,
        t: &mut Tile,
    ) {
        let (grid, n) = (self.grid, self.side * self.side);
        let (sr, sc) = self.layout.solitary;
        for r in (2..nr - 2).filter(|r| (origin.0 + r) % 3 != sr) {
            for (c, len) in runs(2..nc - 2).filter(|(c, _)| (origin.1 + c) % 3 != sc) {
                let (_, hex, _) = self.site(origin, r, c);
                let at = grid.near((r, c), (0, 0), len);
                let out = &mut t.out[0][..len];
                for d in 0..4 {
                    let img = &mut t.rgb[(base + d) * 3 * n..][..3 * n];
                    let (p, q) = (hex[2 * d], hex[2 * d + 1]);
                    for f in [0, 2] {
                        let line = self.line(img, f, (r, c), [p, q], len);
                        let green = &img[n..][at.clone()];
                        // The nearer neighbour counts twice where the two are not opposite.
                        if (p.0 + q.0, p.1 + q.1) == (0, 0) {
                            between::<1>(out, green, line);
                        } else {
                            between::<2>(out, green, line);
                        }
                        img[f * n..][at.clone()].copy_from_slice(out);
                    }
                }
            }
        }
    }

    /// The second derivative of each direction in the metric, and from it a map of how many of a
    /// pixel's 3x3 neighbours are smooth in that direction.
    fn homogeneity(&self, (nr, nc): (usize, usize), t: &mut Tile) {
        let (grid, side, n) = (self.grid, self.side, self.side * self.side);
        for d in 0..DIRS {
            let img = &t.rgb[d * 3 * n..][..3 * n];
            for r in 2..nr - 2 {
                for (c, len) in runs(2..nc - 2) {
                    let at = grid.near((r, c), (0, 0), len);
                    let rgb = [0, 1, 2].map(|k| &img[k * n..][at.clone()]);
                    triples(
                        &self.metric,
                        rgb,
                        t.lab.each_mut().map(|p| &mut p[at.clone()]),
                    );
                }
            }
            let (v, h) = [(0, 1), (1, 0), (1, 1), (1, -1)][d & 3];
            for r in 3..nr - 3 {
                for (c, len) in runs(3..nc - 3) {
                    let i = [(0, 0), (v, h), (-v, -h)].map(|o| grid.near((r, c), o, len));
                    let lab = t.lab.each_ref().map(|p| i.clone().map(|i| &p[i]));
                    derivative(&self.metric, &mut t.drv[d * n..][i[0].clone()], lab);
                }
            }
        }

        // At the edge of the image, `combine` also counts the pixels this leaves out.
        t.homo.fill(0);
        for r in 4..nr - 4 {
            t.limit.fill(f32::MAX);
            for d in 0..DIRS {
                lower(&mut t.limit, &t.drv[d * n + r * side..][..side]);
            }
            for m in &mut t.limit {
                *m *= 8.0;
            }
            for (c, len) in runs(4..nc - 4) {
                let limit = &t.limit[grid.near((0, c), (0, 0), len)];
                let at = grid.near((r, c), (0, 0), len);
                for d in 0..DIRS {
                    let near = std::array::from_fn(|k| {
                        let o = (k as isize / 3 - 1, k as isize % 3 - 1);
                        &t.drv[d * n..][grid.near((r, c), o, len)]
                    });
                    smooth(&mut t.homo[d * n..][at.clone()], near, limit);
                }
            }
        }
    }

    /// The mean of the most homogeneous directions.
    fn combine(
        &self,
        (top, left): (usize, usize),
        rows: Range<usize>,
        cols: Range<usize>,
        t: &mut Tile,
        mut out: impl FnMut(usize, usize, [u16; 3]),
    ) {
        let (grid, side, n) = (self.grid, self.side, self.side * self.side);
        for row in rows {
            let r = row - top;
            // 5x5 sums, at most 225: over columns, then along the row.
            for d in 0..DIRS {
                let lines = std::array::from_fn(|k| &t.homo[d * n + (r + k - 2) * side..][..side]);
                sum5(&mut t.columns, lines);
                for (c, len) in runs(cols.start - left..cols.end - left) {
                    let near = std::array::from_fn(|k| {
                        &t.columns[grid.near((0, c), (0, k as isize - 2), len)]
                    });
                    let at = grid.near((0, c), (0, 0), len);
                    sum5(&mut t.sums[d][at], near);
                }
            }
            choose(&mut t.sums, side);
            for (k, mean_row) in t.mean.iter_mut().enumerate() {
                let rgb = std::array::from_fn(|d| &t.rgb[(d * 3 + k) * n + r * side..][..side]);
                mean(mean_row, rgb, t.sums.each_ref().map(|s| &s[..]));
            }
            for (c, len) in runs(cols.start - left..cols.end - left) {
                let [red, green, blue] = t
                    .mean
                    .each_ref()
                    .map(|p| &p[grid.near((0, c), (0, 0), len)]);
                for (i, ((&r, &g), &b)) in red.iter().zip(green).zip(blue).enumerate() {
                    out(row, left + c + 6 * i, [r, g, b]);
                }
            }
        }
    }

    /// The mean of each missing colour in the 3x3 neighbourhood. A corner can lack one there: it
    /// takes the neighbourhood one pixel further in, which has all three.
    fn border(&self, row: usize, col: usize) -> [u16; 3] {
        let mean = |row: usize, col: usize| {
            let (mut sum, mut count) = ([0u32; 3], [0u32; 3]);
            for y in row.saturating_sub(1)..(row + 2).min(self.height) {
                for x in col.saturating_sub(1)..(col + 2).min(self.width) {
                    let f = self.layout.color(y, x);
                    sum[f] += self.metric.encode(self.mosaic[y * self.width + x]) as u32;
                    count[f] += 1;
                }
            }
            [0, 1, 2].map(|k| sum[k].checked_div(count[k]).map(|v| v as u16))
        };
        let near = mean(row, col);
        let inner = mean(row.clamp(1, self.height - 2), col.clamp(1, self.width - 2));
        let mut px = [0, 1, 2].map(|k| near[k].or(inner[k]).unwrap_or(0));
        px[self.layout.color(row, col)] = self.metric.encode(self.mosaic[row * self.width + col]);
        px
    }
}

/// Each photosite's balanced sample.
fn balance(source: Source, width: usize, pattern: &Pattern) -> Vec<u16> {
    let color = |row: usize, col: usize| pattern[row % 6][col % 6] as usize;
    match source {
        Source::Linear(linear) => {
            let mut mosaic = vec![0; linear.len()];
            let rows = mosaic.par_chunks_mut(width).zip(linear.par_chunks(width));
            rows.enumerate().for_each(|(row, (out, src))| {
                for (col, (o, px)) in out.iter_mut().zip(src).enumerate() {
                    *o = px[color(row, col)];
                }
            });
            mosaic
        }
        Source::Sensor {
            sensor,
            window: w,
            black,
            multipliers,
            maximum,
        } => {
            let gains = gains(multipliers, maximum);
            let mut mosaic = vec![0; w.width * w.height];
            mosaic
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(row, out)| {
                    let src = &sensor[(w.top + row) * w.stride + w.left..][..width];
                    let colors: [usize; 6] = std::array::from_fn(|col| color(row, col));
                    scale_cells(src, out, colors.map(|c| black[c]), colors.map(|c| gains[c]));
                });
            mosaic
        }
    }
}

/// `scale_one` along a row whose black levels and gains repeat every 6 pixels.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn scale_cells(src: &[u16], out: &mut [u16], black: [u16; 6], gain: [f32; 6]) {
    let ((cells, tail), (out, out_tail)) = (src.as_chunks::<6>(), out.as_chunks_mut::<6>());
    for (o, s) in out.iter_mut().zip(cells) {
        for k in 0..6 {
            o[k] = scale_one(s[k], black[k], gain[k]).1;
        }
    }
    for (k, (o, &s)) in out_tail.iter_mut().zip(tail).enumerate() {
        *o = scale_one(s, black[k], gain[k]).1;
    }
}

/// Demosaics a `width` pixel wide image into `out`. `rgb_cam` selects LibRaw's metric on linear
/// samples; None is NegPy's demosaic, on the log code. Each photosite keeps its value.
///
/// # Panics
/// If the sizes do not match, a side is below `MIN_SIDE` or `pattern` is not X-Trans.
pub fn demosaic<P: Sample>(
    source: Source,
    width: usize,
    pattern: Pattern,
    rgb_cam: Option<&[[f32; 3]; 3]>,
    out: &mut [P],
) {
    let mosaic = balance(source, width, &pattern);
    match rgb_cam {
        Some(m) => run(&mosaic, width, pattern, Cielab::new(m), SIDE, out),
        None => run(&mosaic, width, pattern, LogCode::new(), SIDE, out),
    }
}

fn run<M: Metric, P: Sample>(
    mosaic: &[u16],
    width: usize,
    pattern: Pattern,
    metric: M,
    side: usize,
    out: &mut [P],
) {
    let height = mosaic.len() / width;
    assert!(mosaic.len() == width * height && out.len() == mosaic.len());
    assert!(width >= MIN_SIDE && height >= MIN_SIDE && side.is_multiple_of(6));
    let ctx = Ctx {
        mosaic,
        width,
        height,
        layout: Layout::new(pattern).expect("an X-Trans pattern"),
        side,
        grid: Grid { seg: side / 6 },
        metric,
    };
    let put = |row: usize, col: usize, px: [u16; 3]| -> P {
        let own = ctx.layout.color(row, col);
        ctx.metric.output(px, own, mosaic[row * width + col])
    };

    // (origin, output range) of the tiles along one axis.
    let spans = |length: usize| {
        let mut spans = Vec::new();
        let (mut origin, mut from) = (3, BORDER);
        loop {
            let last = origin + side >= length - 3;
            let to = if last {
                length - BORDER
            } else {
                origin + side - MARGIN
            };
            spans.push((origin, from..to));
            if last {
                return spans;
            }
            from = to;
            origin = to - MARGIN;
        }
    };
    let columns = spans(width);

    // Each tile owns its piece of every output row it covers.
    let mut rows = out.chunks_mut(width).enumerate();
    let mut edges: Vec<(usize, usize, &mut [P])> = Vec::new();
    let mut tiles = Vec::new();
    edges.extend(rows.by_ref().take(BORDER).map(|(r, o)| (r, 0, o)));
    for (top, range) in spans(height) {
        let mut pieces: Vec<Vec<&mut [P]>> = columns.iter().map(|_| Vec::new()).collect();
        for (r, row) in rows.by_ref().take(range.len()) {
            let (head, mut rest) = row.split_at_mut(BORDER);
            edges.push((r, 0, head));
            for ((_, cols), piece) in columns.iter().zip(&mut pieces) {
                let (own, tail) = rest.split_at_mut(cols.len());
                piece.push(own);
                rest = tail;
            }
            edges.push((r, width - BORDER, rest));
        }
        for ((left, cols), piece) in columns.iter().zip(pieces) {
            tiles.push(((top, *left), range.clone(), cols.clone(), piece));
        }
    }
    edges.extend(rows.map(|(r, o)| (r, 0, o)));

    edges.into_par_iter().for_each(|(row, col0, piece)| {
        for (i, o) in piece.iter_mut().enumerate() {
            *o = put(row, col0 + i, ctx.border(row, col0 + i));
        }
    });
    tiles.into_par_iter().for_each_init(
        || Tile::new(side),
        |t, (origin, rows, cols, mut piece)| {
            let (r0, c0) = (rows.start, cols.start);
            ctx.tile(origin, rows, cols, t, |r, c, px| {
                piece[r - r0][c - c0] = put(r, c, px);
            });
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const CELL: Pattern = [
        [1, 1, 0, 1, 1, 2],
        [1, 1, 2, 1, 1, 0],
        [2, 0, 1, 0, 2, 1],
        [1, 1, 2, 1, 1, 0],
        [1, 1, 0, 1, 1, 2],
        [0, 2, 1, 2, 0, 1],
    ];

    fn shifted(dy: usize, dx: usize) -> Pattern {
        std::array::from_fn(|r| std::array::from_fn(|c| CELL[(r + dy) % 6][(c + dx) % 6]))
    }

    fn input(w: usize, h: usize) -> Vec<[u16; 3]> {
        let mut s = (w * 31 + h) as u64 | 1;
        (0..w * h)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let edge = if (i % w / 9 + i / w / 11).is_multiple_of(5) {
                    40000
                } else {
                    2000
                };
                [(edge + (s >> 50)) as u16; 3]
            })
            .collect()
    }

    fn with(linear: &[[u16; 3]], w: usize, p: Pattern, side: usize) -> Vec<[u16; 3]> {
        let mut out = vec![[0; 3]; linear.len()];
        run(
            &balance(Source::Linear(linear), w, &p),
            w,
            p,
            LogCode::new(),
            side,
            &mut out,
        );
        out
    }

    #[test]
    fn every_shift_of_the_cell_is_xtrans() {
        for dy in 0..6 {
            for dx in 0..6 {
                assert!(is_xtrans(shifted(dy, dx)), "{dy} {dx}");
            }
        }
        let mut wrong = CELL;
        wrong[0][0] = 0;
        assert!(!is_xtrans(wrong) && !is_xtrans([[1; 6]; 6]) && !is_xtrans([[7; 6]; 6]));
    }

    #[test]
    fn tiles_and_threads_do_not_change_the_output() {
        let (w, h) = (431, 389);
        let linear = input(w, h);
        for (dy, dx) in [(0, 0), (1, 2), (5, 3)] {
            let p = shifted(dy, dx);
            let whole = with(&linear, w, p, 516);
            assert!(with(&linear, w, p, SIDE) == whole);
            assert!(with(&linear, w, p, 78) == whole);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            assert!(pool.install(|| with(&linear, w, p, SIDE)) == whole);
        }
    }

    #[test]
    fn photosites_keep_their_value_at_every_size() {
        for (w, h) in [(MIN_SIDE, MIN_SIDE), (33, 47), (199, 206), (207, 372)] {
            let linear = input(w, h);
            let p = shifted(w % 6, h % 6);
            for (i, (px, src)) in with(&linear, w, p, SIDE).iter().zip(&linear).enumerate() {
                let own = p[i / w % 6][i % w % 6] as usize;
                assert_eq!(px[own], src[own]);
            }
        }
    }
}
