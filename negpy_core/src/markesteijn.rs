//! Port of LibRaw 0.22.1's 3-pass Markesteijn demosaic for X-Trans sensors
//! (`src/demosaic/xtrans_demosaic.cpp`), with `ahd::Metric` in place of `cielab`.
//!
//! LibRaw demosaics in place, so a tile reads pixels its neighbours may have changed, and the
//! rows where tiles meet depend on the thread order. Here tiles read immutable input and write
//! disjoint pixels. Where one tile covers the image, `Cielab` gives LibRaw's values.
//!
//! Frank Markesteijn's algorithm. LibRaw is copyright LibRaw LLC and licensed LGPL-2.1 or
//! CDDL-1.0.

use rayon::prelude::*;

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

/// Tile side, and the pixels at each tile edge that the tile does not output.
#[derive(Clone, Copy)]
struct Tiling {
    side: usize,
    margin: usize,
}
const LIBRAW_TILING: Tiling = Tiling {
    side: 512,
    margin: 8,
};
/// The margin is wide enough that the tile side does not change the output. The side is no power
/// of two, so that the planes of a tile do not share cache sets.
const TILING: Tiling = Tiling {
    side: 200,
    margin: 16,
};

/// Offsets of the eight green neighbours of a red or blue pixel, or of the red and blue
/// neighbours of a green one, by row and column modulo 3.
type Hex = [[[isize; 8]; 3]; 3];

/// What the CFA gives: the solitary green of each 3x3 block and the neighbour offsets.
struct Layout {
    pattern: Pattern,
    /// Row and column, modulo 3, of the green pixels with no green beside them.
    solitary: (usize, usize),
}

impl Layout {
    #[inline(always)]
    fn color(&self, row: usize, col: usize) -> usize {
        self.pattern[row % 6][col % 6] as usize
    }

    /// The layout and its neighbour offsets as (row, column), or None if `pattern` is no X-Trans cell.
    #[allow(clippy::type_complexity)]
    fn new(pattern: Pattern) -> Option<(Self, [[[(isize, isize); 8]; 3]; 3])> {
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
        Some((Layout { pattern, solitary }, found))
    }
}

/// True for an X-Trans cell this can demosaic.
pub fn is_xtrans(pattern: Pattern) -> bool {
    Layout::new(pattern).is_some()
}

/// A tile's planes, each `side * side`.
struct Tile {
    /// `DIRS` images of 3 planes.
    rgb: Vec<u16>,
    /// Range of the green neighbours of each red or blue pixel.
    low: Vec<u16>,
    high: Vec<u16>,
    lab: [Vec<i16>; 3],
    drv: Vec<f32>,
    homo: Vec<u8>,
}

impl Tile {
    fn new(side: usize) -> Self {
        let n = side * side;
        Tile {
            rgb: vec![0; DIRS * 3 * n],
            low: vec![0; n],
            high: vec![0; n],
            lab: [vec![0; n], vec![0; n], vec![0; n]],
            drv: vec![0.0; DIRS * n],
            homo: vec![0; DIRS * n],
        }
    }
}

#[inline(always)]
fn at(base: usize, offset: isize) -> usize {
    base.wrapping_add_signed(offset)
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

struct Ctx<'a, M: Metric> {
    /// The mosaic as the metric's codes, `width` pixels per row.
    mosaic: &'a [u16],
    width: usize,
    height: usize,
    layout: Layout,
    /// Neighbour offsets in the mosaic and in a tile.
    hex: Hex,
    tile_hex: Hex,
    side: usize,
    metric: M,
}

impl<M: Metric> Ctx<'_, M> {
    /// Interpolates the tile at (`top`, `left`) and passes each output pixel's code to `out`, for
    /// `rows` and `cols` of the image.
    fn tile(
        &self,
        (top, left): (usize, usize),
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        t: &mut Tile,
        mut out: impl FnMut(usize, usize, [u16; 3]),
    ) {
        // Tile rows and columns in use.
        let nr = self.side.min(self.height - 3 - top);
        let nc = self.side.min(self.width - 3 - left);
        self.first_green(top, left, nr, nc, t);
        let n = self.side * self.side;
        for pass in 0..PASSES {
            let base = if pass == 0 { 0 } else { 4 };
            if pass == 1 {
                t.rgb.copy_within(0..4 * 3 * n, 4 * 3 * n);
            }
            let rgb = &mut t.rgb[base * 3 * n..][..4 * 3 * n];
            if pass > 0 {
                self.green_again(top, left, nr, nc, rgb, &t.low, &t.high);
            }
            self.at_solitary_green(top, left, nr, nc, rgb);
            self.red_at_blue(top, left, nr, nc, rgb);
            self.at_green_blocks(top, left, nr, nc, rgb);
        }
        self.homogeneity(nr, nc, t);
        self.combine(
            t,
            rows.start - top..rows.end - top,
            cols.start - left..cols.end - left,
            |r, c, px| out(r + top, c + left, px),
        );
    }

    /// Copies the mosaic to the four directions and interpolates green in each.
    fn first_green(&self, top: usize, left: usize, nr: usize, nc: usize, t: &mut Tile) {
        let (side, n) = (self.side, self.side * self.side);
        t.rgb[..4 * 3 * n].fill(0);
        for r in 0..nr {
            for c in 0..nc {
                let (row, col) = (top + r, left + c);
                let p = row * self.width + col;
                let i = r * side + c;
                let f = self.layout.color(row, col);
                for d in 0..4 {
                    t.rgb[(d * 3 + f) * n + i] = self.mosaic[p];
                }
                if f == 1 {
                    continue;
                }
                let hex = &self.hex[row % 3][col % 3];
                let m = |o: isize| self.mosaic[at(p, o)] as i32;
                let (mut low, mut high) = (u16::MAX, 0);
                for &o in &hex[..6] {
                    let v = self.mosaic[at(p, o)];
                    low = low.min(v);
                    high = high.max(v);
                }
                (t.low[i], t.high[i]) = (low, high);
                let est = [
                    174 * (m(hex[1]) + m(hex[0])) - 46 * (m(2 * hex[1]) + m(2 * hex[0])),
                    223 * m(hex[3]) + m(hex[2]) * 33 + 92 * (m(0) - m(-hex[2])),
                    164 * m(hex[4])
                        + 92 * m(-2 * hex[4])
                        + 33 * (2 * m(0) - m(3 * hex[4]) - m(-3 * hex[4])),
                    164 * m(hex[5])
                        + 92 * m(-2 * hex[5])
                        + 33 * (2 * m(0) - m(3 * hex[5]) - m(-3 * hex[5])),
                ];
                let flip = self.flip(row);
                for (d, v) in est.into_iter().enumerate() {
                    t.rgb[((d ^ flip) * 3 + 1) * n + i] = lim(v >> 8, low, high);
                }
            }
        }
    }

    /// 1 on the rows of the solitary greens, where the directions swap.
    #[inline(always)]
    fn flip(&self, row: usize) -> usize {
        (row % 3 == self.layout.solitary.0) as usize
    }

    /// Recalculates green from the interpolated values of closer pixels.
    #[allow(clippy::too_many_arguments)]
    fn green_again(
        &self,
        top: usize,
        left: usize,
        nr: usize,
        nc: usize,
        rgb: &mut [u16],
        low: &[u16],
        high: &[u16],
    ) {
        let (side, n) = (self.side, self.side * self.side);
        for r in 2..nr - 2 {
            let flip = self.flip(top + r);
            for c in 2..nc - 2 {
                let (row, col) = (top + r, left + c);
                let f = self.layout.color(row, col);
                if f == 1 {
                    continue;
                }
                let i = r * side + c;
                let hex = &self.tile_hex[row % 3][col % 3];
                for (d, &h) in hex.iter().enumerate().take(6).skip(3) {
                    let img = ((d - 2) ^ flip) * 3 * n;
                    let v = |o: isize, k: usize| rgb[at(img + k * n + i, o)] as i32;
                    let val = v(-2 * h, 1) + 2 * v(h, 1) - v(-2 * h, f) - 2 * v(h, f) + 3 * v(0, f);
                    rgb[img + n + i] = lim(val / 3, low[i], high[i]);
                }
            }
        }
    }

    /// Red and blue at the solitary green pixels.
    fn at_solitary_green(&self, top: usize, left: usize, nr: usize, nc: usize, rgb: &mut [u16]) {
        let (side, n) = (self.side, self.side * self.side);
        let (sr, sc) = self.layout.solitary;
        let first = |origin: usize, s: usize| (origin + 4 - s) / 3 * 3 + s - origin;
        for r in (first(top, sr)..nr - 2).step_by(3) {
            for c in (first(left, sc)..nc - 2).step_by(3) {
                let i = r * side + c;
                let near = self.layout.color(top + r, left + c + 1);
                let mut color = [[0i32; 6]; 3];
                let mut diff = [0f32; 6];
                let mut dir = 0;
                for d in 0..6 {
                    let step = if d % 2 == 0 { 1 } else { side };
                    // Red and blue swap places between the row and the column.
                    let mut h = if d % 2 == 0 { near } else { 2 - near };
                    let img = dir * 3 * n + i;
                    let v = |j: usize, k: usize| rgb[j + k * n] as i32;
                    for s in [step, 2 * step] {
                        let (p, q) = (img + s, img - s);
                        let g = 2 * v(img, 1) - v(p, 1) - v(q, 1);
                        color[h][d] = g + v(p, h) + v(q, h);
                        if d > 1 {
                            let e = (v(p, 1) - v(q, 1) - v(p, h) + v(q, h)) as f32;
                            diff[d] += e * e + g as f32 * g as f32;
                        }
                        h = 2 - h;
                    }
                    if d > 1 && d % 2 == 1 && diff[d - 1] < diff[d] {
                        for k in [0, 2] {
                            color[k][d] = color[k][d - 1];
                        }
                    }
                    if d < 2 || d % 2 == 1 {
                        for k in [0, 2] {
                            rgb[img + k * n] = clip(color[k][d] / 2);
                        }
                        dir += 1;
                    }
                }
            }
        }
    }

    /// Red at blue pixels and blue at red ones.
    fn red_at_blue(&self, top: usize, left: usize, nr: usize, nc: usize, rgb: &mut [u16]) {
        let (side, n) = (self.side, self.side * self.side);
        for r in 3..nr - 3 {
            let across = self.flip(top + r) == 1;
            let (near, far) = if across { (1, 3 * side) } else { (side, 3) };
            for c in 3..nc - 3 {
                let own = self.layout.color(top + r, left + c);
                if own == 1 {
                    continue;
                }
                let f = 2 - own;
                let i = r * side + c;
                for d in 0..4 {
                    let img = d * 3 * n + i;
                    let v = |j: usize, k: usize| rgb[j + k * n] as i32;
                    let rough = |s: usize| {
                        (v(img, 1) - v(img + s, 1)).abs() + (v(img, 1) - v(img - s, 1)).abs()
                    };
                    let along = (d ^ across as usize) & 1 == 1;
                    let s = if d > 1 || along || rough(near) < 2 * rough(far) {
                        near
                    } else {
                        far
                    };
                    let (p, q) = (img + s, img - s);
                    let sum = v(p, f) + v(q, f) + 2 * v(img, 1) - v(p, 1) - v(q, 1);
                    rgb[img + f * n] = clip(sum / 2);
                }
            }
        }
    }

    /// Red and blue in the 2x2 blocks of green.
    fn at_green_blocks(&self, top: usize, left: usize, nr: usize, nc: usize, rgb: &mut [u16]) {
        let (side, n) = (self.side, self.side * self.side);
        let (sr, sc) = self.layout.solitary;
        for r in 2..nr - 2 {
            if (top + r) % 3 == sr {
                continue;
            }
            for c in 2..nc - 2 {
                if (left + c) % 3 == sc {
                    continue;
                }
                let i = r * side + c;
                let hex = &self.tile_hex[(top + r) % 3][(left + c) % 3];
                for d in 0..4 {
                    let img = d * 3 * n + i;
                    let (p, q) = (at(img, hex[2 * d]), at(img, hex[2 * d + 1]));
                    let v = |j: usize, k: usize| rgb[j + k * n] as i32;
                    // The nearer neighbour counts twice where the two are not opposite.
                    let (w, sum) = if hex[2 * d] + hex[2 * d + 1] != 0 {
                        (2, 3)
                    } else {
                        (1, 2)
                    };
                    let g = sum * v(img, 1) - w * v(p, 1) - v(q, 1);
                    let px = [0, 2].map(|k| clip((g + w * v(p, k) + v(q, k)) / sum));
                    rgb[img] = px[0];
                    rgb[img + 2 * n] = px[1];
                }
            }
        }
    }

    /// The second derivative of each direction in the metric, and from it a map of how many of a
    /// pixel's 3x3 neighbours are smooth in that direction.
    fn homogeneity(&self, nr: usize, nc: usize, t: &mut Tile) {
        let (side, n) = (self.side, self.side * self.side);
        for d in 0..DIRS {
            let img = &t.rgb[d * 3 * n..][..3 * n];
            let [l, a, b] = &mut t.lab;
            for r in 2..nr - 2 {
                let row = r * side + 2..r * side + nc - 2;
                let [red, green, blue] = [0, 1, 2].map(|k| &img[k * n..][row.clone()]);
                let lab = l[row.clone()]
                    .iter_mut()
                    .zip(&mut a[row.clone()])
                    .zip(&mut b[row]);
                for (((l, a), b), ((&r, &g), &bl)) in lab.zip(red.iter().zip(green).zip(blue)) {
                    [*l, *a, *b] = self.metric.triple([r, g, bl]);
                }
            }
            let f = [1, side, side + 1, side - 1][d & 3];
            let drv = &mut t.drv[d * n..][..n];
            for r in 3..nr - 3 {
                let (from, len) = (r * side + 3, nc - 6);
                let [l, a, b] = [&*l, &*a, &*b].map(|p| {
                    (
                        &p[from..][..len],
                        &p[from + f..][..len],
                        &p[from - f..][..len],
                    )
                });
                let second = |p: (&[i16], &[i16], &[i16]), i: usize| {
                    2 * p.0[i] as i32 - p.1[i] as i32 - p.2[i] as i32
                };
                for (i, out) in drv[from..][..len].iter_mut().enumerate() {
                    *out = self
                        .metric
                        .roughness([second(l, i), second(a, i), second(b, i)]);
                }
            }
        }

        let mut limit = vec![0f32; side];
        t.homo.fill(0);
        for r in 4..nr - 4 {
            let from = r * side + 4;
            let len = nc - 8;
            let limit = &mut limit[..len];
            limit.fill(f32::MAX);
            for d in 0..DIRS {
                for (m, &v) in limit.iter_mut().zip(&t.drv[d * n + from..][..len]) {
                    *m = if *m > v { v } else { *m };
                }
            }
            for m in limit.iter_mut() {
                *m *= 8.0;
            }
            for d in 0..DIRS {
                let homo = &mut t.homo[d * n + from..][..len];
                for dr in [0, side, 2 * side] {
                    for dc in 0..3 {
                        let drv = &t.drv[d * n + from - side - 1 + dr + dc..][..len];
                        for ((h, &v), &m) in homo.iter_mut().zip(drv).zip(limit.iter()) {
                            *h += (v <= m) as u8;
                        }
                    }
                }
            }
        }
    }

    /// The mean of the most homogeneous directions.
    fn combine(
        &self,
        t: &Tile,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        mut out: impl FnMut(usize, usize, [u16; 3]),
    ) {
        let (side, n) = (self.side, self.side * self.side);
        let len = cols.len();
        let mut columns = vec![0u8; side];
        let mut sums = vec![[0u8; DIRS]; len];
        for r in rows {
            for d in 0..DIRS {
                // 5x5 sums, at most 225: over columns, then along the row.
                let columns = &mut columns[..len + 4];
                columns.fill(0);
                for dr in 0..5 {
                    let homo = &t.homo[d * n + (r + dr - 2) * side + cols.start - 2..][..len + 4];
                    for (s, &h) in columns.iter_mut().zip(homo) {
                        *s += h;
                    }
                }
                for (s, w) in sums.iter_mut().zip(columns.windows(5)) {
                    s[d] = w.iter().sum();
                }
            }
            for (c, hm) in cols.clone().zip(&mut sums) {
                for d in 0..DIRS - 4 {
                    match hm[d].cmp(&hm[d + 4]) {
                        std::cmp::Ordering::Less => hm[d] = 0,
                        std::cmp::Ordering::Greater => hm[d + 4] = 0,
                        std::cmp::Ordering::Equal => {}
                    }
                }
                let max = hm.iter().copied().max().unwrap_or(0);
                let least = max - (max >> 3);
                let (mut sum, mut count) = ([0u32; 3], 0);
                for (d, &h) in hm.iter().enumerate() {
                    if h >= least {
                        for (k, s) in sum.iter_mut().enumerate() {
                            *s += t.rgb[(d * 3 + k) * n + r * side + c] as u32;
                        }
                        count += 1;
                    }
                }
                out(r, c, sum.map(|s| (s / count) as u16));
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
                    sum[f] += self.mosaic[y * self.width + x] as u32;
                    count[f] += 1;
                }
            }
            [0, 1, 2].map(|k| sum[k].checked_div(count[k]).map(|v| v as u16))
        };
        let near = mean(row, col);
        let inner = mean(row.clamp(1, self.height - 2), col.clamp(1, self.width - 2));
        let mut px = [0, 1, 2].map(|k| near[k].or(inner[k]).unwrap_or(0));
        px[self.layout.color(row, col)] = self.mosaic[row * self.width + col];
        px
    }
}

/// Demosaics `linear`, a `width` pixel wide image of which only each photosite's own channel is
/// read, into `out`. `rgb_cam` selects LibRaw's metric on linear samples; None is NegPy's
/// demosaic, on the log code. Each photosite keeps its value.
///
/// # Panics
/// If the sizes do not match, a side is below `MIN_SIDE` or `pattern` is not X-Trans.
pub fn demosaic<P: Sample>(
    linear: &[[u16; 3]],
    width: usize,
    pattern: Pattern,
    rgb_cam: Option<&[[f32; 3]; 3]>,
    out: &mut [P],
) {
    match rgb_cam {
        Some(m) => run(linear, width, pattern, Cielab::new(m), LIBRAW_TILING, out),
        None => run(linear, width, pattern, LogCode::new(), TILING, out),
    }
}

fn run<M: Metric, P: Sample>(
    linear: &[[u16; 3]],
    width: usize,
    pattern: Pattern,
    metric: M,
    tiling: Tiling,
    out: &mut [P],
) {
    let height = linear.len() / width;
    assert!(linear.len() == width * height && out.len() == linear.len());
    assert!(width >= MIN_SIDE && height >= MIN_SIDE);
    let (layout, offsets) = Layout::new(pattern).expect("an X-Trans pattern");
    let hex = |stride: usize| offsets.map(|r| r.map(|c| c.map(|(v, h)| h + v * stride as isize)));
    let mut mosaic = vec![0u16; linear.len()];
    mosaic
        .par_chunks_mut(width)
        .zip(linear.par_chunks(width))
        .enumerate()
        .for_each(|(row, (codes, src))| {
            for (col, (code, px)) in codes.iter_mut().zip(src).enumerate() {
                *code = metric.encode(px[layout.color(row, col)]);
            }
        });
    let ctx = Ctx {
        mosaic: &mosaic,
        width,
        height,
        layout,
        hex: hex(width),
        tile_hex: hex(tiling.side),
        side: tiling.side,
        metric,
    };
    let put = |row: usize, col: usize, px: [u16; 3]| -> P {
        let own = ctx.layout.color(row, col);
        ctx.metric.output(px, own, linear[row * width + col][own])
    };

    // (origin, output range) of the tiles along one axis.
    let spans = |length: usize| {
        let mut spans = Vec::new();
        let (mut origin, mut from) = (3, BORDER);
        loop {
            let last = origin + tiling.side >= length - 3;
            let to = if last {
                length - BORDER
            } else {
                origin + tiling.side - tiling.margin
            };
            spans.push((origin, from..to));
            if last {
                return spans;
            }
            from = to;
            origin = to - tiling.margin;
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
        || Tile::new(tiling.side),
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

    fn with(linear: &[[u16; 3]], w: usize, p: Pattern, tiling: Tiling) -> Vec<[u16; 3]> {
        let mut out = vec![[0; 3]; linear.len()];
        run(linear, w, p, LogCode::new(), tiling, &mut out);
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
            let whole = with(
                &linear,
                w,
                p,
                Tiling {
                    side: 512,
                    margin: 16,
                },
            );
            assert!(with(&linear, w, p, TILING) == whole);
            assert!(
                with(
                    &linear,
                    w,
                    p,
                    Tiling {
                        side: 77,
                        margin: 16
                    }
                ) == whole
            );
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            assert!(pool.install(|| with(&linear, w, p, TILING)) == whole);
        }
    }

    #[test]
    fn photosites_keep_their_value_at_every_size() {
        for (w, h) in [(MIN_SIDE, MIN_SIDE), (33, 47), (199, 206), (207, 372)] {
            let linear = input(w, h);
            let p = shifted(w % 6, h % 6);
            for (i, (px, src)) in with(&linear, w, p, TILING).iter().zip(&linear).enumerate() {
                let own = p[i / w % 6][i % w % 6] as usize;
                assert_eq!(px[own], src[own]);
            }
        }
    }
}
