//! Grain Reduction: a 16x16 block transform with 50 % overlap in density, after Digital GEM
//! (github.com/ozbargain10/GEM-RE, MIT). The grain's level against density and its spectrum are
//! measured on the frame, so one strength fits any scanner, film and resolution.

// The block loops index several fixed arrays at one place; an iterator over one of them hides that.
#![allow(clippy::needless_range_loop)]

use multiversion::multiversion;
use rayon::prelude::*;

use crate::mathf::{log10f, np_expf};

const T: usize = 16;
const HOP: usize = T / 2;
const BINS: usize = T * T;
/// The thinnest transmittance the density scale takes.
const FLOOR: f32 = 1e-4;
/// Output rows per task: fixed, so the thread count never changes the sums.
const STRIPE: usize = 8 * HOP;
/// Blocks the measurement reads at most.
const SAMPLES: usize = 40_000;
const DENSITY_BINS: usize = 24;
/// Film detail only adds to a block's energy, so the quiet end of a density bin is the grain.
const QUIET: f64 = 0.10;
/// A bin is kept whole from this many times the grain's amplitude.
const KEEP: f32 = 3.0;
/// What full strength leaves of the grain. Less shows as worms on flat film.
const LEFT: f32 = 0.1;

type Lanes = [[f32; T]; T];

/// A block pair as one complex block: two real channels in `re` and `im`.
#[derive(Clone, Copy)]
struct Block {
    re: Lanes,
    im: Lanes,
}

const ZERO: Block = Block {
    re: [[0.0; T]; T],
    im: [[0.0; T]; T],
};

/// cos(2 pi k / 16) for k = 0..8; the sine is the same table a quarter turn on.
const C1: f32 = 0.923_879_5;
const C2: f32 = std::f32::consts::FRAC_1_SQRT_2;
const C3: f32 = 0.382_683_43;
const COS: [f32; 8] = [1.0, C1, C2, C3, 0.0, -C3, -C2, -C1];
const SIN: [f32; 8] = [0.0, C3, C2, C1, 1.0, C1, C2, C3];

/// The forward 16-point FFT down the columns, all 16 at once. `rustfft` picks its code by CPU,
/// which moves the last bits; this one is the same everywhere.
#[inline(always)]
fn fft16(b: &mut Block) {
    for i in 0..T {
        let j = (i as u8).reverse_bits() as usize >> 4;
        if i < j {
            b.re.swap(i, j);
            b.im.swap(i, j);
        }
    }
    let mut half = 1;
    while half < T {
        for start in (0..T).step_by(2 * half) {
            for k in 0..half {
                let (c, s) = (COS[k * (HOP / half)], SIN[k * (HOP / half)]);
                let (p, q) = (start + k, start + k + half);
                let (ar, ai, br, bi) = (b.re[p], b.im[p], b.re[q], b.im[q]);
                for x in 0..T {
                    let tr = br[x] * c + bi[x] * s;
                    let ti = bi[x] * c - br[x] * s;
                    b.re[p][x] = ar[x] + tr;
                    b.im[p][x] = ai[x] + ti;
                    b.re[q][x] = ar[x] - tr;
                    b.im[q][x] = ai[x] - ti;
                }
            }
        }
        half *= 2;
    }
}

#[inline(always)]
fn transpose(m: &mut Lanes) {
    for y in 0..T {
        for x in y + 1..T {
            let t = m[y][x];
            m[y][x] = m[x][y];
            m[x][y] = t;
        }
    }
}

/// The spectrum, indexed `[kx][ky]`.
#[inline(always)]
fn forward(b: &mut Block) {
    fft16(b);
    transpose(&mut b.re);
    transpose(&mut b.im);
    fft16(b);
}

/// Back from `forward` to `[y][x]`, unscaled: a forward FFT with the parts swapped is the inverse.
#[inline(always)]
fn inverse(b: &mut Block) {
    std::mem::swap(&mut b.re, &mut b.im);
    forward(b);
    std::mem::swap(&mut b.re, &mut b.im);
}

/// The power of the two channels packed in *b*.
#[inline(always)]
fn powers(b: &Block, first: &mut Lanes, second: &mut Lanes) {
    for y in 0..T {
        let m = (T - y) % T;
        let (mut mr, mut mi) = ([0f32; T], [0f32; T]);
        mr[0] = b.re[m][0];
        mi[0] = b.im[m][0];
        for x in 1..T {
            mr[x] = b.re[m][T - x];
            mi[x] = b.im[m][T - x];
        }
        for x in 0..T {
            let (r, i) = (b.re[y][x], b.im[y][x]);
            let (a, c) = (r + mr[x], i - mi[x]);
            let (d, e) = (r - mr[x], i + mi[x]);
            first[y][x] = 0.25 * (a * a + c * c);
            second[y][x] = 0.25 * (d * d + e * e);
        }
    }
}

/// The analysis and synthesis window, and 1 / the sum of its squares over the overlap.
struct Window {
    w: Lanes,
    norm: [f32; HOP],
}

fn window() -> Window {
    let w1: [f32; T] = std::array::from_fn(|i| {
        (0.5 - 0.5 * libm::cos(2.0 * std::f64::consts::PI * (i + 1) as f64 / (T + 1) as f64)) as f32
    });
    Window {
        w: std::array::from_fn(|y| std::array::from_fn(|x| w1[y] * w1[x])),
        norm: std::array::from_fn(|i| 1.0 / (w1[i] * w1[i] + w1[i + HOP] * w1[i + HOP])),
    }
}

/// `np.pad(mode="reflect")`'s source index of *i* on an axis of *n* >= 2.
fn reflect(i: isize, n: usize) -> usize {
    let last = n as isize - 1;
    let i = i.rem_euclid(2 * last);
    (if i > last { 2 * last - i } else { i }) as usize
}

/// How far a bin is from DC, in bins.
fn radius(y: usize, x: usize) -> f64 {
    let f = |k: usize| k.min(T - k) as f64;
    (f(y) * f(y) + f(x) * f(x)).sqrt()
}

/// The grain of one channel: its energy per bin against density, and its spectrum at energy 1.
struct Grain {
    density: Vec<f32>,
    energy: Vec<f32>,
    spectrum: Lanes,
}

impl Grain {
    /// 1 / the energy at density *d*.
    fn inverse_energy(&self, d: f32) -> f32 {
        let i = self.density.partition_point(|&v| v < d);
        let e = if i == 0 {
            self.energy[0]
        } else if i == self.density.len() {
            self.energy[i - 1]
        } else {
            let (d0, d1) = (self.density[i - 1], self.density[i]);
            let t = (d - d0) / (d1 - d0);
            self.energy[i - 1] + (self.energy[i] - self.energy[i - 1]) * t
        };
        1.0 / (e * e)
    }
}

/// One sampled block: the mean density and the detail energy of each channel.
type Sample = ([f32; 3], [f32; 3]);

/// The spectra of the three channels at (*y*, *x*), and their mean densities.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn sample(src: &[f32], w: usize, (y, x): (usize, usize), win: &Window) -> ([f32; 3], [Lanes; 3]) {
    let mut d = [[[0f32; T]; T]; 3];
    for r in 0..T {
        let row = &src[((y + r) * w + x) * 3..][..T * 3];
        for c in 0..3 {
            for i in 0..T {
                d[c][r][i] = -log10f(row[i * 3 + c].max(FLOOR));
            }
        }
    }
    let mean = d.map(|p| p.iter().flatten().sum::<f32>() / BINS as f32);
    let (mut a, mut b) = (ZERO, ZERO);
    for r in 0..T {
        for i in 0..T {
            a.re[r][i] = (d[0][r][i] - mean[0]) * win.w[r][i];
            a.im[r][i] = (d[1][r][i] - mean[1]) * win.w[r][i];
            b.re[r][i] = (d[2][r][i] - mean[2]) * win.w[r][i];
        }
    }
    forward(&mut a);
    forward(&mut b);
    let (mut p, mut unused) = ([[[0f32; T]; T]; 3], [[0f32; T]; T]);
    let [p0, p1, p2] = &mut p;
    powers(&a, p0, p1);
    powers(&b, p2, &mut unused);
    (mean, p)
}

/// The mean power over the bins that hold more grain than picture.
fn detail_energy(p: &Lanes, detail: &[(usize, usize)]) -> f32 {
    detail.iter().map(|&(y, x)| p[y][x]).sum::<f32>() / detail.len() as f32
}

fn quantile(sorted: &[f32], q: f64) -> f32 {
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// Whether channel *c* of a sample can hold grain: not blank, not clipped at either end.
fn usable((mean, energy): &Sample, c: usize) -> bool {
    energy[c] > 1e-12 && mean[c] > 0.005 && mean[c] < 3.95
}

/// The grain's amplitude per density bin of channel *c*, smoothed over its neighbors.
fn grain_curve(samples: &[Sample], c: usize) -> Option<(Vec<f32>, Vec<f32>)> {
    let mut kept: Vec<(f32, f32)> = samples
        .iter()
        .filter(|s| usable(s, c))
        .map(|(m, e)| (m[c], e[c]))
        .collect();
    let per_bin = (kept.len() / DENSITY_BINS).max(64);
    if kept.len() < 64 {
        return None;
    }
    kept.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let (mut density, mut amp) = (Vec::new(), Vec::new());
    for bin in kept.chunks(per_bin).filter(|b| b.len() * 2 >= per_bin) {
        let d = bin[bin.len() / 2].0;
        // Film of one density (a blank frame) puts every bin at the same place.
        if density.last().is_some_and(|&last| d <= last) {
            continue;
        }
        let mut e: Vec<f32> = bin.iter().map(|v| v.1).collect();
        e.sort_unstable_by(f32::total_cmp);
        density.push(d);
        amp.push(quantile(&e, QUIET).sqrt());
    }
    let last = amp.len() - 1;
    let smooth = (0..amp.len())
        .map(|i| 0.25 * amp[i.saturating_sub(1)] + 0.5 * amp[i] + 0.25 * amp[(i + 1).min(last)])
        .collect();
    Some((density, smooth))
}

/// The grain of each channel, or None on an image with too little film to measure.
fn measure(src: &[f32], (h, w): (usize, usize), win: &Window) -> Option<[Grain; 3]> {
    let (rows, cols) = (h / T, w / T);
    let step = (((rows * cols) as f64 / SAMPLES as f64).sqrt().ceil() as usize).max(1);
    let detail: Vec<(usize, usize)> = (0..BINS)
        .map(|i| (i / T, i % T))
        .filter(|&(y, x)| radius(y, x) >= 2.5)
        .collect();
    let at = |r: usize, c: usize| (r * step * T, c * step * T);
    let (rows, cols) = (rows.div_ceil(step), cols.div_ceil(step));

    let samples: Vec<Sample> = (0..rows * cols)
        .into_par_iter()
        .with_min_len(64)
        .map(|i| {
            let (mean, p) = sample(src, w, at(i / cols, i % cols), win);
            (mean, p.map(|p| detail_energy(&p, &detail)))
        })
        .collect();

    let mut grain = Vec::with_capacity(3);
    for c in 0..3 {
        let (density, energy) = grain_curve(&samples, c)?;
        grain.push(Grain {
            density,
            energy,
            spectrum: [[0.0; T]; T],
        });
    }

    // Sums per sample row, added in order: the thread count never changes them.
    let sums: Vec<([[f64; BINS]; 3], [usize; 3])> = (0..rows)
        .into_par_iter()
        .map(|r| {
            let (mut sum, mut n) = ([[0f64; BINS]; 3], [0usize; 3]);
            for col in 0..cols {
                let s = &samples[r * cols + col];
                let scale: [f32; 3] = std::array::from_fn(|c| grain[c].inverse_energy(s.0[c]));
                let quiet: [bool; 3] = std::array::from_fn(|c| {
                    usable(s, c) && (0.6..1.3).contains(&(s.1[c] * scale[c]))
                });
                if !quiet.contains(&true) {
                    continue;
                }
                let (_, p) = sample(src, w, at(r, col), win);
                for c in (0..3).filter(|&c| quiet[c]) {
                    n[c] += 1;
                    for (t, v) in sum[c].iter_mut().zip(p[c].iter().flatten()) {
                        *t += (*v * scale[c]) as f64;
                    }
                }
            }
            (sum, n)
        })
        .collect();

    for (c, g) in grain.iter_mut().enumerate() {
        let n: usize = sums.iter().map(|s| s.1[c]).sum();
        if n == 0 {
            return None;
        }
        let mean = |i: usize| (sums.iter().map(|s| s.0[c][i]).sum::<f64>() / n as f64) as f32;
        let mut ring: Vec<f32> = (0..BINS)
            .filter(|i| (2.5..3.5).contains(&radius(i / T, i % T)))
            .map(mean)
            .collect();
        ring.sort_unstable_by(f32::total_cmp);
        let plateau = quantile(&ring, 0.5);
        for i in 0..BINS {
            let v = mean(i);
            // Coarser bins hold the picture's own tones even in a quiet block.
            let v = if radius(i / T, i % T) < 2.5 {
                v.min(plateau)
            } else {
                v
            };
            g.spectrum[i / T][i % T] = v.max(1e-6);
        }
    }
    grain.try_into().ok()
}

/// The 3x3 binomial of a periodic spectrum.
#[inline(always)]
fn smooth_spectrum(p: &Lanes) -> Lanes {
    let mut v = [[0f32; T]; T];
    for y in 0..T {
        let (up, down) = (&p[(y + T - 1) % T], &p[(y + 1) % T]);
        for x in 0..T {
            v[y][x] = 0.25 * (up[x] + down[x]) + 0.5 * p[y][x];
        }
    }
    let mut out = [[0f32; T]; T];
    for y in 0..T {
        let r = &v[y];
        let mut wide = [0f32; T + 2];
        wide[0] = r[T - 1];
        wide[1..=T].copy_from_slice(r);
        wide[T + 1] = r[0];
        for x in 0..T {
            out[y][x] = 0.25 * (wide[x] + wide[x + 2]) + 0.5 * wide[x + 1];
        }
    }
    out
}

/// One row of blocks from the padded density planes *d*, added to *acc* (both `pw` wide).
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn block_row(
    d: [&[f32]; 3],
    acc: &mut [Vec<f32>; 3],
    top: usize,
    pw: usize,
    (grain, inv): (&[Grain; 3], &[Lanes; 3]),
    left: f32,
    win: &Window,
) {
    for x0 in (0..=pw - T).step_by(HOP) {
        let at = |r: usize| (top + r) * pw + x0;
        let mut mean = [0f32; 3];
        for c in 0..3 {
            let mut lanes = [0f32; T];
            for r in 0..T {
                let row = &d[c][at(r)..][..T];
                for i in 0..T {
                    lanes[i] += row[i];
                }
            }
            mean[c] = lanes.iter().sum::<f32>() / BINS as f32;
        }
        let (mut a, mut b) = (ZERO, ZERO);
        for r in 0..T {
            let (d0, d1, d2) = (
                &d[0][at(r)..][..T],
                &d[1][at(r)..][..T],
                &d[2][at(r)..][..T],
            );
            for i in 0..T {
                a.re[r][i] = (d0[i] - mean[0]) * win.w[r][i];
                a.im[r][i] = (d1[i] - mean[1]) * win.w[r][i];
                b.re[r][i] = (d2[i] - mean[2]) * win.w[r][i];
            }
        }
        forward(&mut a);
        forward(&mut b);

        let mut p = [[[0f32; T]; T]; 4];
        let [p0, p1, p2, p3] = &mut p;
        powers(&a, p0, p1);
        powers(&b, p2, p3);
        let k: [f32; 3] = std::array::from_fn(|c| grain[c].inverse_energy(mean[c]) / 3.0);
        let mut ratio = [[0f32; T]; T];
        for r in 0..T {
            for i in 0..T {
                ratio[r][i] = p[0][r][i] * inv[0][r][i] * k[0]
                    + p[1][r][i] * inv[1][r][i] * k[1]
                    + p[2][r][i] * inv[2][r][i] * k[2];
            }
        }
        // One real, even gain for the three channels: no color fringes, and it applies to a
        // packed pair as it is.
        let mut gain = smooth_spectrum(&ratio);
        for row in gain.iter_mut() {
            for g in row.iter_mut() {
                let v = g.sqrt() * (1.0 / KEEP);
                *g = (if v < 1.0 { v } else { 1.0 }) * (1.0 - left) + left;
            }
        }
        gain[0][0] = 1.0;
        for b in [&mut a, &mut b] {
            for r in 0..T {
                for i in 0..T {
                    b.re[r][i] *= gain[r][i];
                    b.im[r][i] *= gain[r][i];
                }
            }
            inverse(b);
        }
        const SCALE: f32 = 1.0 / BINS as f32;
        for (c, part) in [&a.re, &a.im, &b.re].into_iter().enumerate() {
            for r in 0..T {
                let row = &mut acc[c][at(r)..][..T];
                for i in 0..T {
                    let w = win.w[r][i];
                    row[i] += (part[r][i] * SCALE + mean[c] * w) * w;
                }
            }
        }
    }
}

/// Grain Reduction of an HxWx3 linear image into *dst*, *amount* in 0..=1. False, with *dst*
/// untouched, where there is too little film to measure the grain.
pub fn reduce_grain(src: &[f32], (h, w): (usize, usize), amount: f32, dst: &mut [f32]) -> bool {
    if h < T || w < T {
        return false;
    }
    let win = window();
    let Some(grain) = measure(src, (h, w), &win) else {
        return false;
    };
    let inv: [Lanes; 3] =
        std::array::from_fn(|c| grain[c].spectrum.map(|row| row.map(|v| 1.0 / v)));
    let left = 1.0 - (1.0 - LEFT) * amount;
    let pw = (w.div_ceil(HOP) + 2) * HOP;
    let columns: Vec<usize> = (0..pw)
        .map(|x| reflect(x as isize - HOP as isize, w))
        .collect();
    let ph = STRIPE + 2 * HOP;

    dst.par_chunks_mut(STRIPE * w * 3)
        .enumerate()
        .for_each_init(
            || {
                let planes = || std::array::from_fn::<Vec<f32>, 3, _>(|_| vec![0f32; ph * pw]);
                (planes(), planes())
            },
            |(d, acc), (stripe, out)| {
                let (y0, rows) = (stripe * STRIPE, out.len() / (w * 3));
                let block_rows = rows.div_ceil(HOP) + 1;
                for r in 0..(block_rows + 1) * HOP {
                    let y = reflect((y0 + r) as isize - HOP as isize, h);
                    density_row(&src[y * w * 3..][..w * 3], &columns, d, r * pw);
                }
                acc.iter_mut().for_each(|p| p.fill(0.0));
                for j in 0..block_rows {
                    let planes = [&d[0][..], &d[1][..], &d[2][..]];
                    block_row(planes, acc, j * HOP, pw, (&grain, &inv), left, &win);
                }
                for (r, out) in out.chunks_mut(w * 3).enumerate() {
                    let from = (r + HOP) * pw + HOP;
                    let rows = std::array::from_fn(|c| (&d[c][from..][..w], &acc[c][from..][..w]));
                    write_row(
                        &src[(y0 + r) * w * 3..][..w * 3],
                        rows,
                        win.norm[r % HOP],
                        &win,
                        out,
                    );
                }
            },
        );
    true
}

/// The density of a source row, mirrored past its ends.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn density_row(src: &[f32], columns: &[usize], planes: &mut [Vec<f32>; 3], at: usize) {
    let w = src.len() / 3;
    for (c, plane) in planes.iter_mut().enumerate() {
        let row = &mut plane[at..][..columns.len()];
        for (o, px) in row[HOP..HOP + w].iter_mut().zip(src.as_chunks::<3>().0) {
            *o = -log10f(px[c].max(FLOOR));
        }
        for x in (0..HOP).chain(HOP + w..columns.len()) {
            row[x] = row[HOP + columns[x]];
        }
    }
}

/// The source times the change in density, so a pixel under the density floor keeps its value.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn write_row(src: &[f32], rows: [(&[f32], &[f32]); 3], norm: f32, win: &Window, out: &mut [f32]) {
    for (c, (before, sum)) in rows.into_iter().enumerate() {
        let px = src
            .as_chunks::<3>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<3>().0);
        for (x, ((s, o), (b, a))) in px.zip(before.iter().zip(sum)).enumerate() {
            let after = a * norm * win.norm[x % HOP];
            o[c] = s[c] * np_expf((b - after) * std::f32::consts::LN_10);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Uniform noise from SplitMix64, in -1..1.
    fn noise(n: usize) -> Vec<f32> {
        let mut state = 7u64;
        (0..n)
            .map(|_| {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let z = (state ^ (state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) >> 40) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    #[test]
    fn fft_matches_the_direct_transform_and_inverts() {
        let v = noise(2 * BINS);
        let mut b = ZERO;
        for i in 0..BINS {
            b.re[i / T][i % T] = v[i];
            b.im[i / T][i % T] = v[BINS + i];
        }
        let start = b;
        forward(&mut b);
        for (kx, ky) in [(0, 0), (1, 3), (8, 5), (15, 9)] {
            let (mut re, mut im) = (0f64, 0f64);
            for i in 0..BINS {
                let turn = ((ky * (i / T) + kx * (i % T)) % T) as f64 / T as f64;
                let (s, c) = (-2.0 * std::f64::consts::PI * turn).sin_cos();
                let (r, j) = (v[i] as f64, v[BINS + i] as f64);
                re += r * c - j * s;
                im += r * s + j * c;
            }
            assert!((b.re[kx][ky] as f64 - re).abs() < 1e-4);
            assert!((b.im[kx][ky] as f64 - im).abs() < 1e-4);
        }
        inverse(&mut b);
        for i in 0..BINS {
            let (y, x) = (i / T, i % T);
            assert!((b.re[y][x] / BINS as f32 - start.re[y][x]).abs() < 1e-5);
            assert!((b.im[y][x] / BINS as f32 - start.im[y][x]).abs() < 1e-5);
        }
    }

    #[test]
    fn no_reduction_returns_the_image() {
        let (h, w) = (203, 331);
        let src: Vec<f32> = noise(h * w * 3).iter().map(|v| 0.3 + 0.05 * v).collect();
        let mut out = vec![0f32; src.len()];
        assert!(reduce_grain(&src, (h, w), 0.0, &mut out));
        for (a, b) in src.iter().zip(&out) {
            assert!((a - b).abs() < 2e-6, "{a} {b}");
        }
    }

    #[test]
    fn a_frame_without_film_to_measure_is_left_alone() {
        let mut out = vec![0f32; 64 * 64 * 3];
        assert!(!reduce_grain(&[0.0; 64 * 64 * 3], (64, 64), 1.0, &mut out));
        assert!(!reduce_grain(&[0.2; 8 * 64 * 3], (8, 64), 1.0, &mut out));
    }
}
