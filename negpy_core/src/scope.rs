//! The vectorscope's display map of negpy/features/exposure/analysis.py: polar a*b* counts to a
//! smooth picture, +a right and +b up.

use std::f64::consts::PI;

use multiversion::multiversion;
use rayon::prelude::*;

use crate::filter::{Border, gaussian_blur};
use crate::histogram::{SCOPE_CHROMA_BINS, SCOPE_HUE_BINS, SCOPE_LOG_KNEE, SCOPE_MAX_CHROMA};
use crate::mathf::np_logf;

pub const SCOPE_BINS: usize = SCOPE_HUE_BINS * SCOPE_CHROMA_BINS;
/// The blur that hides the bins' edges, as a share of the picture's side.
const BLUR_SHARE: f64 = 0.005;
/// The densest colors, up to this share of the photo, draw at full brightness.
const FULL_SHARE: f64 = 0.1;
/// How far below full brightness a density still shows, on a log scale.
const LOG_SPAN: f32 = 1500.0;
/// Densities are ranked by their exponent and top five mantissa bits.
const RANK_SHIFT: u32 = 18;

/// The part of the scope's radius where a chroma lies, on its log or linear scale.
fn scope_radius(c: f64, log: bool) -> f64 {
    if log {
        libm::log1p(c / SCOPE_LOG_KNEE) / libm::log1p(SCOPE_MAX_CHROMA / SCOPE_LOG_KNEE)
    } else {
        c / SCOPE_MAX_CHROMA
    }
}

fn scope_chroma(r: f64, log: bool) -> f64 {
    if log {
        libm::expm1(r * libm::log1p(SCOPE_MAX_CHROMA / SCOPE_LOG_KNEE)) * SCOPE_LOG_KNEE
    } else {
        r * SCOPE_MAX_CHROMA
    }
}

/// The four bins around a display pixel: the first chroma bin of each hue's pair, the pixel's
/// place between the hues and between the chromas, and how much of the pixel the disc covers.
#[derive(Clone, Copy)]
struct Tap {
    hues: [u16; 2],
    hue_mix: f32,
    chroma_mix: f32,
    cover: f32,
}

/// Where the polar bins land on a `size` x `size` picture.
pub struct ScopeMap {
    size: usize,
    taps: Vec<Tap>,
    /// Per chroma bin, one over its area in pixels; 0 for a bin narrower than a pixel.
    per_pixel: [f64; SCOPE_CHROMA_BINS],
    /// The bins narrower than a pixel, with the pixels each one falls on and their shares.
    narrow: Vec<(u16, u32, f64)>,
}

impl ScopeMap {
    pub fn new(size: usize, log: bool) -> Self {
        let rim = size as f64 / 2.0;
        let edge = |bin: f64| {
            let r = scope_radius(scope_chroma(bin / SCOPE_CHROMA_BINS as f64, true), log);
            r.min(1.0) * rim
        };
        let pixel = |v: f64| (v.max(0.0) as usize).min(size - 1);
        let arc = 2.0 * PI / SCOPE_HUE_BINS as f64;
        let mut per_pixel = [0.0; SCOPE_CHROMA_BINS];
        let mut narrow = Vec::new();
        for (c, inverse) in per_pixel.iter_mut().enumerate() {
            let (inner, mid, outer) = (edge(c as f64), edge(c as f64 + 0.5), edge(c as f64 + 1.0));
            if (mid * arc).min(outer - inner) >= 1.0 {
                *inverse = 2.0 / (arc * (outer * outer - inner * inner));
                continue;
            }
            // Half rings weighted as the taps weigh a wide bin, so that the two meet without a seam.
            for half in (2 * c).saturating_sub(1)..2 * c + 3 {
                let (near, at, far) = (
                    half as f64 / 2.0,
                    half as f64 / 2.0 + 0.25,
                    half as f64 / 2.0 + 0.5,
                );
                let tent = 1.0 - ((at - 0.5).max(0.0) - c as f64).abs();
                let ring =
                    (edge(far).powi(2) - edge(near).powi(2)) / (outer * outer - inner * inner);
                for h in 0..SCOPE_HUE_BINS {
                    let hue = (h as f64 + 0.5) * arc - PI;
                    let x = rim + edge(at) * libm::cos(hue) - 0.5;
                    let y = rim - edge(at) * libm::sin(hue) - 0.5;
                    let (col, row) = (x.floor(), y.floor());
                    for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                        let near = (1.0 - (x - col - dx).abs()) * (1.0 - (y - row - dy).abs());
                        let px = pixel(row + dy) * size + pixel(col + dx);
                        let bin = h * SCOPE_CHROMA_BINS + c;
                        narrow.push((bin as u16, px as u32, tent * ring * near));
                    }
                }
            }
        }
        // One entry per bin and pixel, in pixel order.
        narrow.sort_by_key(|&(bin, px, _): &(u16, u32, f64)| (px, bin));
        narrow.dedup_by(|next, kept| {
            let same = (next.0, next.1) == (kept.0, kept.1);
            kept.2 += if same { next.2 } else { 0.0 };
            same
        });
        let taps = (0..size * size)
            .into_par_iter()
            .map(|i| {
                let x = (i % size) as f64 + 0.5 - rim;
                let y = rim - 0.5 - (i / size) as f64;
                let r = libm::hypot(x, y);
                let chroma = scope_radius(scope_chroma((r / rim).min(1.0), log), true)
                    * SCOPE_CHROMA_BINS as f64
                    - 0.5;
                let chroma = chroma.clamp(0.0, (SCOPE_CHROMA_BINS - 1) as f64);
                let c = (chroma as usize).min(SCOPE_CHROMA_BINS - 2);
                let hue = (libm::atan2(y, x) + PI) / arc - 0.5;
                let h = hue.floor();
                let row = |h: i64| {
                    (h.rem_euclid(SCOPE_HUE_BINS as i64) as usize * SCOPE_CHROMA_BINS + c) as u16
                };
                Tap {
                    hues: [row(h as i64), row(h as i64 + 1)],
                    hue_mix: (hue - h) as f32,
                    chroma_mix: (chroma - c as f64) as f32,
                    cover: (rim - r + 0.5).clamp(0.0, 1.0) as f32,
                }
            })
            .collect();
        Self {
            size,
            taps,
            per_pixel,
            narrow,
        }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Photo pixels per display pixel: each bin's count spread over the pixels it covers.
    /// `counts` holds SCOPE_BINS values.
    pub fn density(&self, counts: &[f64]) -> Vec<f32> {
        let n = self.size;
        let spread: Vec<f32> = counts
            .as_chunks::<SCOPE_CHROMA_BINS>()
            .0
            .iter()
            .flat_map(|row| row.iter().zip(&self.per_pixel).map(|(c, p)| (c * p) as f32))
            .collect();
        let mut sharp = vec![0f32; n * n];
        sharp
            .par_chunks_mut(n)
            .zip(self.taps.par_chunks(n))
            .for_each(|(out, taps)| {
                for (o, t) in out.iter_mut().zip(taps).filter(|(_, t)| t.cover > 0.0) {
                    let [a, b] = t.hues.map(|i| {
                        let pair = &spread[i as usize..][..2];
                        pair[0] + (pair[1] - pair[0]) * t.chroma_mix
                    });
                    *o = (a + (b - a) * t.hue_mix) * t.cover;
                }
            });
        for &(bin, px, share) in &self.narrow {
            sharp[px as usize] += (counts[bin as usize] * share) as f32;
        }
        let sigma = n as f64 * BLUR_SHARE;
        let taps = 2 * (3.0 * sigma).ceil() as usize + 1;
        let mut out = vec![0f32; n * n];
        match gaussian_blur(
            &sharp,
            &mut out,
            (n, n, 1),
            (taps, taps),
            (sigma, sigma),
            Border::Constant,
        ) {
            Some(()) => out,
            None => sharp,
        }
    }

    /// Premultiplied pixels: the density on a log scale is the opacity, and moves each pixel's
    /// color from `faint` to `dense` (size x size x 3, any channel order), alpha last.
    pub fn image(&self, counts: &[f64], faint: &[u8], dense: &[u8]) -> Vec<u8> {
        let n = self.size;
        let mut out = vec![0u8; n * n * 4];
        let density = self.density(counts);
        let Some(full) = full_density(&density, n) else {
            return out;
        };
        out.par_chunks_mut(n * 4)
            .zip(density.par_chunks(n).zip(self.taps.par_chunks(n)))
            .zip(faint.par_chunks(n * 3).zip(dense.par_chunks(n * 3)))
            .for_each(|((out, (density, taps)), (faint, dense))| {
                shade_row(out, density, taps, faint, dense, LOG_SPAN / full);
            });
        out
    }
}

/// The density that only FULL_SHARE of the photo exceeds, from every other row and column of a
/// blurred `width`-wide map.
fn full_density(density: &[f32], width: usize) -> Option<f32> {
    let mut ranks = vec![0f64; 1 << (31 - RANK_SHIFT)];
    for row in density.chunks_exact(width).step_by(2) {
        for &d in row.iter().step_by(2).filter(|&&d| d > 0.0) {
            ranks[(d.to_bits() >> RANK_SHIFT) as usize] += d as f64;
        }
    }
    let goal = ranks.iter().sum::<f64>() * (1.0 - FULL_SHARE);
    if !(goal > 0.0 && goal.is_finite()) {
        return None;
    }
    let mut below = 0.0;
    let rank = ranks.iter().position(|share| {
        below += share;
        below >= goal
    })?;
    Some(f32::from_bits((rank as u32 + 1) << RANK_SHIFT))
}

#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn shade_row(out: &mut [u8], density: &[f32], taps: &[Tap], faint: &[u8], dense: &[u8], gain: f32) {
    const BLOCK: usize = 64;
    let scale = 1.0 / np_logf(1.0 + LOG_SPAN);
    for (block, density) in density.chunks(BLOCK).enumerate() {
        // Apart from the colors, so that it vectorizes.
        let mut light = [0f32; BLOCK];
        for (l, &d) in light.iter_mut().zip(density) {
            *l = (np_logf(1.0 + gain * d.max(0.0)) * scale).min(1.0);
        }
        for (i, &light) in light[..density.len()].iter().enumerate() {
            let px = block * BLOCK + i;
            let alpha = light * taps[px].cover;
            if alpha * 255.0 < 0.5 {
                continue;
            }
            let mix = light * light * light;
            let (faint, dense) = (&faint[px * 3..][..3], &dense[px * 3..][..3]);
            let out = &mut out[px * 4..][..4];
            for c in 0..3 {
                let (f, d) = (faint[c] as f32, dense[c] as f32);
                out[c] = ((f + (d - f) * mix) * alpha + 0.5) as u8;
            }
            out[3] = (alpha * 255.0 + 0.5) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(at: &[(usize, usize, f64)]) -> Vec<f64> {
        let mut v = vec![0.0; SCOPE_BINS];
        for &(h, c, n) in at {
            v[h * SCOPE_CHROMA_BINS + c] = n;
        }
        v
    }

    #[test]
    fn every_bin_keeps_its_count() {
        for log in [false, true] {
            let map = ScopeMap::new(256, log);
            for c in [0, 1, 5, 20, 40, 61] {
                let total: f64 = map
                    .density(&counts(&[(37, c, 1000.0)]))
                    .iter()
                    .map(|&d| d as f64)
                    .sum();
                // The center's bin is weighted for an even field, which gives it more alone.
                let slack = if c == 0 { 150.0 } else { 60.0 };
                assert!((total - 1000.0).abs() < slack, "log={log} bin {c}: {total}");
            }
        }
    }

    #[test]
    fn an_even_field_has_no_ripple() {
        // Counts in proportion to each bin's area on the picture.
        for log in [false, true] {
            let map = ScopeMap::new(512, log);
            let edge = |c: usize| {
                scope_radius(scope_chroma(c as f64 / SCOPE_CHROMA_BINS as f64, true), log) * 256.0
            };
            let even: Vec<f64> = (0..SCOPE_BINS)
                .map(|i| {
                    let c = i % SCOPE_CHROMA_BINS;
                    PI * (edge(c + 1).powi(2) - edge(c).powi(2)) / SCOPE_HUE_BINS as f64
                })
                .collect();
            let d = map.density(&even);
            for (i, t) in map.taps.iter().enumerate() {
                let (x, y) = ((i % 512) as f64 - 255.5, (i / 512) as f64 - 255.5);
                if t.cover > 0.0 && x.hypot(y) < 240.0 {
                    assert!((d[i] - 1.0).abs() < 0.05, "log={log} at {x}, {y}: {}", d[i]);
                }
            }
        }
    }

    #[test]
    fn no_counts_draw_nothing() {
        let map = ScopeMap::new(32, true);
        let color = vec![200u8; 32 * 32 * 3];
        let image = map.image(&vec![0.0; SCOPE_BINS], &color, &color);
        assert!(image.iter().all(|&v| v == 0));
    }
}
