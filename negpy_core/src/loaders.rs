//! Ports of the pixel work in negpy/infrastructure/loaders.

use rayon::prelude::*;

use crate::stats::np_percentiles_f64;

/// `normalize_linear`: each channel of a float32 image with `c` channels stretched from its
/// 0.2nd to its 99.8th percentile (float64 bounds) onto 0..1 in float64, clipped and rounded to
/// float32 once. A flat channel divides by 1.
pub fn normalize_linear(lin: &[f32], c: usize, dst: &mut [f32]) {
    let bounds: Vec<(f64, f64)> = (0..c)
        .into_par_iter()
        .map(|ch| {
            let v: Vec<f32> = lin.iter().skip(ch).step_by(c).copied().collect();
            let [lo, hi] = np_percentiles_f64(&v, &[0.2, 99.8])[..] else {
                unreachable!()
            };
            let denom = hi - lo;
            (lo, if denom > 0.0 { denom } else { 1.0 })
        })
        .collect();
    dst.par_chunks_mut(c * 4096)
        .zip(lin.par_chunks(c * 4096))
        .for_each(|(d, s)| {
            for (d, s) in d.chunks_mut(c).zip(s.chunks(c)) {
                for ch in 0..c {
                    let (lo, denom) = bounds[ch];
                    d[ch] = ((s[ch] as f64 - lo) / denom).clamp(0.0, 1.0) as f32;
                }
            }
        });
}

/// The photosite levels of one RAW in sensor counts, for each of red, green and blue.
#[derive(Clone, Copy)]
pub struct BinLevels {
    /// The black level that comes off each photosite.
    pub black: [f32; 3],
    /// The highest count after the black level comes off, where a photosite clips.
    pub ceiling: [f32; 3],
    /// Output levels per count.
    pub scale: [f32; 3],
}

/// One RGB pixel per 3x3 block of an X-Trans mosaic with rows of `w` photosites: the mean of the
/// block's photosites of each color, rounded to uint16. `pattern` is the 6x6 CFA from the first
/// photosite (R = 0, G = 1, B = 2), and each of its 3x3 blocks holds every color. Photosites past
/// the last whole block are not read.
pub fn xtrans_third(
    mosaic: &[u16],
    w: usize,
    pattern: &[[u8; 6]; 6],
    levels: BinLevels,
    dst: &mut [u16],
) {
    let BinLevels {
        black,
        ceiling,
        scale,
    } = levels;
    let cols = w / 3;
    dst.par_chunks_mut(cols * 3)
        .zip(mosaic.par_chunks(w * 3))
        .enumerate()
        .for_each_init(Vec::new, move |levels, (row, (d, block_rows))| {
            let mut lines = block_rows.chunks_exact(w);
            let (Some(a), Some(b), Some(c)) = (lines.next(), lines.next(), lines.next()) else {
                return;
            };
            let top = row % 2 * 3;
            // The colors and the output gain of the two blocks that alternate along this row.
            let blocks = [0, 3].map(|left| {
                let mut colors = [0usize; 9];
                let mut count = [0f32; 3];
                for (i, color) in colors.iter_mut().enumerate() {
                    *color = pattern[top + i / 3][left + i % 3] as usize;
                    count[*color] += 1.0;
                }
                let gain: [f32; 3] = std::array::from_fn(|k| scale[k] / count[k]);
                (colors, gain)
            });
            levels.resize(d.len(), 0f32);
            for (col, (((out, a), b), c)) in levels
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(a.as_chunks::<3>().0)
                .zip(b.as_chunks::<3>().0)
                .zip(c.as_chunks::<3>().0)
                .enumerate()
            {
                let (colors, gain) = &blocks[col % 2];
                let mut sum = [0f32; 3];
                for (&v, &k) in a.iter().chain(b).chain(c).zip(colors) {
                    sum[k] += (v as f32 - black[k]).clamp(0.0, ceiling[k]);
                }
                for k in 0..3 {
                    out[k] = sum[k] * gain[k];
                }
            }
            // A pass of its own, so that it vectorizes. Added to 2^23, a level rounds ties to even
            // into the low mantissa bits.
            for (out, &level) in d.iter_mut().zip(levels.iter()) {
                *out = (level.clamp(0.0, 65535.0) + 8388608.0).to_bits() as u16;
            }
        });
}

/// `np.clip(px.astype(np.float32) * scale, 0, 1)` of 4-channel pixels, split into the RGB
/// pixels and a plane of the fourth channel.
pub fn split_rgb_ir<T: Copy + Into<f32> + Sync>(
    src: &[T],
    scale: f32,
    rgb: &mut [f32],
    ir: &mut [f32],
) {
    const BLOCK: usize = 1 << 14;
    rgb.par_chunks_mut(3 * BLOCK)
        .zip(ir.par_chunks_mut(BLOCK))
        .zip(src.par_chunks(4 * BLOCK))
        .for_each(move |((r, i), s)| {
            let unit = |v: T| (v.into() * scale).clamp(0.0, 1.0);
            for ((r, i), p) in r
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(i)
                .zip(s.as_chunks::<4>().0)
            {
                *r = [unit(p[0]), unit(p[1]), unit(p[2])];
                *i = unit(p[3]);
            }
        });
}

/// `np.clip((v - black) / denom, 0, 1)` of RGB pixels in float64, rounded to float32 once.
/// With `lut`, each value is first `lut[int(clip(v, 0, len(lut) - 1))]`.
pub fn levels_to_unit<T: Copy + Into<f64> + Sync>(
    src: &[T],
    lut: Option<&[f64]>,
    black: [f64; 3],
    denom: [f64; 3],
    dst: &mut [f32],
) {
    let unit = move |v: f64, c: usize| ((v - black[c]) / denom[c]).clamp(0.0, 1.0) as f32;
    let (d, s) = (dst.as_chunks_mut::<3>().0, src.as_chunks::<3>().0);
    match lut {
        Some(lut) => {
            let top = (lut.len() - 1) as f64;
            crate::par_zip(d, s, move |d, p| {
                for c in 0..3 {
                    d[c] = unit(lut[p[c].into().clamp(0.0, top) as usize], c);
                }
            });
        }
        None => crate::par_zip(d, s, move |d, p| {
            for c in 0..3 {
                d[c] = unit(p[c].into(), c);
            }
        }),
    }
}

/// The tile levels of `_stream_linearraw_preview`: the first three of `cn` channels as
/// `np.clip((v - black) / denom, 0, 1)` in float32. With `lut`, each value is first
/// `lut[min(v, len(lut) - 1)]`.
pub fn tile_levels<T: Copy + Into<f64> + Sync>(
    src: &[T],
    cn: usize,
    lut: Option<&[f32]>,
    black: [f32; 3],
    denom: [f32; 3],
    dst: &mut [f32],
) {
    const BLOCK: usize = 1 << 12;
    let top = lut.map_or(0.0, |t| (t.len() - 1) as f64);
    dst.par_chunks_mut(3 * BLOCK)
        .zip(src.par_chunks(cn * BLOCK))
        .for_each(move |(d, s)| {
            for (d, p) in d.as_chunks_mut::<3>().0.iter_mut().zip(s.chunks_exact(cn)) {
                for c in 0..3 {
                    let v: f64 = p[c].into();
                    let level = match lut {
                        Some(t) => t[v.min(top) as usize],
                        None => v as f32,
                    };
                    d[c] = ((level - black[c]) / denom[c]).clamp(0.0, 1.0);
                }
            }
        });
}

/// `curves[k][px[k]]` of the first three channels of `c`-channel pixels; `curves` holds three
/// rows of `n` values, and every sample is below `n`.
pub fn decode_curves_int<T: Copy + Into<usize> + Sync>(
    src: &[T],
    c: usize,
    curves: &[f32],
    n: usize,
    dst: &mut [f32],
) {
    const BLOCK: usize = 1 << 14;
    dst.par_chunks_mut(3 * BLOCK)
        .zip(src.par_chunks(c * BLOCK))
        .for_each(move |(d, s)| {
            for (d, p) in d.as_chunks_mut::<3>().0.iter_mut().zip(s.chunks_exact(c)) {
                *d = std::array::from_fn(|k| curves[k * n + p[k].into()]);
            }
        });
}

/// `np.interp(x, xp, fp)` in float64 of float32 `xp` (strictly increasing) and `fp`: the ends
/// hold, a sample on a knot takes its value, else slope * (x - xp[j]) + fp[j]. A NaN stays NaN.
#[inline(always)]
fn interp(x: f32, xp: &[f32], fp: &[f32]) -> f32 {
    let last = xp.len() - 1;
    if x.is_nan() {
        return x;
    }
    if x < xp[0] {
        return fp[0];
    }
    if x >= xp[last] {
        return fp[last];
    }
    let mut j = ((x - xp[0]) / (xp[last] - xp[0]) * last as f32) as usize;
    j = j.min(last - 1);
    while xp[j] > x {
        j -= 1;
    }
    while xp[j + 1] <= x {
        j += 1;
    }
    if xp[j] == x {
        return fp[j];
    }
    let (x0, x1, f0, f1) = (
        xp[j] as f64,
        xp[j + 1] as f64,
        fp[j] as f64,
        fp[j + 1] as f64,
    );
    ((f1 - f0) / (x1 - x0) * (x as f64 - x0) + f0) as f32
}

/// `np.interp(px[k], grid, curves[k])` of the first three channels of `c`-channel float32 pixels.
pub fn decode_curves_f32(src: &[f32], c: usize, grid: &[f32], curves: &[f32], dst: &mut [f32]) {
    const BLOCK: usize = 1 << 14;
    let n = grid.len();
    dst.par_chunks_mut(3 * BLOCK)
        .zip(src.par_chunks(c * BLOCK))
        .for_each(move |(d, s)| {
            for (d, p) in d.as_chunks_mut::<3>().0.iter_mut().zip(s.chunks_exact(c)) {
                *d = std::array::from_fn(|k| interp(p[k], grid, &curves[k * n..(k + 1) * n]));
            }
        });
}

#[inline(always)]
fn clip_unit(v: f32) -> f32 {
    let m = if v.is_nan() || v > 0.0 { v } else { 0.0 };
    if m.is_nan() || m < 1.0 { m } else { 1.0 }
}

#[inline(always)]
fn nan_min(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.min(b)
    }
}

#[inline(always)]
fn nan_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.max(b)
    }
}

/// `_into_gamut` of RGB pixels that are not all in 0..1: each pixel moves toward its luminance
/// `clip(y)` by the largest step that fits 0..1.
pub fn into_gamut(src: &[f32], y: &[f32], dst: &mut [f32]) {
    const BLOCK: usize = 1 << 14;
    dst.par_chunks_mut(3 * BLOCK)
        .zip(src.par_chunks(3 * BLOCK))
        .zip(y.par_chunks(BLOCK))
        .for_each(move |((d, s), y)| {
            for ((d, &[r, g, b]), &y) in d
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(s.as_chunks::<3>().0)
                .zip(y)
            {
                let y = clip_unit(y);
                let lo = nan_min(nan_min(r, g), b);
                let hi = nan_max(nan_max(r, g), b);
                let t_lo = if lo < 0.0 { y / (y - lo) } else { 1.0 };
                let t_hi = if hi > 1.0 { (1.0 - y) / (hi - y) } else { 1.0 };
                let t = if t_lo.is_nan() || t_hi.is_nan() {
                    0.0
                } else {
                    t_lo.min(t_hi).clamp(0.0, 1.0)
                };
                *d = [r, g, b].map(|v| clip_unit(y + t * (v - y)));
            }
        });
}

/// One scanline of an SGI LogLuv32 RLE strip from `pos`: four byte planes, high byte first,
/// each in packets (`c >= 128`: a run of `c - 126` copies of the next byte; else `c` literal
/// bytes). Truncated data leaves the rest of the scanline 0. Returns where the next one starts.
/// Without `row` it only walks the packets of a scanline of `n` pixels.
fn sgilog_scanline(src: &[u8], mut pos: usize, n: usize, mut row: Option<&mut [u32]>) -> usize {
    for shift in [24, 16, 8, 0] {
        let mut i = 0;
        while i < n && pos < src.len() {
            let cnt = src[pos] as usize;
            if cnt >= 128 {
                let Some(&b) = src.get(pos + 1) else { break };
                let seg = (cnt - 126).min(n - i);
                if let Some(r) = row.as_deref_mut() {
                    let v = (b as u32) << shift;
                    r[i..i + seg].iter_mut().for_each(|p| *p |= v);
                }
                pos += 2;
                i += seg;
            } else {
                pos += 1;
                let seg = cnt.min(n - i).min(src.len() - pos);
                if let Some(r) = row.as_deref_mut() {
                    for (p, &b) in r[i..i + seg].iter_mut().zip(&src[pos..pos + seg]) {
                        *p |= (b as u32) << shift;
                    }
                }
                pos += seg;
                i += seg;
            }
        }
    }
    pos
}

/// An SGI LogLuv32 RLE strip into `dst`, one scanline of `width` pixels after another (the
/// last one may be shorter). `width` is not 0. A first pass finds where each scanline starts,
/// so the scanlines decode in parallel.
pub fn decode_sgilog32(src: &[u8], width: usize, dst: &mut [u32]) {
    let mut starts = Vec::with_capacity(dst.len().div_ceil(width));
    let mut pos = 0;
    for row in dst.chunks(width) {
        starts.push(pos);
        pos = sgilog_scanline(src, pos, row.len(), None);
    }
    dst.par_chunks_mut(width)
        .zip(starts)
        .for_each(move |(row, pos)| {
            row.fill(0);
            sgilog_scanline(src, pos, row.len(), Some(row));
        });
}

/// LogLuv pixels to linear RGB through per-code tables: luminance `y[(p >> shift) & (len - 1)]`,
/// X and Z as that luminance times `x[k]` and `z[k]` for `k = p & (len - 1)`, then the row-major
/// 3x3 `m` times XYZ in float64, summed left to right and rounded to float32 once. A pixel
/// whose luminance is not above 0 is black. Both table lengths are powers of two.
pub fn logluv_to_rgb(
    src: &[u32],
    y: &[f64],
    shift: u32,
    x: &[f64],
    z: &[f64],
    m: [f64; 9],
    dst: &mut [f32],
) {
    let (ly, lc) = (y.len() - 1, x.len() - 1);
    crate::par_zip(dst.as_chunks_mut::<3>().0, src, move |d, &p| {
        let l = y[(p >> shift) as usize & ly];
        let k = p as usize & lc;
        *d = if l > 0.0 {
            let xyz = [x[k] * l, l, z[k] * l];
            std::array::from_fn(|r| {
                (m[3 * r] * xyz[0] + m[3 * r + 1] * xyz[1] + m[3 * r + 2] * xyz[2]) as f32
            })
        } else {
            [0.0; 3]
        };
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_channel_maps_to_zero() {
        let lin: Vec<f32> = (0..3000)
            .map(|i| if i % 3 == 1 { 5.0 } else { (i / 3) as f32 })
            .collect();
        let mut out = vec![0f32; lin.len()];
        normalize_linear(&lin, 3, &mut out);
        assert!(out.iter().skip(1).step_by(3).all(|&v| v == 0.0));
        assert_eq!(out[0], 0.0);
        assert_eq!(out[2997], 1.0);
    }

    #[test]
    fn xtrans_blocks_average_each_color_and_skip_the_rest() {
        let pattern = [
            [1, 1, 0, 1, 1, 2],
            [1, 1, 2, 1, 1, 0],
            [2, 0, 1, 0, 2, 1],
            [1, 1, 2, 1, 1, 0],
            [1, 1, 0, 1, 1, 2],
            [0, 2, 1, 2, 0, 1],
        ];
        let (w, h) = (8, 7);
        // Red is over its ceiling and blue is below black. The photosites past the last whole block
        // hold a value that no mean gives.
        let mosaic: Vec<u16> = (0..w * h)
            .map(|i| {
                let (y, x) = (i / w, i % w);
                match pattern[y % 6][x % 6] {
                    _ if y >= 6 || x >= 6 => 9999,
                    0 => 5000,
                    1 => 200,
                    _ => 50,
                }
            })
            .collect();
        let levels = BinLevels {
            black: [100.0; 3],
            ceiling: [1000.0; 3],
            scale: [10.0, 2.0, 1.0],
        };
        let mut out = vec![0u16; (h / 3) * (w / 3) * 3];
        xtrans_third(&mosaic, w, &pattern, levels, &mut out);
        assert_eq!(out, [10000, 200, 0].repeat(4));
    }

    #[test]
    fn levels_index_the_table_and_clip() {
        let src: [u16; 6] = [0, 5, 9, 1, 2, 3];
        let lut = [0.0, 10.0, 20.0, 30.0];
        let mut out = [0f32; 6];
        levels_to_unit(&src, Some(&lut), [10.0; 3], [20.0; 3], &mut out);
        assert_eq!(out, [0.0, 1.0, 1.0, 0.0, 0.5, 1.0]);
    }

    #[test]
    fn interp_holds_the_ends_and_the_knots() {
        let (xp, fp) = ([0.0, 0.5, 1.0], [1.0, 3.0, 7.0]);
        let at = |x: f32| interp(x, &xp, &fp);
        assert_eq!(
            [
                at(-1.0),
                at(0.0),
                at(0.25),
                at(0.5),
                at(0.75),
                at(1.0),
                at(2.0)
            ],
            [1.0, 1.0, 2.0, 3.0, 5.0, 7.0, 7.0]
        );
        assert!(at(f32::NAN).is_nan());
    }
}
