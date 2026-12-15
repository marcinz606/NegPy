//! The two float32 planes a preview load makes from a uint16 RGB decode, in one pass over it:
//! the area-averaged preview, and the min-pooled plane dust detection reads. Both equal the
//! separate steps (`uint16_to_float32`, `morphology_ex`, `resize_area`, `area_rows`) to the bit,
//! without the float32 copy of the full frame those need.

use multiversion::multiversion;
use rayon::prelude::*;

use crate::{morph, resize};

/// How one plane's rows come from the source rows, as `resize_area` does it.
enum Shrink {
    /// Each output row is a weighted sum of source rows, each shrunk across first.
    Rows {
        /// Source rows and their weights, for each output row.
        down: Vec<Vec<(usize, f32)>>,
        across: Across,
    },
    /// A whole ratio on both axes: the mean of each `sx` x `sy` cell.
    Cells { sx: usize, sy: usize },
}

enum Across {
    Taps(Taps),
    Whole(usize),
}

/// Fills `area` with `resize_area(float32(src))` and `low` with the same of `src` eroded by the
/// `k` x `k` ellipse. `src` is `h` x `w` RGB; both outputs are `dh` x `dw` RGB. `blocks` gives
/// `low` the passes of `_erode_resize_bounded`: each row across, then `resize::area_rows`.
///
/// None, with the outputs untouched, if an axis grows or is empty.
pub fn preview_planes(
    src: &[u16],
    (h, w): (usize, usize),
    (dh, dw): (usize, usize),
    k: usize,
    blocks: bool,
    area: &mut [f32],
    low: &mut [f32],
) -> Option<()> {
    if dh == 0 || dw == 0 || dh > h || dw > w {
        return None;
    }
    let (len, out_len) = (w * 3, dw * 3);
    assert!(src.len() == h * len && area.len() == dh * out_len && low.len() == area.len());
    let taps = || Across::Taps(Taps::new(&resize::area_taps(w, dw), w));
    let whole = (resize::whole_ratio(w, dw), resize::whole_ratio(h, dh));
    let plain = || match whole {
        (Some(sx), Some(sy)) => Shrink::Cells { sx, sy },
        _ => Shrink::Rows {
            down: resize::area_taps(h, dh),
            across: taps(),
        },
    };
    let area_shrink = plain();
    let low_shrink = if blocks {
        let scale = h as f64 / dh as f64;
        Shrink::Rows {
            down: (0..dh)
                .map(|dy| resize::area_row_weights(dy, scale, h).collect())
                .collect(),
            across: whole.0.map_or_else(taps, Across::Whole),
        }
    } else {
        plain()
    };
    let reach = (k / 2) as isize;
    // The ellipse's cells as (row, column) offsets.
    let cells: Vec<(isize, isize)> = morph::ellipse_kernel(k, k)
        .iter()
        .enumerate()
        .filter(|&(_, &on)| on != 0)
        .map(|(i, _)| ((i / k) as isize - reach, (i % k) as isize - reach))
        .collect();
    let row = |y: usize| &src[y * len..][..len];
    let tall = |shrink: &Shrink| match shrink {
        Shrink::Rows { .. } => 1,
        Shrink::Cells { sy, .. } => *sy,
    };
    let rows_held = tall(&area_shrink).max(tall(&low_shrink));

    // A block of output rows, so neighbours share the source row on their boundary.
    let block = dh.div_ceil(4 * rayon::current_num_threads()).max(8);
    area.par_chunks_mut(block * out_len)
        .zip(low.par_chunks_mut(block * out_len))
        .enumerate()
        .for_each(|(b, (area, low))| {
            // One value of padding lets `Taps::shrink` read four at a time.
            let mut wide = vec![0f32; rows_held * len + 1];
            let mut eroded = vec![0u16; len];
            let mut last = [(); 2].map(|_| (usize::MAX, vec![0f32; out_len]));
            let [last_area, last_low] = &mut last;
            let rows = area
                .chunks_exact_mut(out_len)
                .zip(low.chunks_exact_mut(out_len));
            for (i, (area, low)) in rows.enumerate() {
                let dy = b * block + i;
                area_shrink.row(dy, len, area, last_area, &mut wide, |y, out| {
                    to_float(row(y), out);
                });
                low_shrink.row(dy, len, low, last_low, &mut wide, |y, out| {
                    eroded.fill(u16::MAX);
                    for &(dy, dx) in &cells {
                        // Cells outside the image take no part.
                        if let Some(y) = y.checked_add_signed(dy).filter(|&y| y < h) {
                            min_shifted(row(y), dx * 3, &mut eroded);
                        }
                    }
                    to_float(&eroded, out);
                });
            }
        });
    Some(())
}

impl Shrink {
    /// Output row `dy`, from the source rows `read` writes in float32 (`len` values each) into
    /// `wide`.
    fn row(
        &self,
        dy: usize,
        len: usize,
        out: &mut [f32],
        last: &mut (usize, Vec<f32>),
        wide: &mut [f32],
        mut read: impl FnMut(usize, &mut [f32]),
    ) {
        match self {
            Shrink::Rows { down, across } => sum_rows(&down[dy], out, last, |y, out| {
                read(y, &mut wide[..len]);
                match across {
                    Across::Taps(taps) => shrink_row(&wide[..len + 1], taps, out),
                    Across::Whole(sx) => mean_cells(&wide[..len], len, (*sx, 1), out),
                }
            }),
            Shrink::Cells { sx, sy } => {
                for (j, wide) in wide.chunks_exact_mut(len).take(*sy).enumerate() {
                    read(dy * sy + j, wide);
                }
                mean_cells(&wide[..len * sy], len, (*sx, *sy), out);
            }
        }
    }
}

/// One output row of `resize::resize_area`'s whole ratios, from its `sy` source rows: each cell
/// summed row by row, four values at a time, then scaled.
fn mean_cells(rows: &[f32], len: usize, (sx, sy): (usize, usize), out: &mut [f32]) {
    let offsets: Vec<usize> = (0..sy)
        .flat_map(|y| (0..sx).map(move |x| y * len + x * 3))
        .collect();
    let scale = 1.0f32 / (sx * sy) as f32;
    let (fours, rest) = offsets.as_chunks::<4>();
    for (dx, o) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let cell = &rows[dx * sx * 3..];
        for (c, o) in o.iter_mut().enumerate() {
            let cell = &cell[c..];
            let mut sum = 0f32;
            for &[i, j, k, l] in fours {
                sum += ((cell[i] + cell[j]) + cell[k]) + cell[l];
            }
            for &i in rest {
                sum += cell[i];
            }
            *o = sum * scale;
        }
    }
}

/// `out` = the weighted sum of horizontally resized source rows, in order. `last` keeps the
/// latest one `make` filled, as the next output row often starts with it.
fn sum_rows(
    taps: &[(usize, f32)],
    out: &mut [f32],
    last: &mut (usize, Vec<f32>),
    mut make: impl FnMut(usize, &mut [f32]),
) {
    for (i, &(y, weight)) in taps.iter().enumerate() {
        if last.0 != y {
            make(y, &mut last.1);
            last.0 = y;
        }
        let vals = out.iter_mut().zip(&last.1);
        if i == 0 {
            vals.for_each(|(o, v)| *o = weight * v);
        } else {
            vals.for_each(|(o, v)| *o += weight * v);
        }
    }
}

/// `convert::uint16_to_float32` of a row. The float32 quotient equals its float64 product for
/// every uint16 (tested below).
#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2+fma",
    "aarch64+neon"
))]
fn to_float(src: &[u16], out: &mut [f32]) {
    for (o, &v) in out.iter_mut().zip(src) {
        *o = v as f32 / 65535.0;
    }
}

/// `out[i] = min(out[i], src[i + shift])` where `src` has that value.
#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2+fma",
    "aarch64+neon"
))]
fn min_shifted(src: &[u16], shift: isize, out: &mut [u16]) {
    let n = shift.unsigned_abs().min(src.len());
    let (src, out) = if shift >= 0 {
        (&src[n..], out)
    } else {
        (src, &mut out[n..])
    };
    for (o, &v) in out.iter_mut().zip(src) {
        *o = (*o).min(v);
    }
}

/// The horizontal taps, the same number for every output pixel: short ones are padded with zero
/// weights, which add nothing.
struct Taps {
    per_pixel: usize,
    /// The first value of each output pixel's taps in a row.
    start: Vec<usize>,
    weight: Vec<f32>,
}

impl Taps {
    fn new(tab: &[Vec<(usize, f32)>], w: usize) -> Self {
        let per_pixel = tab.iter().map(Vec::len).max().unwrap_or(0);
        let mut start = Vec::with_capacity(tab.len());
        let mut weight = vec![0f32; tab.len() * per_pixel];
        for (taps, weight) in tab.iter().zip(weight.chunks_mut(per_pixel.max(1))) {
            let first = taps[0].0.min(w - per_pixel);
            start.push(first * 3);
            for &(x, a) in taps {
                weight[x - first] = a;
            }
        }
        Self {
            per_pixel,
            start,
            weight,
        }
    }
}

/// One row's horizontal INTER_AREA pass. `row` has one value more than its pixels.
#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2+fma",
    "aarch64+neon"
))]
fn shrink_row(row: &[f32], taps: &Taps, out: &mut [f32]) {
    let n = taps.per_pixel;
    let pixels = out.as_chunks_mut::<3>().0.iter_mut();
    for ((o, &start), weights) in pixels.zip(&taps.start).zip(taps.weight.chunks_exact(n)) {
        let vals = &row[start..start + n * 3 + 1];
        let mut acc = [0f32; 4];
        for (i, &a) in weights.iter().enumerate() {
            let v: &[f32; 4] = vals[i * 3..i * 3 + 4].try_into().unwrap();
            for (acc, v) in acc.iter_mut().zip(v) {
                *acc += v * a;
            }
        }
        *o = [acc[0], acc[1], acc[2]];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert;

    #[test]
    fn float_quotient_equals_the_product() {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let (mut a, mut b) = (vec![0f32; all.len()], vec![0f32; all.len()]);
        convert::uint16_to_float32(&all, &mut a);
        to_float(&all, &mut b);
        assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}
