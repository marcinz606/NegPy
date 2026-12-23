//! The mosaic AHD starts from: black level subtracted, white balance applied. Also LibRaw's
//! half-size image, which is that mosaic with each 2x2 cell made one pixel.

use multiversion::multiversion;
use rayon::prelude::*;

use super::Sample;

/// The visible image inside a sensor readout of `stride` values per row.
#[derive(Clone, Copy)]
pub struct Window {
    pub stride: usize,
    pub top: usize,
    pub left: usize,
    pub width: usize,
    pub height: usize,
}

/// The white balance gain of each colour index, as scale_colors() computes it without highlight
/// recovery: `multipliers` over their smallest, times 65535 over the white level (`maximum`,
/// above black).
pub fn gains(mut multipliers: [f32; 4], maximum: u32) -> [f32; 4] {
    if multipliers[1] == 0.0 {
        multipliers[1] = 1.0;
    }
    if multipliers[3] == 0.0 {
        multipliers[3] = multipliers[1];
    }
    let min = multipliers.into_iter().fold(f32::INFINITY, f32::min);
    if min as f64 > 0.00001 && maximum > 0 {
        multipliers.map(|m| m / min * 65535.0 / maximum as f32)
    } else {
        [1.0; 4]
    }
}

/// Subtract `black` (clamped at 0), multiply by `gain`, truncate and clip to 65535. Returns
/// `(above_black, scaled)`.
///
/// On AArch64 `fcvtzs` saturates in hardware; elsewhere adding `2^23` in float32 avoids the
/// saturating `as i32` cast that keeps LLVM from vectorizing x86 loops, and a product past an int
/// gives 0, as it does in LibRaw there (`to_int`).
#[inline(always)]
#[allow(clippy::manual_clamp)] // max/min drop NaN to 0 without clamp's NaN branch
pub(super) fn scale_one(v: u16, black: u16, gain: f32) -> (u16, u16) {
    let d = v.saturating_sub(black);
    #[cfg(target_arch = "aarch64")]
    let scaled = (d as f32 * gain).min(65535.0) as i32 as u16;
    #[cfg(not(target_arch = "aarch64"))]
    let scaled = {
        let v = d as f32 * gain;
        let v = if v < 2_147_483_648.0 { v } else { 0.0 };
        (v.max(0.0).min(65535.0).trunc() + 8_388_608.0).to_bits() as u16
    };
    (d, scaled)
}

/// The mosaic from sensor values, as LibRaw's copy_bayer() and scale_colors() make it: the
/// colour's black level subtracted (not below 0), its gain applied, the result truncated and
/// clipped to 65535. `pattern[row & 1][col & 1]` is the colour index of a visible pixel.
///
/// None if no pixel is above black: LibRaw then takes another path.
pub fn from_sensor(
    sensor: &[u16],
    window: Window,
    pattern: [[u8; 2]; 2],
    black: [u16; 4],
    gains: [f32; 4],
) -> Option<Vec<u16>> {
    let Window {
        stride,
        top,
        left,
        width,
        height,
    } = window;
    assert!(left + width <= stride && (top + height) * stride <= sensor.len());
    let mut out = vec![0u16; width * height];
    let block_rows = 16;
    let lit = out
        .par_chunks_mut(block_rows * width)
        .enumerate()
        .map(|(chunk, out)| {
            let row0 = chunk * block_rows;
            let mut lit = false;
            for (dr, out_row) in out.chunks_exact_mut(width).enumerate() {
                let row = row0 + dr;
                let src = &sensor[(top + row) * stride + left..][..width];
                let c = pattern[row & 1].map(usize::from);
                lit |= scale_row::<false>(src, out_row, c.map(|c| black[c]), c.map(|c| gains[c])).0;
            }
            lit
        })
        .reduce(|| false, |a, b| a | b);
    lit.then_some(out)
}

/// Fills `out` with LibRaw's `half_size` image, `width.div_ceil(2)` pixels per row: the mosaic
/// `from_sensor` makes, with each 2x2 cell as one pixel and its two greens averaged, rounded
/// down. At an odd edge the colours a cell lacks count as 0, as they do in LibRaw.
///
/// `pattern` must be a standard Bayer cell. False if no pixel is above black: `out` is then
/// not LibRaw's image.
pub fn half_size<P: Sample>(
    sensor: &[u16],
    window: Window,
    pattern: [[u8; 2]; 2],
    black: [u16; 4],
    gains: [f32; 4],
    out: &mut [P],
) -> bool {
    half_size_checked(sensor, window, pattern, black, gains, false, out)
}

/// `half_size`, also returning false when `reject_zero` is set and any visible sensor pixel is 0
/// (Panasonic `.rw2`, where LibRaw runs `remove_zeroes` first).
pub fn half_size_checked<P: Sample>(
    sensor: &[u16],
    window: Window,
    pattern: [[u8; 2]; 2],
    black: [u16; 4],
    gains: [f32; 4],
    reject_zero: bool,
    out: &mut [P],
) -> bool {
    let Window {
        stride,
        top,
        left,
        width,
        height,
    } = window;
    assert!(left + width <= stride && (top + height) * stride <= sensor.len());
    let half_width = width.div_ceil(2);
    let red_row = pattern[1].contains(&0) as usize;
    let red_col = (pattern[red_row][1] == 0) as usize;
    assert_eq!(out.len(), half_width * height.div_ceil(2));

    let c0 = pattern[0].map(usize::from);
    let c1 = pattern[1].map(usize::from);
    let b0 = c0.map(|c| black[c]);
    let b1 = c1.map(|c| black[c]);
    let g0 = c0.map(|c| gains[c]);
    let g1 = c1.map(|c| gains[c]);

    let block_half_rows = 16;
    let (lit, zero) = out
        .par_chunks_mut(block_half_rows * half_width)
        .enumerate()
        .map(|(chunk, chunk_out)| {
            let hr0 = chunk * block_half_rows;
            let (mut lit, mut zero) = (false, false);
            for (dhr, out_row) in chunk_out.chunks_exact_mut(half_width).enumerate() {
                let row0 = (hr0 + dhr) * 2;
                let row1 = row0 + 1;
                let s0 = &sensor[(top + row0) * stride + left..][..width];
                let (row_lit, row_zero) = if row1 < height {
                    let s1 = &sensor[(top + row1) * stride + left..][..width];
                    let (rs, bs, rb, bb, rg, bg) = if red_row == 0 {
                        (s0, s1, b0, b1, g0, g1)
                    } else {
                        (s1, s0, b1, b0, g1, g0)
                    };
                    match (red_col == 0, reject_zero) {
                        (true, false) => {
                            bin_pair_row::<0, false, P>(rs, bs, rb, bb, rg, bg, out_row)
                        }
                        (false, false) => {
                            bin_pair_row::<1, false, P>(rs, bs, rb, bb, rg, bg, out_row)
                        }
                        (true, true) => bin_pair_row::<0, true, P>(rs, bs, rb, bb, rg, bg, out_row),
                        (false, true) => {
                            bin_pair_row::<1, true, P>(rs, bs, rb, bb, rg, bg, out_row)
                        }
                    }
                } else {
                    bin_odd_last_row(s0, b0, g0, red_row == 0, red_col, reject_zero, out_row)
                };
                lit |= row_lit;
                zero |= row_zero;
            }
            (lit, zero)
        })
        .reduce(|| (false, false), |a, b| (a.0 | b.0, a.1 | b.1));
    lit && !zero
}

/// Scales and bins one pair of full-width rows (the row containing red and the row containing
/// blue) directly into `out`, without an intermediate row buffer.
#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2+fma",
    "aarch64+neon"
))]
fn bin_pair_row<const R_COL: usize, const REJECT_ZERO: bool, P: Sample>(
    red_src: &[u16],
    blue_src: &[u16],
    red_black: [u16; 2],
    blue_black: [u16; 2],
    red_gain: [f32; 2],
    blue_gain: [f32; 2],
    out: &mut [P],
) -> (bool, bool) {
    let (r_pairs, r_last) = red_src.as_chunks::<2>();
    let (b_pairs, b_last) = blue_src.as_chunks::<2>();
    let mut any = 0u16;
    let mut zero = false;
    for ((o, r), b) in out.iter_mut().zip(r_pairs).zip(b_pairs) {
        if REJECT_ZERO {
            zero |= r[0] == 0 || r[1] == 0 || b[0] == 0 || b[1] == 0;
        }
        let r0 = scale_one(r[0], red_black[0], red_gain[0]);
        let r1 = scale_one(r[1], red_black[1], red_gain[1]);
        let b0 = scale_one(b[0], blue_black[0], blue_gain[0]);
        let b1 = scale_one(b[1], blue_black[1], blue_gain[1]);
        any |= r0.0 | r1.0 | b0.0 | b1.0;
        let (red, g1, g2, blue) = if R_COL == 0 {
            (r0.1, r1.1, b0.1, b1.1)
        } else {
            (r1.1, r0.1, b1.1, b0.1)
        };
        let green = ((g1 as u32 + g2 as u32) >> 1) as u16;
        *o = P::from_rgb([red, green, blue]);
    }
    if let ([r], [b], Some(o)) = (r_last, b_last, out.get_mut(r_pairs.len())) {
        if REJECT_ZERO {
            zero |= *r == 0 || *b == 0;
        }
        let r0 = scale_one(*r, red_black[0], red_gain[0]);
        let b0 = scale_one(*b, blue_black[0], blue_gain[0]);
        any |= r0.0 | b0.0;
        let rgb = if R_COL == 0 {
            [r0.1, b0.1 >> 1, 0]
        } else {
            [0, r0.1 >> 1, b0.1]
        };
        *o = P::from_rgb(rgb);
    }
    (any != 0, zero)
}

/// Final half-row when `height` is odd: the missing second row contributes 0 to its channels.
fn bin_odd_last_row<P: Sample>(
    src0: &[u16],
    black0: [u16; 2],
    gain0: [f32; 2],
    is_red_row: bool,
    red_col: usize,
    reject_zero: bool,
    out: &mut [P],
) -> (bool, bool) {
    let (pairs, last) = src0.as_chunks::<2>();
    let mut any = 0u16;
    let mut zero = false;
    for (o, s) in out.iter_mut().zip(pairs) {
        if reject_zero {
            zero |= s[0] == 0 || s[1] == 0;
        }
        let a0 = scale_one(s[0], black0[0], gain0[0]);
        let a1 = scale_one(s[1], black0[1], gain0[1]);
        any |= a0.0 | a1.0;
        let rgb = match (is_red_row, red_col == 0) {
            (true, true) => [a0.1, a1.1 >> 1, 0],
            (true, false) => [a1.1, a0.1 >> 1, 0],
            (false, true) => [0, a0.1 >> 1, a1.1],
            (false, false) => [0, a1.1 >> 1, a0.1],
        };
        *o = P::from_rgb(rgb);
    }
    if let ([s], Some(o)) = (last, out.get_mut(pairs.len())) {
        if reject_zero {
            zero |= *s == 0;
        }
        let a0 = scale_one(*s, black0[0], gain0[0]);
        any |= a0.0;
        let rgb = match (is_red_row, red_col == 0) {
            (true, true) => [a0.1, 0, 0],
            (true, false) => [0, a0.1 >> 1, 0],
            (false, true) => [0, a0.1 >> 1, 0],
            (false, false) => [0, 0, a0.1],
        };
        *o = P::from_rgb(rgb);
    }
    (any != 0, zero)
}

/// Scales one row segment, whose even and odd pixels have the two black levels and gains.
/// Returns `(any_above_black, any_zero_when_checked)`.
#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2+fma",
    "aarch64+neon"
))]
pub(super) fn scale_row<const REJECT_ZERO: bool>(
    src: &[u16],
    out: &mut [u16],
    black: [u16; 2],
    gain: [f32; 2],
) -> (bool, bool) {
    let mut any = 0u16;
    let mut zero = false;
    let (pairs, last) = src.as_chunks::<2>();
    let (out_pairs, out_last) = out.as_chunks_mut::<2>();
    for (o, s) in out_pairs.iter_mut().zip(pairs) {
        if REJECT_ZERO {
            zero |= s[0] == 0 || s[1] == 0;
        }
        let (a, b) = (
            scale_one(s[0], black[0], gain[0]),
            scale_one(s[1], black[1], gain[1]),
        );
        any |= a.0 | b.0;
        *o = [a.1, b.1];
    }
    if let ([o], [s]) = (out_last, last) {
        if REJECT_ZERO {
            zero |= *s == 0;
        }
        let a = scale_one(*s, black[0], gain[0]);
        any |= a.0;
        *o = a.1;
    }
    (any != 0, zero)
}

/// Unpacks one even-aligned row segment of 2x2 `cells` into `out`.
pub(super) fn unfold_cells_row(row_cells: &[[u16; 4]], c: [usize; 2], out: &mut [u16]) {
    let (pairs, last) = out.as_chunks_mut::<2>();
    for (o, cell) in pairs.iter_mut().zip(row_cells) {
        *o = [cell[c[0]], cell[c[1]]];
    }
    if let ([o], Some(cell)) = (last, row_cells.get(pairs.len())) {
        *o = cell[c[0]];
    }
}

/// The mosaic from 2x2 cells, `width.div_ceil(2)` per row, each holding its value of every
/// colour index.
pub fn from_cells(
    cells: &[[u16; 4]],
    width: usize,
    height: usize,
    pattern: [[u8; 2]; 2],
) -> Vec<u16> {
    let cell_width = width.div_ceil(2);
    assert_eq!(cells.len(), cell_width * height.div_ceil(2));
    let mut out = vec![0u16; width * height];
    out.par_chunks_mut(width)
        .enumerate()
        .for_each(|(row, out)| {
            let row_cells = &cells[row / 2 * cell_width..][..cell_width];
            let c = pattern[row & 1].map(usize::from);
            unfold_cells_row(row_cells, c, out);
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensor_values_scale_and_clip() {
        // 5 x 2 visible pixels inside a 7-wide readout, at (1, 1); colours 0 1 / 3 2.
        let mut sensor = vec![9999u16; 21];
        sensor[8..13].copy_from_slice(&[90, 100, 101, 300, 60000]);
        sensor[15..20].copy_from_slice(&[100, 110, 100, 120, 100]);
        let w = Window {
            stride: 7,
            top: 1,
            left: 1,
            width: 5,
            height: 2,
        };
        let got = from_sensor(
            &sensor,
            w,
            [[0, 1], [3, 2]],
            [100, 50, 110, 0],
            [2.5, 1.0, 3.0, 4.0],
        );
        assert_eq!(got.unwrap(), [0, 50, 2, 250, 65535, 400, 0, 400, 30, 400]);
        let dark = from_sensor(&sensor, w, [[0, 1], [3, 2]], [60000; 4], [1.0; 4]);
        assert_eq!(dark, None);
    }

    #[test]
    fn scaling_truncates_and_clips_like_libraw() {
        // The last gains push values past an int, where processors differ.
        for g in [0.17f32, 1.0, 2.3456, 15.9999, 65535.0, 4e5, f32::MAX] {
            for d in (0u16..=65535).step_by(13) {
                let want = super::super::clip(super::super::to_int(d as f32 * g)) as u16;
                assert_eq!(scale_one(d, 0, g).1, want, "d={d} g={g}");
            }
        }
    }

    #[test]
    fn half_size_bins_cells_and_rejects_zeros_when_asked() {
        // 3 x 3 visible pixels at (0, 1) of a 4-wide readout, in all four Bayer cells. The
        // values are 1-9 above a black level of 10, and the gains tell the colours apart.
        let sensor = [0, 11, 12, 13, 0, 14, 15, 16, 0, 17, 18, 19];
        let w = Window {
            stride: 4,
            top: 0,
            left: 1,
            width: 3,
            height: 3,
        };
        let gains = [1.0, 10.0, 100.0, 1000.0];
        let mut out = [[7u16; 3]; 4];
        type Case = ([[u8; 2]; 2], [[u16; 3]; 4]);
        let cases: [Case; 4] = [
            (
                [[0, 1], [3, 2]],
                [[1, 2010, 500], [3, 3000, 0], [7, 40, 0], [9, 0, 0]],
            ),
            (
                [[2, 1], [3, 0]],
                [[5, 2010, 100], [0, 3000, 300], [0, 40, 700], [0, 0, 900]],
            ),
            (
                [[1, 0], [2, 3]],
                [[2, 2505, 400], [0, 15, 600], [8, 35, 0], [0, 45, 0]],
            ),
            (
                [[1, 2], [0, 3]],
                [[4, 2505, 200], [6, 15, 0], [0, 35, 800], [0, 45, 0]],
            ),
        ];
        for (pattern, want) in cases {
            assert!(half_size_checked(
                &sensor, w, pattern, [10; 4], gains, true, &mut out
            ));
            assert_eq!(out, want, "{pattern:?}");
            let mut out_f32 = [[0.0f32; 3]; 4];
            assert!(half_size(&sensor, w, pattern, [10; 4], gains, &mut out_f32));
            let want_f32 = want.map(|px| px.map(|v| (v as f32 as f64 * (1.0 / 65535.0)) as f32));
            assert_eq!(out_f32, want_f32);
        }
        // Zero in the non-visible margin (column 0) was ignored above; a zero inside the visible
        // window is rejected only when `reject_zero` is true.
        let pattern = [[0, 1], [3, 2]];
        for at in [1, 2, 3, 5, 6, 7, 9, 10, 11] {
            let mut with_zero = sensor;
            with_zero[at] = 0;
            assert!(half_size_checked(
                &with_zero, w, pattern, [10; 4], gains, false, &mut out
            ));
            assert!(
                !half_size_checked(&with_zero, w, pattern, [10; 4], gains, true, &mut out),
                "zero at {at}"
            );
        }
        assert!(!half_size(&sensor, w, pattern, [19; 4], gains, &mut out));
    }

    #[test]
    fn missing_greens_take_defaults() {
        assert_eq!(gains([2.0, 1.0, 1.5, 0.0], 65535), [2.0, 1.0, 1.5, 1.0]);
        assert_eq!(gains([2.0, 0.0, 4.0, 0.0], 65535), [2.0, 1.0, 4.0, 1.0]);
        assert_eq!(gains([2.0, 1.0, 1.5, 0.0], 0), [1.0; 4]);
    }

    #[test]
    fn cells_unfold_to_pixels() {
        let cells = [[1, 2, 3, 4], [5, 6, 7, 8]];
        assert_eq!(
            from_cells(&cells, 3, 2, [[0, 1], [3, 2]]),
            [1, 2, 5, 4, 3, 8]
        );
        assert_eq!(from_cells(&cells, 3, 1, [[2, 3], [1, 0]]), [3, 4, 7]);
    }
}
