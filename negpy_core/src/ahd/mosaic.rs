//! The mosaic AHD starts from: black level subtracted, white balance applied. Also LibRaw's
//! half-size image, which is that mosaic with each 2x2 cell made one pixel.

use rayon::prelude::*;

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
    let lit = out
        .par_chunks_mut(width)
        .enumerate()
        .map(|(row, out)| {
            let src = &sensor[(top + row) * stride + left..][..width];
            let c = pattern[row & 1].map(usize::from);
            scale_row(src, out, c.map(|c| black[c]), c.map(|c| gains[c]))
        })
        .reduce(|| false, |a, b| a | b);
    lit.then_some(out)
}

/// Fills `out` with LibRaw's `half_size` image, `width.div_ceil(2)` pixels per row: the mosaic `from_sensor`
/// makes, with each 2x2 cell as one pixel and its two greens averaged, rounded down. At an odd
/// edge the colours a cell lacks count as 0, as they do in LibRaw.
///
/// `pattern` must be a standard Bayer cell. False if no pixel is above black: `out` is then
/// not LibRaw's image.
pub fn half_size(
    sensor: &[u16],
    window: Window,
    pattern: [[u8; 2]; 2],
    black: [u16; 4],
    gains: [f32; 4],
    out: &mut [[u16; 3]],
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
    out.par_chunks_mut(half_width)
        .enumerate()
        .map_init(
            || [(); 2].map(|_| vec![[0u16; 2]; half_width]),
            |rows, (half_row, out)| {
                let mut lit = false;
                for (k, scaled) in rows.iter_mut().enumerate() {
                    let row = half_row * 2 + k;
                    if row == height {
                        scaled.fill([0; 2]);
                        break;
                    }
                    let src = &sensor[(top + row) * stride + left..][..width];
                    let c = pattern[k].map(usize::from);
                    // An odd row leaves the last value at the 0 it was created with.
                    let scaled = &mut scaled.as_flattened_mut()[..width];
                    lit |= scale_row(src, scaled, c.map(|c| black[c]), c.map(|c| gains[c]));
                }
                let (red, blue) = (&rows[red_row], &rows[1 - red_row]);
                if red_col == 0 {
                    bin_row::<0, 1>(red, blue, out);
                } else {
                    bin_row::<1, 0>(red, blue, out);
                }
                lit
            },
        )
        .reduce(|| false, |a, b| a | b)
}

/// One half-size row from the row pairs with red and with blue. Red is in column `R` of its
/// pairs and blue in column `B`, the other one; the rest are greens.
fn bin_row<const R: usize, const B: usize>(
    red: &[[u16; 2]],
    blue: &[[u16; 2]],
    out: &mut [[u16; 3]],
) {
    for ((o, r), b) in out.iter_mut().zip(red).zip(blue) {
        let green = (r[B] as u32 + b[R] as u32) >> 1;
        *o = [r[R], green as u16, b[B]];
    }
}

/// One row, whose even and odd pixels have the two black levels and gains. True if any pixel is
/// above black.
fn scale_row(src: &[u16], out: &mut [u16], black: [u16; 2], gain: [f32; 2]) -> bool {
    let scale = |v: u16, k: usize| {
        let v = v.saturating_sub(black[k]);
        // Clamped before the cast, so it truncates in range.
        (v, (v as f32 * gain[k]).min(65535.0) as i32 as u16)
    };
    let mut any = 0;
    let (pairs, last) = src.as_chunks::<2>();
    let (out_pairs, out_last) = out.as_chunks_mut::<2>();
    for (o, s) in out_pairs.iter_mut().zip(pairs) {
        let (a, b) = (scale(s[0], 0), scale(s[1], 1));
        any |= a.0 | b.0;
        *o = [a.1, b.1];
    }
    if let ([o], [s]) = (out_last, last) {
        let a = scale(*s, 0);
        any |= a.0;
        *o = a.1;
    }
    any != 0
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
            let cells = &cells[row / 2 * cell_width..][..cell_width];
            let c = pattern[row & 1].map(usize::from);
            for (o, cell) in out.chunks_mut(2).zip(cells) {
                for (o, c) in o.iter_mut().zip(c) {
                    *o = cell[c];
                }
            }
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
    fn half_size_bins_cells() {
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
            assert!(half_size(&sensor, w, pattern, [10; 4], gains, &mut out));
            assert_eq!(out, want, "{pattern:?}");
        }
        let pattern = [[0, 1], [3, 2]];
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
