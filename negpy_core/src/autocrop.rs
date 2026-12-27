//! The profile reads of negpy/features/geometry/batch_autocrop.py and the occupancy window of
//! geometry/logic.py.

use crate::filter::{Border, gaussian_blur, sep_filter2d};
use crate::stats::{median_f64, np_median, np_percentiles};

/// `round` of a float64 as Python rounds it: ties to even.
fn py_round(v: f64) -> i64 {
    v.round_ties_even() as i64
}

/// Least-squares line through the points, as `skew::polyfit1`.
fn polyfit1(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (&x, &y) in xs.iter().zip(ys) {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx) * (x - mx);
    }
    let slope = sxy / sxx;
    (slope, my - slope * mx)
}

/// `_top_edge_slope(lum, roi)`: the residual tilt of the film box's top edge in degrees, from
/// the strongest vertical gradient per column near it; None when unreadable.
pub fn top_edge_slope(
    lum: &[f32],
    (h, w): (usize, usize),
    (y1, x1, x2): (i64, i64, i64),
) -> Option<f64> {
    let (left, right) = (x1 + 20, x2 - 20);
    let columns: Vec<i64> = (left..right).step_by(3).collect();
    let min_points = 20i64.max(py_round((right - left) as f64 * 0.08)) as usize;
    if columns.len() < min_points {
        return None;
    }
    let radius = 12i64.max(py_round(h as f64 * 0.035));
    let (low, high) = (
        (y1 - radius).max(0) as usize,
        (y1 + radius).min(h as i64) as usize,
    );
    if high < low + 4 {
        return None;
    }
    // The blur and the 3-tap derivative reach 7 rows; a slab 8 rows wider reads like the frame.
    let (s0, s1) = (low.saturating_sub(8), (high + 8).min(h));
    let slab = &lum[s0 * w..s1 * w];
    let rows = s1 - s0;
    let mut blur = vec![0f32; slab.len()];
    gaussian_blur(
        slab,
        &mut blur,
        (rows, w, 1),
        (0, 0),
        (1.5, 0.0),
        Border::Reflect101,
    )?;
    let mut grad = vec![0f32; slab.len()];
    sep_filter2d(
        &blur,
        &mut grad,
        (rows, w, 1),
        (&[1.0, 2.0, 1.0], &[-1.0, 0.0, 1.0]),
        Border::Reflect101,
    )?;
    let at = |y: usize, x: i64| grad[(y - s0) * w + x as usize].abs();
    let mut band = Vec::with_capacity((high - low) * columns.len());
    let mut peaks = Vec::with_capacity(columns.len());
    let mut strength = Vec::with_capacity(columns.len());
    for y in low..high {
        band.extend(columns.iter().map(|&x| at(y, x)));
    }
    for (j, _) in columns.iter().enumerate() {
        let (mut best, mut row) = (f32::NEG_INFINITY, 0usize);
        for (i, y) in (low..high).enumerate() {
            let v = band[i * columns.len() + j];
            if v > best {
                best = v;
                row = y;
            }
        }
        peaks.push(row as f64);
        strength.push(best);
    }
    let med_strength = np_median(&mut strength.clone()) as f64;
    if med_strength < 1e-6f64.max(3.0 * np_median(&mut band) as f64) {
        return None;
    }
    let bar = np_percentiles(&strength, &[60.0])?[0];
    let (mut xs, mut ys): (Vec<f64>, Vec<f64>) = columns
        .iter()
        .zip(&peaks)
        .zip(&strength)
        .filter(|&(_, &s)| s >= bar)
        .map(|((&x, &y), _)| (x as f64, y))
        .unzip();
    if xs.len() < min_points {
        return None;
    }
    let mut residuals = Vec::new();
    let mut slope = 0.0;
    for _ in 0..5 {
        let intercept;
        (slope, intercept) = polyfit1(&xs, &ys);
        residuals = xs
            .iter()
            .zip(&ys)
            .map(|(&x, &y)| (y - (slope * x + intercept)).abs())
            .collect();
        let bar = 2f64.max(median_f64(&mut residuals.clone()) * 2.5);
        let keep: Vec<bool> = residuals.iter().map(|&r| r <= bar).collect();
        let kept = keep.iter().filter(|&&k| k).count();
        if kept == keep.len() || kept < min_points {
            break;
        }
        (xs, ys) = (0..xs.len())
            .filter(|&i| keep[i])
            .map(|i| (xs[i], ys[i]))
            .unzip();
    }
    if median_f64(&mut residuals) > 2.0 {
        return None;
    }
    Some(slope.atan().to_degrees())
}

/// The roll template fields `_rect_from_edge_profile` reads.
pub struct Template {
    pub center_x: f64,
    pub width: f64,
    pub fallback_width: f64,
    pub top: f64,
    pub height: f64,
    pub center_mad: f64,
    pub width_mad: f64,
}

const MIN_PROFILE_CONTRAST: f64 = 0.06;
/// How near the roll's film width a pair of edge-profile peaks must span before their
/// agreement replaces raw peak strength.
const EDGE_PAIR_WIDTH_TOL: f64 = 0.02;

fn clamp_rect((x1, y1, x2, y2): (f64, f64, f64, f64)) -> (f64, f64, f64, f64) {
    let c = |v: f64| v.clamp(0.0, 1.0);
    let (x1, x2) = (c(x1).min(c(x2)), c(x1).max(c(x2)));
    let (y1, y2) = (c(y1).min(c(y2)), c(y1).max(c(y2)));
    (x1, y1, x2, y2)
}

/// `_peak_near`: the strongest profile sample within `radius` of `expected`, as (position, value).
fn peak_near(profile: &[f32], expected: f64, radius: f64) -> (f64, f64) {
    let n = profile.len();
    if n == 0 {
        return (expected, 0.0);
    }
    let center = py_round(expected * (n - 1) as f64);
    let half = 2i64.max(py_round(radius * n as f64));
    let (lo, hi) = ((center - half).max(0), (center + half + 1).min(n as i64));
    if hi <= lo {
        return (expected, 0.0);
    }
    let local = &profile[lo as usize..hi as usize];
    // np.argmax: the first NaN, else the first maximum.
    let offset = local.iter().position(|v| v.is_nan()).unwrap_or_else(|| {
        local
            .iter()
            .enumerate()
            .fold(0, |b, (i, &v)| if v > local[b] { i } else { b })
    });
    let idx = lo as usize + offset;
    (idx as f64 / 1usize.max(n - 1) as f64, local[offset] as f64)
}

/// `_rect_from_edge_profile`: a film box from the frame's vertical-edge profile at the edges the
/// roll expects, or None when the profile cannot place one.
pub fn rect_from_edge_profile(
    profile: &[f32],
    contrast: f64,
    t: &Template,
) -> Option<(f64, f64, f64, f64)> {
    if contrast < MIN_PROFILE_CONTRAST
        || profile.len() < 8
        || !profile.iter().any(|v| v.is_finite())
    {
        return None;
    }
    let q = np_percentiles(profile, &[50.0, 99.5, 70.0, 90.0])?;
    let (baseline_level, peak_level) = (q[0] as f64, q[1] as f64);
    if peak_level - baseline_level < 0.20 || peak_level < 1.35 * baseline_level.max(0.05) {
        return None;
    }
    let radius = 0.045f64.max(4.0 * t.center_mad + 2.0 * t.width_mad);
    let (left, left_strength) = peak_near(profile, t.center_x - t.width * 0.5, radius);
    let (right, right_strength) = peak_near(profile, t.center_x + t.width * 0.5, radius);
    let baseline = q[2] as f64;
    let spread = (q[3] - q[0]) as f64;
    let threshold = 0.24f64.max(baseline + 0.55 * spread);
    let (mut left_ok, mut right_ok) = (left_strength >= threshold, right_strength >= threshold);
    if !(left_ok && right_ok) && ((right - left) - t.width).abs() <= EDGE_PAIR_WIDTH_TOL {
        (left_ok, right_ok) = (true, true);
    }
    let (x1, x2) = if left_ok && right_ok {
        if right - left < 0.65 * t.width || right - left > 1.35 * t.fallback_width {
            return None;
        }
        (left, right)
    } else if left_ok && left_strength >= threshold + 0.12 {
        (left, left + t.fallback_width)
    } else if right_ok && right_strength >= threshold + 0.12 {
        (right - t.fallback_width, right)
    } else {
        return None;
    };
    Some(clamp_rect((x1, t.top, x2, t.top + t.height)))
}

/// `_place_window_by_occupancy`: the start, in input pixels, of the `target_len` window within
/// [start, end) that holds the most occupancy (detection pixels, `scale` = detection/input).
/// Ties go to the centered position.
pub fn place_window_by_occupancy(
    start: i64,
    end: i64,
    target_len: f64,
    occupancy: &[f32],
    scale: f64,
) -> i64 {
    let d_start = py_round(start as f64 * scale).max(0);
    let d_end = py_round(end as f64 * scale).min(occupancy.len() as i64);
    let d_len = py_round(target_len * scale).max(1);
    if d_len >= d_end - d_start {
        return start;
    }
    let mut cs = vec![0f64];
    let mut sum = 0f64;
    for &v in &occupancy[d_start as usize..d_end as usize] {
        sum += v as f64;
        cs.push(sum);
    }
    let n_pos = ((d_end - d_start) - d_len + 1) as usize;
    let d_len = d_len as usize;
    let scores: Vec<f64> = (0..n_pos).map(|i| cs[i + d_len] - cs[i]).collect();
    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max) - 1e-9;
    let centered = ((d_end - d_start) as f64 - d_len as f64) / 2.0;
    let k = (0..n_pos)
        .filter(|&i| scores[i] >= top)
        .fold(None::<usize>, |b, i| match b {
            Some(j) if (j as f64 - centered).abs() <= (i as f64 - centered).abs() => Some(j),
            _ => Some(i),
        })
        .unwrap_or(0);
    let new_start = py_round((d_start as f64 + k as f64) / scale);
    (start.max(new_start) as f64).min(end as f64 - target_len) as i64
}

// Periodic perforation (sprocket-hole) band detection along the outer film rails.
// A 35mm full-frame rail puts ~8 perforations across the frame (pitch ~12.5% of width,
// hole width ~5.2%, duty cycle ~0.42); half-frame doubles the pitch (~24%), XPan/panoramic
// and multi-frame strips halve it (~6%). All share regular spacing, uniform hole widths,
// bare-light brightness above the film bridges between them, and termination inside the
// outer margin of the scan.
const SPROCKET_MAX_DEPTH: f64 = 0.16;
const SPROCKET_MAX_START: f64 = 0.06;
const SPROCKET_MIN_HOLE_LUMA: f32 = 0.78;
const SPROCKET_MIN_CONTRAST: f32 = 0.10;
const SPROCKET_MIN_RUNS: usize = 3;
const SPROCKET_MIN_PITCH: f64 = 0.045;
const SPROCKET_MAX_PITCH: f64 = 0.28;
const SPROCKET_MAX_PITCH_MAD: f64 = 0.16;
const SPROCKET_MIN_DUTY: f64 = 0.16;
const SPROCKET_MAX_DUTY: f64 = 0.74;
const SPROCKET_MAX_WIDTH_MAD: f64 = 0.38;
const SPROCKET_MAX_MID_RAMP: f64 = 0.25;
const SPROCKET_MIN_EDGE_SLOPE: f64 = 0.08;
const SPROCKET_RAMP_PAD_PX: i64 = 2;

/// Detected periodic sprocket perforation bands on `(top, bottom, left, right)` of a box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SprocketBands {
    /// Pixel inset from each side (top, bottom, left, right) past the detected sprocket row;
    /// 0 on any side with no periodic perforations.
    pub insets: [i64; 4],
    /// Deskew angle in degrees (additive fine_rotation convention) fitted to the inner edges
    /// of the detected perforations, or None when too few holes support a straight line fit.
    pub rail_angle: Option<f64>,
    /// Median luminance of the unexposed film bridges horizontally between detected holes,
    /// or None when no sprocket band was detected.
    pub bridge_luma: Option<f32>,
}

struct SideSprocket {
    inset: i64,
    /// Fitted `(angle_deg, hole_count, span_fraction)` in fine_rotation sign convention.
    angle: Option<(f64, usize, f64)>,
    bridge: f32,
}

/// Theil-Sen line fit (slope, intercept, median residual) for a small set of points.
fn theil_sen_fit(xs: &[f64], ys: &[f64]) -> Option<(f64, f64, f64)> {
    let n = xs.len();
    if n < 3 {
        return None;
    }
    let mut slopes = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = xs[j] - xs[i];
            if dx.abs() > 1e-6 {
                slopes.push((ys[j] - ys[i]) / dx);
            }
        }
    }
    if slopes.is_empty() {
        return None;
    }
    let slope = median_f64(&mut slopes);
    let mut intercepts: Vec<f64> = xs.iter().zip(ys).map(|(&x, &y)| y - slope * x).collect();
    let intercept = median_f64(&mut intercepts);
    let mut residuals: Vec<f64> = xs
        .iter()
        .zip(ys)
        .map(|(&x, &y)| (y - (slope * x + intercept)).abs())
        .collect();
    let mad = median_f64(&mut residuals);
    Some((slope, intercept, mad))
}

/// Analyze one oriented side strip (`depth_limit` rows moving inward x `along` columns).
/// `angle_sign` maps `d(r)/d(c)` into NegPy's `fine_rotation` correction sign.
fn detect_side_sprockets(
    strip: &[f32],
    depth_limit: usize,
    along: usize,
    extent: usize,
    angle_sign: f64,
) -> Option<SideSprocket> {
    if depth_limit < 6 || along < 48 || extent < 32 {
        return None;
    }

    // Step 1: Find peak bare-light hole luminance across the outer band.
    let mut hole_level = 0.0f32;
    let mut row_p98 = vec![0.0f32; depth_limit];
    for r in 0..depth_limit {
        let row = &strip[r * along..(r + 1) * along];
        if let Some(q) = np_percentiles(row, &[98.0]) {
            row_p98[r] = q[0];
            if q[0].is_finite() && q[0] > hole_level {
                hole_level = q[0];
            }
        }
    }
    if hole_level < SPROCKET_MIN_HOLE_LUMA {
        return None;
    }

    // Step 2: Estimate film-bridge luminance from non-hole pixels in candidate hole rows.
    let bright_cut = 0.85 * hole_level;
    let min_row_hits = ((0.03 * along as f64).ceil() as usize).max(3);
    let mut non_hole_all = Vec::new();
    let mut non_hole_lit = Vec::new();
    for r in 0..depth_limit {
        if row_p98[r] < bright_cut {
            continue;
        }
        let row = &strip[r * along..(r + 1) * along];
        let hits = row.iter().filter(|&&v| v >= bright_cut).count();
        if hits < min_row_hits {
            continue;
        }
        for &v in row {
            if v.is_finite() && v < bright_cut {
                non_hole_all.push(v);
                if v >= 0.05 {
                    non_hole_lit.push(v);
                }
            }
        }
    }
    if non_hole_all.len() < along / 4 {
        return None;
    }
    // Prefer lit film bridges when present (skips opaque holder mask on tilted scans),
    // but keep dark bridges on black-border slides where < 15% of non-hole pixels are >= 0.05.
    let bridge_level = if non_hole_lit.len() * 20 >= non_hole_all.len() * 3 {
        np_median(&mut non_hole_lit)
    } else {
        np_median(&mut non_hole_all)
    };
    if !bridge_level.is_finite() || hole_level - bridge_level < SPROCKET_MIN_CONTRAST {
        return None;
    }
    let hole_thr = (0.75 * hole_level).max(bridge_level + 0.55 * (hole_level - bridge_level));

    // Mask out columns that stay bright across >75% of depth_limit (such as a vertical scanner
    // bed beside a film strip or a persistent edge light leak), which are not sprocket holes.
    let mut active_col = vec![true; along];
    let mut active_count = 0usize;
    for c in 0..along {
        let mut bright_rows = 0usize;
        for r in 0..depth_limit {
            if strip[r * along + c] >= hole_thr {
                bright_rows += 1;
            }
        }
        if bright_rows * 4 > depth_limit * 3 {
            active_col[c] = false;
        } else {
            active_count += 1;
        }
    }
    if active_count * 2 < along {
        return None;
    }

    // Step 3: Locate the outermost contiguous row band containing bright hole pixels.
    let max_start = py_round(SPROCKET_MAX_START * extent as f64).max(2) as usize;
    let row_hit_on = ((0.02 * active_count as f64).ceil() as usize).max(3);
    let row_counts: Vec<usize> = (0..depth_limit)
        .map(|r| {
            let row = &strip[r * along..(r + 1) * along];
            row.iter()
                .enumerate()
                .filter(|&(c, &v)| active_col[c] && v >= hole_thr)
                .count()
        })
        .collect();

    let r_start = (0..=max_start.min(depth_limit - 1)).find(|&r| row_counts[r] >= row_hit_on)?;
    let peak_hits = row_counts[r_start..depth_limit]
        .iter()
        .copied()
        .max()
        .unwrap_or(row_hit_on);
    let row_hit_off = (((0.012 * active_count as f64).ceil() as usize).max(2))
        .max((0.12 * peak_hits as f64).ceil() as usize);
    let mut r_end = r_start + 1;
    let mut quiet = 0usize;
    for (r, &cnt) in row_counts
        .iter()
        .enumerate()
        .take(depth_limit)
        .skip(r_start + 1)
    {
        if cnt >= row_hit_off {
            r_end = r + 1;
            quiet = 0;
        } else {
            quiet += 1;
            if quiet >= 3 {
                break;
            }
        }
    }
    // Band must be at least 2 rows tall and terminate clearly inside the search margin
    // (a bright sky or clear base extending into the picture never terminates here).
    if r_end - r_start < 2 || r_end + 2 >= depth_limit {
        return None;
    }

    // Verify rows immediately inside r_end are below hole_thr (exited perforations into rebate).
    let check_hi = (r_end + 3).min(depth_limit);
    let mut after_vals = Vec::with_capacity((check_hi - r_end) * active_count);
    for r in r_end..check_hi {
        for c in 0..along {
            if active_col[c] {
                after_vals.push(strip[r * along + c]);
            }
        }
    }
    if after_vals.is_empty() || np_median(&mut after_vals) >= hole_thr {
        return None;
    }

    // Step 4: Project [r_start, r_end) onto columns and extract discrete bright hole runs.
    let mut col_hole = vec![false; along];
    let min_col_rows = ((r_end - r_start) / 8).max(1);
    for c in 0..along {
        if !active_col[c] {
            continue;
        }
        let mut cnt = 0usize;
        for r in r_start..r_end {
            if strip[r * along + c] >= hole_thr {
                cnt += 1;
            }
        }
        col_hole[c] = cnt >= min_col_rows;
    }
    // Bridge 1-2 px dust/noise pinholes inside a perforation run.
    let mut smoothed = col_hole.clone();
    for c in 1..along.saturating_sub(1) {
        if !col_hole[c] && col_hole[c - 1] && col_hole[c + 1] {
            smoothed[c] = true;
        }
    }
    for c in 2..along.saturating_sub(2) {
        if !smoothed[c] && !smoothed[c + 1] && smoothed[c - 1] && smoothed[c + 2] {
            smoothed[c] = true;
            smoothed[c + 1] = true;
        }
    }

    let min_w = (0.012 * along as f64).max(3.0) as usize;
    let max_w = (0.14 * along as f64).max(8.0) as usize;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut c = 0usize;
    while c < along {
        if !smoothed[c] {
            c += 1;
            continue;
        }
        let s = c;
        while c < along && smoothed[c] {
            c += 1;
        }
        let e = c;
        let len = e - s;
        // Edge-clipped holes may be narrower than min_w, so accept them down to 2 px
        // only when they touch an endpoint; interior holes must sit in [min_w, max_w].
        let touches_edge = s == 0 || e == along;
        if len <= max_w && (len >= min_w || (touches_edge && len >= 2)) {
            runs.push((s, e));
        }
    }
    if runs.len() < SPROCKET_MIN_RUNS {
        return None;
    }

    // Step 5: Verify strict periodicity (pitch, width regularity, and duty cycle).
    let interior: Vec<(usize, usize)> = runs
        .iter()
        .copied()
        .filter(|&(s, e)| s > 0 && e < along)
        .collect();
    let pitch_runs = if interior.len() >= SPROCKET_MIN_RUNS {
        &interior
    } else {
        &runs
    };
    let centers: Vec<f64> = pitch_runs
        .iter()
        .map(|&(s, e)| 0.5 * (s as f64 + e as f64))
        .collect();
    let diffs: Vec<f64> = centers.windows(2).map(|w| w[1] - w[0]).collect();
    if diffs.len() < 2 {
        return None;
    }
    let pitch = median_f64(&mut diffs.clone());
    let pitch_frac = pitch / along as f64;
    if !(SPROCKET_MIN_PITCH..=SPROCKET_MAX_PITCH).contains(&pitch_frac) {
        return None;
    }
    // Allow an occasional occluded/missing hole (2x pitch), but require >= 2 unit-pitch steps
    // and tight periodicity across all gaps.
    let mut norm_errs = Vec::with_capacity(diffs.len());
    let mut unit_steps = 0usize;
    for &d in &diffs {
        let mult = (d / pitch).round().clamp(1.0, 2.0);
        if (mult - 1.0).abs() < 0.1 {
            unit_steps += 1;
        }
        norm_errs.push((d / mult - pitch).abs() / pitch);
    }
    if unit_steps < 2 || median_f64(&mut norm_errs) > SPROCKET_MAX_PITCH_MAD {
        return None;
    }

    // Check interior hole widths and duty cycle (rejects random uneven bright patches).
    let width_src = if interior.len() >= 2 {
        &interior
    } else {
        &runs
    };
    let widths: Vec<f64> = width_src.iter().map(|&(s, e)| (e - s) as f64).collect();
    let med_w = median_f64(&mut widths.clone());
    let duty = med_w / pitch;
    if !(SPROCKET_MIN_DUTY..=SPROCKET_MAX_DUTY).contains(&duty) {
        return None;
    }
    let mut w_errs: Vec<f64> = widths
        .iter()
        .map(|&w| (w - med_w).abs() / med_w.max(1.0))
        .collect();
    if median_f64(&mut w_errs) > SPROCKET_MAX_WIDTH_MAD {
        return None;
    }

    // Step 5b: Verify sharp bimodal die-cut transitions (rejects smooth periodic waves
    // such as sine/cosine patterns whose transitions span many pixels in the middle ramp).
    let gap = hole_level - bridge_level;
    let ramp_lo = bridge_level + 0.25 * gap;
    let ramp_hi = hole_level - 0.25 * gap;
    let midpt = 0.5 * (hole_level + bridge_level);
    let mut active_px = 0usize;
    let mut mid_px = 0usize;
    let mut cross_slopes: Vec<f32> = Vec::new();
    for r in r_start..r_end {
        let row = &strip[r * along..(r + 1) * along];
        for c in 0..along {
            if !active_col[c] {
                continue;
            }
            let v = row[c];
            if !v.is_finite() {
                continue;
            }
            active_px += 1;
            if v > ramp_lo && v < ramp_hi {
                mid_px += 1;
            }
            if c + 1 < along && active_col[c + 1] {
                let vn = row[c + 1];
                if vn.is_finite() && (v - midpt) * (vn - midpt) <= 0.0 && (v != vn) {
                    cross_slopes.push((vn - v).abs() / gap);
                }
            }
        }
    }
    if active_px == 0 || (mid_px as f64 / active_px as f64) > SPROCKET_MAX_MID_RAMP {
        return None;
    }
    if cross_slopes.len() < 4 || (np_median(&mut cross_slopes) as f64) < SPROCKET_MIN_EDGE_SLOPE {
        return None;
    }

    // Step 6: Measure each hole's exact inner row (with sub-pixel threshold crossing in its
    // central 50% columns), and read pure film-bridge luminance between adjacent holes.
    let mut hole_xs = Vec::with_capacity(runs.len());
    let mut hole_ys = Vec::with_capacity(runs.len());
    let mut fit_xs = Vec::with_capacity(runs.len());
    let mut fit_ys = Vec::with_capacity(runs.len());
    let mut row_scratch = Vec::new();
    for &(s, e) in &runs {
        let len = e - s;
        let pad = len / 4;
        let c0 = s + pad;
        let c1 = (e - pad).max(c0 + 1);
        let span = c1 - c0;
        let mut inner = None;
        for r in (r_start..r_end).rev() {
            let hits = (c0..c1)
                .filter(|&col| strip[r * along + col] >= hole_thr)
                .count();
            if hits * 2 >= span {
                inner = Some(r);
                break;
            }
        }
        if let Some(y_in) = inner {
            let cx = 0.5 * (s as f64 + e as f64);
            let mut sub_y = (y_in + 1) as f64;
            if y_in + 1 < depth_limit {
                row_scratch.clear();
                row_scratch.extend((c0..c1).map(|col| strip[y_in * along + col]));
                let v_in = np_median(&mut row_scratch);
                row_scratch.clear();
                row_scratch.extend((c0..c1).map(|col| strip[(y_in + 1) * along + col]));
                let v_out = np_median(&mut row_scratch);
                let denom = v_in - v_out;
                if v_in.is_finite()
                    && v_out.is_finite()
                    && v_in >= hole_thr
                    && v_out < hole_thr
                    && denom > 1e-4
                {
                    let frac = ((v_in - hole_thr) / denom).clamp(0.0, 1.0) as f64;
                    sub_y = y_in as f64 + 0.5 + frac;
                }
            }
            hole_xs.push(cx);
            hole_ys.push((y_in + 1) as f64);
            // Exclude edge-clipped or frame-border-grazing holes from the rail tilt fit.
            if s > 0 && e < along && y_in >= 2 {
                fit_xs.push(cx);
                fit_ys.push(sub_y);
            }
        }
    }
    if hole_ys.len() < SPROCKET_MIN_RUNS {
        return None;
    }

    let mut bridge_samples = Vec::new();
    for pair in runs.windows(2) {
        let b0 = pair[0].1 + 2;
        let b1 = pair[1].0.saturating_sub(2);
        if b1 <= b0 {
            continue;
        }
        for r in r_start..r_end {
            for col in b0..b1 {
                let v = strip[r * along + col];
                if v.is_finite() && v < hole_thr && (bridge_level < 0.05 || v >= 0.05) {
                    bridge_samples.push(v);
                }
            }
        }
    }
    let exact_bridge = if bridge_samples.len() >= 16 {
        np_median(&mut bridge_samples)
    } else {
        bridge_level
    };

    // Use the deepest consistent hole edge + ramp padding so no corner sprocket sliver survives.
    let max_inner = hole_ys.iter().copied().fold(0.0f64, f64::max);
    let inset = (py_round(max_inner) + SPROCKET_RAMP_PAD_PX).min(depth_limit as i64);

    // Fit rail tilt angle using unclipped sub-pixel holes when >= 4 span >= 35% of the edge,
    // falling back to all detected holes otherwise.
    let (use_xs, use_ys) = if fit_xs.len() >= 4
        && (fit_xs.last().copied().unwrap_or(0.0) - fit_xs[0]) / along as f64 >= 0.35
    {
        (&fit_xs, &fit_ys)
    } else {
        (&hole_xs, &hole_ys)
    };
    let angle = if use_xs.len() >= 4 {
        let span_frac = (use_xs.last().copied().unwrap_or(0.0) - use_xs[0]) / along as f64;
        if span_frac >= 0.35 {
            theil_sen_fit(use_xs, use_ys).and_then(|(slope, _ic, mad)| {
                let deg = (angle_sign * slope).atan().to_degrees();
                if mad <= 1.8 && deg.abs() <= 8.0 {
                    Some((deg, use_xs.len(), span_frac))
                } else {
                    None
                }
            })
        } else {
            None
        }
    } else {
        None
    };

    Some(SideSprocket {
        inset,
        angle,
        bridge: exact_bridge,
    })
}

/// Detect periodic sprocket perforation bands along the outer edges of `roi` `(y1, y2, x1, x2)`
/// on an `h x w` float32 detection luminance plane.
pub fn detect_sprocket_band(
    lum: &[f32],
    (h, w): (usize, usize),
    roi: (i64, i64, i64, i64),
) -> SprocketBands {
    let empty = SprocketBands {
        insets: [0; 4],
        rail_angle: None,
        bridge_luma: None,
    };
    let y1 = roi.0.clamp(0, h as i64) as usize;
    let y2 = roi.1.clamp(0, h as i64) as usize;
    let x1 = roi.2.clamp(0, w as i64) as usize;
    let x2 = roi.3.clamp(0, w as i64) as usize;
    let bh = y2.saturating_sub(y1);
    let bw = x2.saturating_sub(x1);
    if bh < 48 || bw < 48 {
        return empty;
    }

    let depth_y = (py_round(SPROCKET_MAX_DEPTH * bh as f64).clamp(6, (bh / 4) as i64)) as usize;
    let depth_x = (py_round(SPROCKET_MAX_DEPTH * bw as f64).clamp(6, (bw / 4) as i64)) as usize;

    let mut top_strip = vec![0f32; depth_y * bw];
    let mut bot_strip = vec![0f32; depth_y * bw];
    for r in 0..depth_y {
        top_strip[r * bw..(r + 1) * bw].copy_from_slice(&lum[(y1 + r) * w + x1..(y1 + r) * w + x2]);
        bot_strip[r * bw..(r + 1) * bw]
            .copy_from_slice(&lum[(y2 - 1 - r) * w + x1..(y2 - 1 - r) * w + x2]);
    }

    let mut left_strip = vec![0f32; depth_x * bh];
    let mut right_strip = vec![0f32; depth_x * bh];
    for c in 0..bh {
        let row = &lum[(y1 + c) * w + x1..(y1 + c) * w + x2];
        for r in 0..depth_x {
            left_strip[r * bh + c] = row[r];
            right_strip[r * bh + c] = row[bw - 1 - r];
        }
    }

    let sides = [
        detect_side_sprockets(&top_strip, depth_y, bw, bh, 1.0),
        detect_side_sprockets(&bot_strip, depth_y, bw, bh, -1.0),
        detect_side_sprockets(&left_strip, depth_x, bh, bw, -1.0),
        detect_side_sprockets(&right_strip, depth_x, bh, bw, 1.0),
    ];

    let mut insets = [0i64; 4];
    let mut bridges = Vec::new();
    let mut angles: Vec<(f64, usize, f64)> = Vec::new();
    for (idx, found) in sides.iter().enumerate() {
        if let Some(s) = found {
            insets[idx] = s.inset;
            bridges.push(s.bridge);
            if let Some(a) = s.angle {
                angles.push(a);
            }
        }
    }

    // Weight rail angle by hole count * span when both opposite rails agree within 0.5 deg;
    // otherwise keep the stronger rail.
    let rail_angle = match angles.as_slice() {
        [] => None,
        [(deg, _, _)] => Some(*deg),
        _ => {
            let best = angles
                .iter()
                .max_by(|a, b| (a.1 as f64 * a.2).total_cmp(&(b.1 as f64 * b.2)))
                .copied();
            best.map(|b| {
                let close: Vec<(f64, f64)> = angles
                    .iter()
                    .filter(|a| (a.0 - b.0).abs() <= 0.5)
                    .map(|a| (a.0, a.1 as f64 * a.2))
                    .collect();
                let wsum: f64 = close.iter().map(|x| x.1).sum();
                close.iter().map(|x| x.0 * x.1).sum::<f64>() / wsum
            })
        }
    };
    let bridge_luma = if bridges.is_empty() {
        None
    } else {
        Some(np_median(&mut bridges))
    };

    SprocketBands {
        insets,
        rail_angle,
        bridge_luma,
    }
}

// Adobe RGB luma weights, matching NegPy's single luma definition everywhere.
const LUMA_R: f32 = 0.2974;
const LUMA_G: f32 = 0.6273;
const LUMA_B: f32 = 0.0753;

/// Per-row and per-column picture occupancy profiles (`[0, 1]`), plus per-side readability
/// scores immediately inside a candidate border inset.
///
/// Pixels are penalized when they read as opaque holder mask, bare light through sprocket
/// holes, or flat unexposed film base (matching the outer ring's flat RGB/luma with low local
/// spatial gradient). Works across C-41 negatives (color + luma + texture), B&W negatives
/// (luma + texture), and positive slides (dark rebate + texture).
pub fn picture_occupancy_profiles(
    rgb: &[f32],
    (h, w): (usize, usize),
    roi: (i64, i64, i64, i64),
    bridge_luma: Option<f32>,
) -> (Vec<f32>, Vec<f32>, Option<[f32; 3]>) {
    let mut row_occ = vec![0.0f32; h];
    let mut col_occ = vec![0.0f32; w];
    let y1 = roi.0.clamp(0, h as i64) as usize;
    let y2 = roi.1.clamp(0, h as i64) as usize;
    let x1 = roi.2.clamp(0, w as i64) as usize;
    let x2 = roi.3.clamp(0, w as i64) as usize;
    let bh = y2.saturating_sub(y1);
    let bw = x2.saturating_sub(x1);
    if bh < 16 || bw < 16 || rgb.len() < h * w * 3 {
        return (row_occ, col_occ, None);
    }

    // Step 1: Compute luma inside roi and normalize by P99.5 (matching `_detection_luma`)
    // so both RGB and luma sit on one exposure-independent scale.
    let mut lum = vec![0.0f32; bh * bw];
    for r in 0..bh {
        let src_row = (y1 + r) * w;
        for c in 0..bw {
            let idx = (src_row + x1 + c) * 3;
            lum[r * bw + c] = LUMA_R * rgb[idx] + LUMA_G * rgb[idx + 1] + LUMA_B * rgb[idx + 2];
        }
    }
    let scale_p995 = np_percentiles(&lum, &[99.5])
        .map(|q| q[0])
        .filter(|v| v.is_finite() && *v > 1e-6)
        .unwrap_or(1.0);
    let inv_scale = 1.0 / scale_p995;
    for v in &mut lum {
        *v *= inv_scale;
    }

    // Step 2: Estimate unexposed film-base RGB (in normalized scale) from flat pixels in the
    // outer 5% ring of roi, excluding opaque holder mask (< 0.04) and bare-light spikes.
    // On any negative film strip with lit sprocket bridges, bare light past a film edge or
    // through a hole sits clearly above bridge luminance and cannot be exposed image.
    let bare_cut = match bridge_luma {
        Some(b) if b >= 0.30 => (b + 0.14).min(1.08),
        _ => 1.08,
    };
    let ring_y = ((0.05 * bh as f64).round() as usize).clamp(3, bh / 4);
    let ring_x = ((0.05 * bw as f64).round() as usize).clamp(3, bw / 4);
    let mut brs = Vec::new();
    let mut bgs = Vec::new();
    let mut bbs = Vec::new();
    for r in 1..(bh - 1) {
        let in_y_ring = r < ring_y || r >= bh - ring_y;
        for c in 1..(bw - 1) {
            if !in_y_ring && c >= ring_x && c < bw - ring_x {
                continue;
            }
            let l = lum[r * bw + c];
            if !l.is_finite() || l < 0.04 || l > bare_cut {
                continue;
            }
            if let Some(bl) = bridge_luma
                && (l - bl).abs() > 0.12
            {
                continue;
            }
            // Local flatness: rebate has low pixel-to-pixel gradient.
            let gx = (lum[r * bw + c + 1] - lum[r * bw + c - 1]).abs();
            let gy = (lum[(r + 1) * bw + c] - lum[(r - 1) * bw + c]).abs();
            if gx.max(gy) > 0.04 {
                continue;
            }
            let idx = ((y1 + r) * w + x1 + c) * 3;
            brs.push(rgb[idx] * inv_scale);
            bgs.push(rgb[idx + 1] * inv_scale);
            bbs.push(rgb[idx + 2] * inv_scale);
        }
    }
    let base_rgb = if brs.len() >= 32 {
        Some([
            np_median(&mut brs),
            np_median(&mut bgs),
            np_median(&mut bbs),
        ])
    } else {
        None
    };
    let base_lum = base_rgb
        .map(|b| LUMA_R * b[0] + LUMA_G * b[1] + LUMA_B * b[2])
        .or(bridge_luma);
    // For negative film, film base sits clearly above the interior median (or matches a known
    // sprocket bridge on a very thin/dark frame where interior is also near base). On a
    // synthetic uniform-gray test frame with no sprockets, base_lum == pic_med so `use_base`
    // stays false and uniform content keeps occupancy 1.0.
    let mut inner_lums = Vec::with_capacity((bh / 2) * (bw / 2));
    for r in (bh / 4)..(3 * bh / 4) {
        for c in (bw / 4)..(3 * bw / 4) {
            inner_lums.push(lum[r * bw + c]);
        }
    }
    let pic_med = np_median(&mut inner_lums);
    // Unmasked or tinted-base negative stocks sit near 0.55..0.62 when bare light touches an
    // edge; dark positive slide mounts sit below 0.15.
    let min_base_lum = if bridge_luma.is_some() { 0.35 } else { 0.50 };
    let use_base = base_lum.is_some_and(|bl| {
        bl >= min_base_lum
            && (bl >= pic_med + 0.04 || (bridge_luma.is_some() && bl >= pic_med - 0.03))
    });

    // Step 3: Score every pixel's picture occupancy and accumulate row/col averages.
    let mut row_sums = vec![0.0f64; bh];
    let mut col_sums = vec![0.0f64; bw];
    for r in 0..bh {
        let r0 = r.saturating_sub(1);
        let r2 = (r + 1).min(bh - 1);
        for c in 0..bw {
            let c0 = c.saturating_sub(1);
            let c2 = (c + 1).min(bw - 1);
            let l = lum[r * bw + c];
            let gx = (lum[r * bw + c2] - lum[r * bw + c0]).abs();
            let gy = (lum[r2 * bw + c] - lum[r0 * bw + c]).abs();
            let grad = gx.max(gy);

            // Only opaque mask (< 0.015) scores 0; dense negative highlights (around 0.02..0.035)
            // remain real picture content.
            let occ = if !l.is_finite() || l < 0.015 || l > bare_cut {
                0.0f64
            } else if use_base {
                let ld = (l - base_lum.unwrap_or(0.0)).abs();
                let cd = if let Some([br, bg, bb]) = base_rgb {
                    let idx = ((y1 + r) * w + x1 + c) * 3;
                    let dr = rgb[idx] * inv_scale - br;
                    let dg = rgb[idx + 1] * inv_scale - bg;
                    let db = rgb[idx + 2] * inv_scale - bb;
                    (dr * dr + dg * dg + db * db).sqrt()
                } else {
                    ld
                };
                if cd < 0.12 && ld < 0.08 && grad < 0.045 {
                    0.05
                } else {
                    let sig = (cd / 0.24).max(ld / 0.16).max(grad / 0.09);
                    (0.05 + 0.95 * sig.clamp(0.0, 1.0)) as f64
                }
            } else {
                // Dark-border slide or no distinct bright base: penalize near-black flat border.
                if l < 0.075 && grad < 0.025 { 0.05 } else { 1.0 }
            };
            row_sums[r] += occ;
            col_sums[c] += occ;
        }
    }

    for r in 0..bh {
        row_occ[y1 + r] = (row_sums[r] / bw as f64) as f32;
    }
    for c in 0..bw {
        col_occ[x1 + c] = (col_sums[c] / bh as f64) as f32;
    }

    // Step 4: Suppress the narrow optical penumbra of an opaque film holder ramping up to
    // bright negative film base at the outer box edge. Without this, the monotonic dark-to-base
    // ramp sits at mid-luminance with high gradient and falsely scores near 1.0 occupancy.
    if use_base && let Some(bl) = base_lum {
        let low_bar = 0.35 * bl;
        let peak_bar = 0.75 * bl;
        let trim_penumbra = |profile: &[f32], max_d: usize, from_start: bool| -> usize {
            let n = profile.len();
            if n < 8 || max_d < 2 {
                return 0;
            }
            let at = |i: usize| profile[if from_start { i } else { n - 1 - i }];
            if at(0) >= low_bar {
                return 0;
            }
            let mut prev = at(0);
            let mut reached_peak = false;
            let mut end = 0usize;
            for i in 1..max_d.min(n) {
                let v = at(i);
                if v + 0.02 < prev {
                    break;
                }
                prev = prev.max(v);
                end = i + 1;
                if v >= peak_bar {
                    reached_peak = true;
                    // Continue while still rising smoothly into the base plateau.
                    if i + 1 < max_d.min(n) && at(i + 1) <= v + 0.015 {
                        break;
                    }
                }
            }
            if reached_peak { end } else { 0 }
        };

        // Sample central 60% along each orthogonal axis to avoid corner vignetting.
        let (mc0, mc1) = (bw / 5, (4 * bw / 5).max(bw / 5 + 1));
        let (mr0, mr1) = (bh / 5, (4 * bh / 5).max(bh / 5 + 1));
        let max_ry = ((0.025 * bh as f64).round() as usize).clamp(2, bh / 8);
        let max_rx = ((0.025 * bw as f64).round() as usize).clamp(2, bw / 8);

        let mut row_med = vec![0.0f32; bh];
        let mut scratch = Vec::with_capacity(mc1 - mc0);
        for (r, med_slot) in row_med.iter_mut().enumerate().take(bh) {
            if r >= max_ry && r < bh.saturating_sub(max_ry) {
                continue;
            }
            scratch.clear();
            scratch.extend_from_slice(&lum[r * bw + mc0..r * bw + mc1]);
            *med_slot = np_median(&mut scratch);
        }
        let top_p = trim_penumbra(&row_med, max_ry, true);
        let bot_p = trim_penumbra(&row_med, max_ry, false);
        for v in row_occ.iter_mut().skip(y1).take(top_p) {
            *v = 0.0;
        }
        for v in row_occ.iter_mut().skip(y2 - bot_p).take(bot_p) {
            *v = 0.0;
        }

        let mut col_med = vec![0.0f32; bw];
        let mut cscratch = Vec::with_capacity(mr1 - mr0);
        for (c, med_slot) in col_med.iter_mut().enumerate().take(bw) {
            if c >= max_rx && c < bw.saturating_sub(max_rx) {
                continue;
            }
            cscratch.clear();
            for r in mr0..mr1 {
                cscratch.push(lum[r * bw + c]);
            }
            *med_slot = np_median(&mut cscratch);
        }
        let left_p = trim_penumbra(&col_med, max_rx, true);
        let right_p = trim_penumbra(&col_med, max_rx, false);
        for v in col_occ.iter_mut().skip(x1).take(left_p) {
            *v = 0.0;
        }
        for v in col_occ.iter_mut().skip(x2 - right_p).take(right_p) {
            *v = 0.0;
        }
    }

    (row_occ, col_occ, base_rgb)
}

/// Inspect whether each side `(top, bottom, left, right)` of `roi` still sits on flat
/// border/rebate/dark-shadow immediately inward of its measured border fraction `borders`.
/// Returns a 4-element `[f32; 4]` mean picture occupancy in the `2.5%` strip just inside each
/// candidate border edge. Low occupancy (`< 0.25`) indicates the border walk stopped on the
/// holder mask or failed to find contrast against a dark shadow, so that side should abstain
/// (`NaN`) and defer to the roll template.
pub fn border_inside_occupancy(
    row_occ: &[f32],
    col_occ: &[f32],
    roi: (i64, i64, i64, i64),
    borders: [f64; 4],
) -> [f32; 4] {
    let (y1, y2, x1, x2) = (
        roi.0.clamp(0, row_occ.len() as i64) as usize,
        roi.1.clamp(0, row_occ.len() as i64) as usize,
        roi.2.clamp(0, col_occ.len() as i64) as usize,
        roi.3.clamp(0, col_occ.len() as i64) as usize,
    );
    let bh = y2.saturating_sub(y1);
    let bw = x2.saturating_sub(x1);
    if bh < 16 || bw < 16 {
        return [1.0; 4];
    }
    let mean_slice = |s: &[f32]| -> f32 {
        if s.is_empty() {
            1.0
        } else {
            s.iter().copied().sum::<f32>() / s.len() as f32
        }
    };
    // Probe a narrow immediate strip (~0.8% of the side) so a 1..1.5% rebate left inside a
    // shallow walk is not masked by bright picture further inward.
    let strip_y = ((0.008 * bh as f64).round() as usize).clamp(3, (bh / 16).max(3));
    let strip_x = ((0.008 * bw as f64).round() as usize).clamp(3, (bw / 16).max(3));

    let top_d = if borders[0].is_finite() {
        py_round(borders[0].max(0.0) * bh as f64).clamp(0, (bh - 1) as i64) as usize
    } else {
        0
    };
    let bot_d = if borders[1].is_finite() {
        py_round(borders[1].max(0.0) * bh as f64).clamp(0, (bh - 1) as i64) as usize
    } else {
        0
    };
    let left_d = if borders[2].is_finite() {
        py_round(borders[2].max(0.0) * bw as f64).clamp(0, (bw - 1) as i64) as usize
    } else {
        0
    };
    let right_d = if borders[3].is_finite() {
        py_round(borders[3].max(0.0) * bw as f64).clamp(0, (bw - 1) as i64) as usize
    } else {
        0
    };

    let t0 = (y1 + top_d).min(y2);
    let t1 = (t0 + strip_y).min(y2);
    let b1 = y2.saturating_sub(bot_d).max(y1);
    let b0 = b1.saturating_sub(strip_y).max(y1);
    let l0 = (x1 + left_d).min(x2);
    let l1 = (l0 + strip_x).min(x2);
    let r1 = x2.saturating_sub(right_d).max(x1);
    let r0 = r1.saturating_sub(strip_x).max(x1);

    [
        mean_slice(&row_occ[t0..t1]),
        mean_slice(&row_occ[b0..b1]),
        mean_slice(&col_occ[l0..l1]),
        mean_slice(&col_occ[r0..r1]),
    ]
}

const SETTLE_MAX_FRAC: f64 = 0.008;
const SETTLE_OUT_LOOKBACK: usize = 3;
const SETTLE_IN_BAND: usize = 5;

/// Measure how many pixels (0..=max_shave) an edge segment still sits on the monotonic
/// optical ramp between outer rebate/border (`prof[0..lookback]`) and the stable picture
/// level (`prof[lookback + max_shave ..]`). `prof[lookback]` is the candidate edge itself.
fn segment_ramp_shave(prof: &[f32], lookback: usize, max_shave: usize) -> usize {
    if prof.len() < lookback + max_shave + 3 || lookback == 0 || max_shave == 0 {
        return 0;
    }
    let mut out_buf: Vec<f32> = prof[..lookback]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let mut in_buf: Vec<f32> = prof[lookback + max_shave..]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if out_buf.is_empty() || in_buf.is_empty() {
        return 0;
    }
    let out_ref = np_median(&mut out_buf);
    let in_ref = np_median(&mut in_buf);
    let edge = &prof[lookback..];

    // Case A: bright film-base rebate descending monotonically into darker picture.
    if out_ref >= 0.45 && out_ref - in_ref >= 0.06 {
        let tol = 0.015f32.max(0.05 * (out_ref - in_ref));
        // Outermost pixel must connect to the outer rebate ramp (not jump above out_ref).
        if !edge[0].is_finite() || edge[0] <= in_ref + tol || edge[0] > out_ref + 0.05 {
            return 0;
        }
        let mut k = 0usize;
        while k < max_shave {
            let v = edge[k];
            let vn = edge[k + 1];
            if !v.is_finite() || !vn.is_finite() || v <= in_ref + tol {
                break;
            }
            if v + 0.015 < vn {
                // Stopped descending: do not cross a valley into a bright scene object.
                return 0;
            }
            k += 1;
        }
        if k > 0 && edge[k] <= in_ref + tol.max(0.03) {
            return k;
        }
        return 0;
    }

    // Case B: opaque dark border ascending monotonically into brighter picture (slides).
    if out_ref < 0.15 && in_ref - out_ref >= 0.08 {
        let tol = 0.015f32.max(0.05 * (in_ref - out_ref));
        if !edge[0].is_finite() || edge[0] >= in_ref - tol {
            return 0;
        }
        let mut k = 0usize;
        while k < max_shave {
            let v = edge[k];
            let vn = edge[k + 1];
            if !v.is_finite() || !vn.is_finite() || v >= in_ref - tol {
                break;
            }
            if vn + 0.015 < v {
                return 0;
            }
            k += 1;
        }
        if k > 0 && edge[k] >= in_ref - tol.max(0.03) {
            return k;
        }
    }

    0
}

/// Settle finite measured border fractions `(top, bottom, left, right)` inward past the inner
/// half of a soft film-gate optical ramp and slightly rounded corners, without touching clean
/// edges or cutting into dark shadows that continue into the picture.
pub fn settle_border_ramps(
    lum: &[f32],
    (h, w): (usize, usize),
    roi: (i64, i64, i64, i64),
    borders: [f64; 4],
) -> [f64; 4] {
    let y1 = roi.0.clamp(0, h as i64) as usize;
    let y2 = roi.1.clamp(0, h as i64) as usize;
    let x1 = roi.2.clamp(0, w as i64) as usize;
    let x2 = roi.3.clamp(0, w as i64) as usize;
    let bh = y2.saturating_sub(y1);
    let bw = x2.saturating_sub(x1);
    if bh < 48 || bw < 48 || lum.len() < h * w {
        return borders;
    }

    let mut out = borders;
    let max_shave_y = (py_round(SETTLE_MAX_FRAC * bh as f64) as usize).clamp(3, 12);
    let max_shave_x = (py_round(SETTLE_MAX_FRAC * bw as f64) as usize).clamp(3, 12);

    let fallback_y = ((0.04 * bh as f64).round() as usize).clamp(4, bh / 6);
    let fallback_x = ((0.04 * bw as f64).round() as usize).clamp(4, bw / 6);

    let edge_px = |val: f64, ext: usize, fb: usize| -> usize {
        if val.is_finite() {
            (py_round(val.max(0.0) * ext as f64) as usize).min(ext / 3)
        } else {
            fb
        }
    };

    // Orthogonal span for top/bottom uses current left/right borders (or 4% fallback if NaN).
    let span_x0 = x1 + edge_px(out[2], bw, fallback_x);
    let span_x1 = x2.saturating_sub(edge_px(out[3], bw, fallback_x));
    let mut scratch = Vec::new();

    // Helper: sample median across [a0..a1) along orthogonal axis for a horizontal edge at row `r`.
    let horiz_shave = |edge_row: usize,
                       dir: isize,
                       ax0: usize,
                       ax1: usize,
                       max_s: usize,
                       buf: &mut Vec<f32>|
     -> usize {
        let span = ax1.saturating_sub(ax0);
        if span < 32 {
            return 0;
        }
        let corner = ((0.08 * span as f64).round() as usize).clamp(8, span / 4);
        let segs = [
            (ax0, ax0 + corner),
            (ax0 + span / 5, ax1 - span / 5),
            (ax1 - corner, ax1),
        ];
        let total = SETTLE_OUT_LOOKBACK + max_s + SETTLE_IN_BAND;
        let mut prof = vec![f32::NAN; total];
        let mut best = 0usize;
        for &(s0, s1) in &segs {
            if s1 <= s0 + 2 {
                continue;
            }
            for (idx, slot) in prof.iter_mut().enumerate() {
                let offset = idx as isize - SETTLE_OUT_LOOKBACK as isize;
                let r_signed = edge_row as isize + dir * offset;
                if r_signed < y1 as isize || r_signed >= y2 as isize {
                    *slot = f32::NAN;
                    continue;
                }
                let r = r_signed as usize;
                buf.clear();
                buf.extend_from_slice(&lum[r * w + s0..r * w + s1]);
                *slot = np_median(buf);
            }
            best = best.max(segment_ramp_shave(&prof, SETTLE_OUT_LOOKBACK, max_s));
        }
        best
    };

    // Settle top (0) and bottom (1) first so left/right corner segments read inside settled Y.
    if out[0].is_finite() && out[0] > 0.0 {
        let d = (py_round(out[0] * bh as f64) as usize).min(bh / 3);
        if d >= SETTLE_OUT_LOOKBACK {
            let s = horiz_shave(y1 + d, 1, span_x0, span_x1, max_shave_y, &mut scratch);
            if s > 0 {
                out[0] = (d + s) as f64 / bh as f64;
            }
        }
    }
    if out[1].is_finite() && out[1] > 0.0 {
        let d = (py_round(out[1] * bh as f64) as usize).min(bh / 3);
        if d >= SETTLE_OUT_LOOKBACK && y2 > d {
            let s = horiz_shave(y2 - 1 - d, -1, span_x0, span_x1, max_shave_y, &mut scratch);
            if s > 0 {
                out[1] = (d + s) as f64 / bh as f64;
            }
        }
    }

    let span_y0 = y1 + edge_px(out[0], bh, fallback_y);
    let span_y1 = y2.saturating_sub(edge_px(out[1], bh, fallback_y));

    let vert_shave = |edge_col: usize,
                      dir: isize,
                      ay0: usize,
                      ay1: usize,
                      max_s: usize,
                      buf: &mut Vec<f32>|
     -> usize {
        let span = ay1.saturating_sub(ay0);
        if span < 32 {
            return 0;
        }
        let corner = ((0.08 * span as f64).round() as usize).clamp(8, span / 4);
        let segs = [
            (ay0, ay0 + corner),
            (ay0 + span / 5, ay1 - span / 5),
            (ay1 - corner, ay1),
        ];
        let total = SETTLE_OUT_LOOKBACK + max_s + SETTLE_IN_BAND;
        let mut prof = vec![f32::NAN; total];
        let mut best = 0usize;
        for &(s0, s1) in &segs {
            if s1 <= s0 + 2 {
                continue;
            }
            for (idx, slot) in prof.iter_mut().enumerate() {
                let offset = idx as isize - SETTLE_OUT_LOOKBACK as isize;
                let c_signed = edge_col as isize + dir * offset;
                if c_signed < x1 as isize || c_signed >= x2 as isize {
                    *slot = f32::NAN;
                    continue;
                }
                let c = c_signed as usize;
                buf.clear();
                for r in s0..s1 {
                    buf.push(lum[r * w + c]);
                }
                *slot = np_median(buf);
            }
            best = best.max(segment_ramp_shave(&prof, SETTLE_OUT_LOOKBACK, max_s));
        }
        best
    };

    if out[2].is_finite() && out[2] > 0.0 {
        let d = (py_round(out[2] * bw as f64) as usize).min(bw / 3);
        if d >= SETTLE_OUT_LOOKBACK {
            let s = vert_shave(x1 + d, 1, span_y0, span_y1, max_shave_x, &mut scratch);
            if s > 0 {
                out[2] = (d + s) as f64 / bw as f64;
            }
        }
    }
    if out[3].is_finite() && out[3] > 0.0 {
        let d = (py_round(out[3] * bw as f64) as usize).min(bw / 3);
        if d >= SETTLE_OUT_LOOKBACK && x2 > d {
            let s = vert_shave(x2 - 1 - d, -1, span_y0, span_y1, max_shave_x, &mut scratch);
            if s > 0 {
                out[3] = (d + s) as f64 / bw as f64;
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_sprocket_frame(h: usize, w: usize, bridge: f32, hole: f32, pic: f32) -> Vec<f32> {
        let mut lum = vec![pic; h * w];
        let band = (0.06 * h as f64) as usize;
        // Uniform rebate band on top and bottom
        for y in 0..band {
            for x in 0..w {
                lum[y * w + x] = bridge;
                lum[(h - 1 - y) * w + x] = bridge;
            }
        }
        // 8 periodic 35mm sprocket holes along top (y in 2..12) and bottom (y in h-16..h-4)
        let pitch = w as f64 / 8.0;
        let hole_w = (0.42 * pitch) as usize;
        for k in 0..8 {
            let x0 = (k as f64 * pitch + 0.25 * pitch) as usize;
            let x1 = (x0 + hole_w).min(w);
            for y in 2..12 {
                for x in x0..x1 {
                    lum[y * w + x] = hole;
                }
            }
            for y in (h - 16)..(h - 4) {
                for x in x0..x1 {
                    lum[y * w + x] = hole;
                }
            }
        }
        lum
    }

    #[test]
    fn detects_top_and_bottom_sprockets_and_ignores_sides() {
        let lum = synthetic_sprocket_frame(400, 600, 0.38, 1.35, 0.20);
        let res = detect_sprocket_band(&lum, (400, 600), (0, 400, 0, 600));
        assert!(
            (res.insets[0] - 14).abs() <= 1,
            "top inset={}",
            res.insets[0]
        );
        assert!(
            (res.insets[1] - 18).abs() <= 1,
            "bot inset={}",
            res.insets[1]
        );
        assert_eq!(res.insets[2], 0);
        assert_eq!(res.insets[3], 0);
        assert!((res.bridge_luma.unwrap() - 0.38).abs() < 0.02);
        assert!(res.rail_angle.unwrap().abs() < 0.1);
    }

    #[test]
    fn detects_sprockets_on_black_border_slide() {
        let lum = synthetic_sprocket_frame(400, 600, 0.02, 0.98, 0.45);
        let res = detect_sprocket_band(&lum, (400, 600), (0, 400, 0, 600));
        assert!(res.insets[0] >= 12 && res.insets[0] <= 16);
        assert!(res.insets[1] >= 16 && res.insets[1] <= 20);
        assert!(res.bridge_luma.unwrap() < 0.05);
    }

    #[test]
    fn ignores_flat_bright_sky_and_plain_rebate() {
        let mut lum = vec![0.30f32; 400 * 600];
        for y in 0..80 {
            for x in 0..600 {
                lum[y * 600 + x] = 0.98;
            }
        }
        let res = detect_sprocket_band(&lum, (400, 600), (0, 400, 0, 600));
        assert_eq!(res.insets, [0, 0, 0, 0]);
        assert!(res.rail_angle.is_none());
        assert!(res.bridge_luma.is_none());
    }

    #[test]
    fn ignores_smooth_periodic_sine_wave() {
        let (h, w) = (480usize, 720usize);
        let mut lum = vec![0.0f32; h * w];
        for y in 0..h {
            for x in 0..w {
                let mut v = 0.45 + 0.25 * (x as f32 / 17.0).sin() * (y as f32 / 23.0).cos();
                if (40..240).contains(&y) && (180..560).contains(&x) {
                    v = 0.12;
                }
                lum[y * w + x] = v.clamp(0.0, 1.0);
            }
        }
        // Normalize by P99.5 just as _detection_luma does.
        let p995 = np_percentiles(&lum, &[99.5]).unwrap()[0];
        for v in &mut lum {
            *v /= p995;
        }
        let res = detect_sprocket_band(&lum, (h, w), (0, h as i64, 0, w as i64));
        assert_eq!(res.insets, [0, 0, 0, 0]);
    }

    #[test]
    fn detects_tilted_sprocket_rail_angle_sign_on_all_sides() {
        // Horizontal strip tilted +1.8 deg clockwise (top edge slopes downward left-to-right).
        let (h, w) = (400usize, 600usize);
        let tilt_deg = 1.8f64;
        let slope = tilt_deg.to_radians().tan();
        let mut lum = vec![0.20f32; h * w];
        let pitch = w as f64 / 8.0;
        let hole_w = (0.42 * pitch) as usize;
        for y in 0..h {
            for x in 0..w {
                let dy = slope * (x as f64 - w as f64 * 0.5);
                let yt = y as f64 - dy;
                if !(28.0..(h as f64 - 28.0)).contains(&yt) {
                    lum[y * w + x] = 0.40;
                }
            }
        }
        for k in 0..8 {
            let x0 = (k as f64 * pitch + 0.25 * pitch) as usize;
            let x1 = (x0 + hole_w).min(w);
            for x in x0..x1 {
                let dy = slope * (x as f64 - w as f64 * 0.5);
                for base_y in [12.0, h as f64 - 22.0] {
                    let y0 = (base_y + dy).round().max(0.0) as usize;
                    let y1 = (base_y + 10.0 + dy).round().min(h as f64) as usize;
                    for y in y0..y1 {
                        lum[y * w + x] = 1.25;
                    }
                }
            }
        }
        let res = detect_sprocket_band(&lum, (h, w), (0, h as i64, 0, w as i64));
        assert!(res.insets[0] > 0 && res.insets[1] > 0);
        assert_eq!(res.insets[2], 0);
        assert_eq!(res.insets[3], 0);
        let ang = res.rail_angle.expect("horizontal tilted rail angle");
        assert!(
            (ang - tilt_deg).abs() < 0.35,
            "got {ang}, expected {tilt_deg}"
        );

        // Portrait strip tilted +1.5 deg clockwise (vertical rail leans left as y increases).
        let (ph, pw) = (600usize, 400usize);
        let ptilt = 1.5f64;
        let pslope = ptilt.to_radians().tan();
        let mut plum = vec![0.20f32; ph * pw];
        let ppitch = ph as f64 / 8.0;
        let phole = (0.42 * ppitch) as usize;
        for y in 0..ph {
            let dx = -pslope * (y as f64 - ph as f64 * 0.5);
            for x in 0..pw {
                let xt = x as f64 - dx;
                if !(28.0..(pw as f64 - 28.0)).contains(&xt) {
                    plum[y * pw + x] = 0.40;
                }
            }
        }
        for k in 0..8 {
            let y0 = (k as f64 * ppitch + 0.25 * ppitch) as usize;
            let y1 = (y0 + phole).min(ph);
            for y in y0..y1 {
                let dx = -pslope * (y as f64 - ph as f64 * 0.5);
                for base_x in [12.0, pw as f64 - 22.0] {
                    let x0 = (base_x + dx).round().max(0.0) as usize;
                    let x1 = (base_x + 10.0 + dx).round().min(pw as f64) as usize;
                    for x in x0..x1 {
                        plum[y * pw + x] = 1.25;
                    }
                }
            }
        }
        let pres = detect_sprocket_band(&plum, (ph, pw), (0, ph as i64, 0, pw as i64));
        assert_eq!(pres.insets[0], 0);
        assert_eq!(pres.insets[1], 0);
        assert!(pres.insets[2] > 0 && pres.insets[3] > 0);
        let pang = pres.rail_angle.expect("vertical tilted rail angle");
        assert!((pang - ptilt).abs() < 0.35, "got {pang}, expected {ptilt}");
    }

    #[test]
    fn detects_sprockets_beside_bright_flatbed_scanner_bed() {
        let mut lum = synthetic_sprocket_frame(400, 600, 0.38, 1.30, 0.20);
        // Bright bare-light scanner bed occupying left and right 5% strips.
        for y in 0..400 {
            for x in 0..30 {
                lum[y * 600 + x] = 1.30;
                lum[y * 600 + (599 - x)] = 1.30;
            }
        }
        let res = detect_sprocket_band(&lum, (400, 600), (0, 400, 0, 600));
        assert!(res.insets[0] > 0 && res.insets[1] > 0);
        assert_eq!(res.insets[2], 0);
        assert_eq!(res.insets[3], 0);
    }

    #[test]
    fn picture_occupancy_suppresses_film_base_and_holder_penumbra() {
        let (h, w) = (200usize, 300usize);
        let base = [0.60f32, 0.35, 0.18];
        let mut rgb = vec![0.0f32; h * w * 3];
        // Fill whole frame with orange film base.
        for i in 0..(h * w) {
            rgb[i * 3] = base[0];
            rgb[i * 3 + 1] = base[1];
            rgb[i * 3 + 2] = base[2];
        }
        // Left 4 px: optical penumbra ramping smoothly from opaque holder up to film base.
        for y in 0..h {
            for x in 0..4 {
                let s = (x as f32 + 0.2) / 4.2;
                let idx = (y * w + x) * 3;
                rgb[idx] = base[0] * s;
                rgb[idx + 1] = base[1] * s;
                rgb[idx + 2] = base[2] * s;
            }
        }
        // Exposed picture inside [20..180, 30..270] with distinct color/density.
        for y in 20..180 {
            for x in 30..270 {
                let idx = (y * w + x) * 3;
                rgb[idx] = 0.14;
                rgb[idx + 1] = 0.22;
                rgb[idx + 2] = 0.28;
            }
        }
        let (row_occ, col_occ, base_rgb) =
            picture_occupancy_profiles(&rgb, (h, w), (0, h as i64, 0, w as i64), None);
        assert!(base_rgb.is_some());
        // Penumbra columns suppressed to 0, rebate suppressed low, picture high.
        assert_eq!(col_occ[0], 0.0);
        assert!(col_occ[15] < 0.15, "rebate col_occ={}", col_occ[15]);
        assert!(col_occ[150] > 0.70, "picture col_occ={}", col_occ[150]);
        // Border inside occupancy: clean edge (0.10) reads high, shallow holder stop (0.01) reads low.
        let clean = border_inside_occupancy(
            &row_occ,
            &col_occ,
            (0, 200, 0, 300),
            [0.10, 0.10, 0.10, 0.10],
        );
        let shallow = border_inside_occupancy(
            &row_occ,
            &col_occ,
            (0, 200, 0, 300),
            [0.01, 0.01, 0.01, 0.01],
        );
        assert!(clean.iter().all(|&v| v > 0.65), "clean={clean:?}");
        assert!(shallow.iter().all(|&v| v < 0.20), "shallow={shallow:?}");
    }

    #[test]
    fn settle_border_ramps_shaves_soft_ramp_and_rounded_corner_only() {
        let (h, w) = (400usize, 600usize);
        let mut lum = vec![0.40f32; h * w];
        for y in 0..h {
            for x in 0..w {
                if !(20..380).contains(&y) || !(30..570).contains(&x) {
                    lum[y * w + x] = 0.95;
                }
            }
        }
        // Soft 2-px optical ramp along the entire right edge (x = 568..570).
        for y in 20..380 {
            lum[y * w + 569] = 0.62;
            lum[y * w + 568] = 0.48;
        }
        // Rounded top-left film-gate corner protruding 3 px into the left edge.
        for y in 20..50 {
            lum[y * w + 30] = 0.80;
            lum[y * w + 31] = 0.62;
            lum[y * w + 32] = 0.48;
        }
        // Continuous bright shadow along bottom edge must NOT be shaved.
        for y in 360..380 {
            for x in 30..570 {
                lum[y * w + x] = 0.93;
            }
        }

        let initial = [
            20.0 / h as f64,
            20.0 / h as f64,
            30.0 / w as f64,
            30.0 / w as f64,
        ];
        let settled = settle_border_ramps(&lum, (h, w), (0, h as i64, 0, w as i64), initial);
        assert!((settled[0] - initial[0]).abs() < 1e-9, "top={}", settled[0]);
        assert!((settled[1] - initial[1]).abs() < 1e-9, "bot={}", settled[1]);
        assert_eq!(
            py_round(settled[2] * w as f64),
            33,
            "left_px={}",
            settled[2] * w as f64
        );
        assert_eq!(
            py_round(settled[3] * w as f64),
            32,
            "right_px={}",
            settled[3] * w as f64
        );
    }

    #[test]
    fn settle_border_ramps_handles_dark_slide_border_ramp() {
        let (h, w) = (400usize, 600usize);
        let mut lum = vec![0.75f32; h * w];
        for y in 0..h {
            for x in 0..w {
                if !(24..376).contains(&y) || !(30..570).contains(&x) {
                    lum[y * w + x] = 0.02;
                }
            }
        }
        for x in 30..570 {
            lum[24 * w + x] = 0.25;
            lum[25 * w + x] = 0.55;
        }
        let initial = [
            24.0 / h as f64,
            24.0 / h as f64,
            30.0 / w as f64,
            30.0 / w as f64,
        ];
        let settled = settle_border_ramps(&lum, (h, w), (0, h as i64, 0, w as i64), initial);
        assert_eq!(py_round(settled[0] * h as f64), 26);
        assert!((settled[1] - initial[1]).abs() < 1e-9);
        assert!((settled[2] - initial[2]).abs() < 1e-9);
        assert!((settled[3] - initial[3]).abs() < 1e-9);
    }

    #[test]
    fn picture_occupancy_handles_high_dmax_sky_low_base_and_narrow_rebate_probe() {
        // High-Dmax unmasked negative: bare light (1.0) on left edge, flat film base around
        // 0.59, and very dense exposed sky at 0.025 inside the picture.
        let (h, w) = (400usize, 600usize);
        let mut rgb = vec![0.0f32; h * w * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                if x < 12 {
                    // Bare backlight past the film edge.
                    rgb[idx] = 1.0;
                    rgb[idx + 1] = 1.0;
                    rgb[idx + 2] = 1.0;
                } else if !(20..380).contains(&y) || !(28..572).contains(&x) {
                    // Unmasked purple-tinted film base around luma 0.59.
                    rgb[idx] = 0.60;
                    rgb[idx + 1] = 0.57;
                    rgb[idx + 2] = 0.70;
                } else {
                    // Dense exposed sky (~0.025): real picture, not opaque holder.
                    rgb[idx] = 0.025;
                    rgb[idx + 1] = 0.025;
                    rgb[idx + 2] = 0.025;
                }
            }
        }
        let (row_occ, col_occ, _base) =
            picture_occupancy_profiles(&rgb, (h, w), (0, h as i64, 0, w as i64), Some(0.59));
        // Bare light scores 0, flat 0.59 rebate scores near 0.05, dense 0.025 sky scores high.
        assert!(col_occ[5] < 0.05, "bare light={}", col_occ[5]);
        assert!(col_occ[18] < 0.12, "rebate={}", col_occ[18]);
        assert!(col_occ[300] > 0.85, "dense sky={}", col_occ[300]);
        assert!(row_occ[200] > 0.85, "dense sky row={}", row_occ[200]);

        // Shallow border stop at x = 6 px (1%) leaves 22 px of bare light + rebate inside;
        // narrow probe must reject it (< 0.24), while true edge at 28 px (4.67%) passes.
        let shallow = border_inside_occupancy(
            &row_occ,
            &col_occ,
            (0, h as i64, 0, w as i64),
            [0.05, 0.05, 0.01, 0.01],
        );
        assert!(shallow[2] < 0.24, "shallow left={}", shallow[2]);
        assert!(shallow[3] < 0.24, "shallow right={}", shallow[3]);
        let clean = border_inside_occupancy(
            &row_occ,
            &col_occ,
            (0, h as i64, 0, w as i64),
            [
                20.0 / h as f64,
                20.0 / h as f64,
                28.0 / w as f64,
                28.0 / w as f64,
            ],
        );
        assert!(clean[2] > 0.85, "clean left={}", clean[2]);
        assert!(clean[3] > 0.85, "clean right={}", clean[3]);
    }
}
