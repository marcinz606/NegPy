//! Stroke geometry: clipping, rasterizing, write bounds and the split of a long stroke into crops.

use super::*;

/// Liang-Barsky segment clip of `(ax, ay) -> (bx, by)` against `[xmin, xmax] x [ymin, ymax]`.
pub(super) fn clip_segment_f64(
    (ax, ay): (f64, f64),
    (bx, by): (f64, f64),
    (xmin, ymin, xmax, ymax): (f64, f64, f64, f64),
) -> Option<((f64, f64), (f64, f64))> {
    if !ax.is_finite() || !ay.is_finite() || !bx.is_finite() || !by.is_finite() {
        return None;
    }
    let dx = bx - ax;
    let dy = by - ay;
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    for (p, q) in [
        (-dx, ax - xmin),
        (dx, xmax - ax),
        (-dy, ay - ymin),
        (dy, ymax - ay),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    Some(((ax + t0 * dx, ay + t0 * dy), (ax + t1 * dx, ay + t1 * dy)))
}

/// Rasterize `pts` into `mask`, clipping extreme off-crop segments before `shapes::stroke_cover`.
pub(super) fn rasterize_stroke_clipped(
    mask: &mut [u8],
    cw: usize,
    ch: usize,
    pts: &[(i64, i64)],
    radius: i64,
) {
    if pts.is_empty() || cw == 0 || ch == 0 || radius < 1 {
        return;
    }
    let pad = 2 * radius + 4;
    let x_lo = -pad;
    let y_lo = -pad;
    let x_hi = cw as i64 + pad;
    let y_hi = ch as i64 + pad;
    if pts
        .iter()
        .all(|&(px, py)| px >= x_lo && px <= x_hi && py >= y_lo && py <= y_hi)
    {
        crate::shapes::stroke_cover(mask, cw, ch, pts, radius, 2 * radius);
        return;
    }
    if pts.len() == 1 {
        let (px, py) = pts[0];
        if px >= -radius && px < cw as i64 + radius && py >= -radius && py < ch as i64 + radius {
            crate::shapes::circle(mask, cw, ch, (px, py), radius, 1, true);
        }
        return;
    }
    let bounds = (x_lo as f64, y_lo as f64, x_hi as f64, y_hi as f64);
    for pair in pts.windows(2) {
        let a = (pair[0].0 as f64, pair[0].1 as f64);
        let b = (pair[1].0 as f64, pair[1].1 as f64);
        if let Some((ca, cb)) = clip_segment_f64(a, b, bounds) {
            let seg = [
                (libm::rint(ca.0) as i64, libm::rint(ca.1) as i64),
                (libm::rint(cb.0) as i64, libm::rint(cb.1) as i64),
            ];
            crate::shapes::stroke_cover(mask, cw, ch, &seg, radius, 2 * radius);
        }
    }
}

pub(super) struct SubStroke {
    pub(super) rect: (usize, usize, usize, usize),
    pub(super) path: Vec<(i64, i64)>,
    pub(super) brush: i64,
    pub(super) avoid: Option<Vec<u8>>,
    /// Sub-strokes of one phase read the same image and never write the same pixel.
    pub(super) phase: usize,
}

/// Densified points of one unbroken run, and the arc length at each.
type DenseRun = (Vec<(f64, f64)>, Vec<f64>);

/// The first phase in which no earlier window writes near the pixels of window `k`: neighbours along
/// the stroke, or passes that cross, never share one.
fn window_phases(runs: &[DenseRun], windows: &[(usize, usize, usize)], brush: i64) -> Vec<usize> {
    let reach = (brush + 2) as f64;
    let boxes: Vec<[f64; 4]> = windows
        .iter()
        .map(|&(run, i0, i1)| {
            runs[run].0[i0..=i1].iter().fold(
                [
                    f64::INFINITY,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                    f64::NEG_INFINITY,
                ],
                |b, &(x, y)| {
                    [
                        b[0].min(x - reach),
                        b[1].min(y - reach),
                        b[2].max(x + reach),
                        b[3].max(y + reach),
                    ]
                },
            )
        })
        .collect();
    let mut phases: Vec<usize> = Vec::with_capacity(windows.len());
    for (k, b) in boxes.iter().enumerate() {
        let taken: Vec<usize> = (0..k)
            .filter(|&j| {
                let a = &boxes[j];
                a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
            })
            .map(|j| phases[j])
            .collect();
        phases.push((0..).find(|p| !taken.contains(p)).unwrap());
    }
    phases
}

/// Partition sparse, long polylines into overlapping arc-length crops so memory stays O(L * brush).
/// They heal in phases: those of the first phase leave gaps, and later phases fuse onto their healed
/// ends. Each sub-stroke masks out the parts of the stroke that no earlier phase healed.
pub(super) fn subdivide_long_stroke(
    s: &HealStroke,
    (h, w): (usize, usize),
) -> Option<Vec<SubStroke>> {
    if s.avoid.is_some() || s.path.len() < 2 {
        return None;
    }
    let (x0, y0, x1, y1) = s.rect;
    if x0 >= x1 || y0 >= y1 || x1 > w || y1 > h || s.brush < 1 || s.brush > MAX_HEAL_BRUSH {
        return None;
    }
    let bbox_area = (x1 - x0).checked_mul(y1 - y0)?;
    if bbox_area <= 131_072 {
        return None;
    }
    let seg_limit = (8 * s.brush).clamp(128, 384) as f64;
    let overlap = (2 * s.brush).clamp(8, 96) as f64;

    let r_clip = (2 * s.brush + 4) as f64;
    let clip_bounds = (
        x0 as f64 - r_clip,
        y0 as f64 - r_clip,
        x1 as f64 + r_clip,
        y1 as f64 + r_clip,
    );
    let mut clipped_segs: Vec<((f64, f64), (f64, f64))> = Vec::with_capacity(s.path.len());
    let mut c_min_x = f64::INFINITY;
    let mut c_max_x = f64::NEG_INFINITY;
    let mut c_min_y = f64::INFINITY;
    let mut c_max_y = f64::NEG_INFINITY;
    let mut raw_clipped_arc = 0.0f64;
    for pair in s.path.windows(2) {
        let a = (x0 as f64 + pair[0].0 as f64, y0 as f64 + pair[0].1 as f64);
        let b = (x0 as f64 + pair[1].0 as f64, y0 as f64 + pair[1].1 as f64);
        let Some((ca, cb)) = clip_segment_f64(a, b, clip_bounds) else {
            continue;
        };
        let dist = libm::hypot(cb.0 - ca.0, cb.1 - ca.1);
        if dist < 1.0e-6 {
            continue;
        }
        c_min_x = c_min_x.min(ca.0.min(cb.0));
        c_max_x = c_max_x.max(ca.0.max(cb.0));
        c_min_y = c_min_y.min(ca.1.min(cb.1));
        c_max_y = c_max_y.max(ca.1.max(cb.1));
        raw_clipped_arc += dist;
        clipped_segs.push((ca, cb));
    }
    if clipped_segs.is_empty() {
        return None;
    }
    let span_x = (c_max_x.min(x1 as f64) - c_min_x.max(x0 as f64)).max(0.0);
    let span_y = (c_max_y.min(y1 as f64) - c_min_y.max(y0 as f64)).max(0.0);
    let span = span_x.max(span_y);
    if span <= seg_limit * 1.35 || raw_clipped_arc <= seg_limit * 1.35 {
        return None;
    }
    // Dense 2D back-and-forth scribbles heal faster and cleaner as one unified mask.
    if raw_clipped_arc > 6.0 * (span_x + span_y + 2.0 * s.brush as f64) {
        return None;
    }

    let step_pt = (2 * s.brush).clamp(16, 64) as f64;
    let mut runs: Vec<DenseRun> = Vec::new();
    for (ca, cb) in clipped_segs {
        let dx = cb.0 - ca.0;
        let dy = cb.1 - ca.1;
        let dist = libm::hypot(dx, dy);
        let steps = (libm::ceil(dist / step_pt) as usize).max(1);
        let cont = runs.last().is_some_and(|(d, _)| {
            let last = *d.last().unwrap();
            (last.0 - ca.0).abs() <= 1.0e-3 && (last.1 - ca.1).abs() <= 1.0e-3
        });
        if !cont {
            runs.push((vec![ca], vec![0.0f64]));
        }
        let (dense, cum) = runs.last_mut().unwrap();
        let base_arc = *cum.last().unwrap();
        for k in 1..=steps {
            let t = k as f64 / steps as f64;
            dense.push((ca.0 + dx * t, ca.1 + dy * t));
            cum.push(base_arc + dist * t);
        }
    }

    let stride = (seg_limit - overlap).max(32.0);
    let mut windows: Vec<(usize, usize, usize)> = Vec::new();
    for (run_idx, (dense, cum)) in runs.iter().enumerate() {
        if dense.len() < 2 {
            continue;
        }
        let run_arc = *cum.last().unwrap();
        if run_arc <= 1.0e-6 {
            continue;
        }
        let mut start_arc = 0.0f64;
        let mut i0 = 0usize;
        while start_arc < run_arc {
            let end_arc = (start_arc + seg_limit).min(run_arc);
            while i0 + 1 < cum.len() && cum[i0 + 1] <= start_arc {
                i0 += 1;
            }
            let mut i1 = i0;
            while i1 + 1 < cum.len() && cum[i1] < end_arc {
                i1 += 1;
            }
            if i1 > i0 {
                windows.push((run_idx, i0, i1));
                if windows.len() > 256 {
                    return None;
                }
            }
            if i1 + 1 >= cum.len() {
                break;
            }
            start_arc += stride;
        }
    }
    if windows.len() < 2 {
        return None;
    }

    let phase_of = window_phases(&runs, &windows, s.brush);
    let mut order: Vec<usize> = (0..windows.len()).collect();
    order.sort_by_key(|&k| phase_of[k]);
    // The lowest phase that heals each dense segment.
    let mut healed_in: Vec<Vec<usize>> = runs
        .iter()
        .map(|(d, _)| vec![usize::MAX; d.len().saturating_sub(1)])
        .collect();
    for (&(run_idx, i0, i1), &phase) in windows.iter().zip(&phase_of) {
        for seg in &mut healed_in[run_idx][i0..i1] {
            *seg = phase.min(*seg);
        }
    }

    let r_av = s.brush + (s.brush / 8).clamp(1, 6);
    let mut subs = Vec::with_capacity(windows.len());
    for k in order {
        let (run_idx, i0, i1) = windows[k];
        let phase = phase_of[k];
        let slice = &runs[run_idx].0[i0..=i1];
        let mut wx_min = f64::INFINITY;
        let mut wx_max = f64::NEG_INFINITY;
        let mut wy_min = f64::INFINITY;
        let mut wy_max = f64::NEG_INFINITY;
        for &(fx, fy) in slice {
            wx_min = wx_min.min(fx);
            wx_max = wx_max.max(fx);
            wy_min = wy_min.min(fy);
            wy_max = wy_max.max(fy);
        }
        let cx_min = wx_min.clamp(x0 as f64, x1 as f64);
        let cx_max = wx_max.clamp(x0 as f64, x1 as f64);
        let cy_min = wy_min.clamp(y0 as f64, y1 as f64);
        let cy_max = wy_max.clamp(y0 as f64, y1 as f64);
        let min_span = (cx_max - cx_min).min(cy_max - cy_min);
        let pad = context_pad(s.brush, min_span);
        let sx0 = (libm::floor(cx_min) as isize)
            .saturating_sub(pad)
            .clamp(x0 as isize, x1 as isize) as usize;
        let sy0 = (libm::floor(cy_min) as isize)
            .saturating_sub(pad)
            .clamp(y0 as isize, y1 as isize) as usize;
        let sx1 = (libm::ceil(cx_max) as isize)
            .saturating_add(pad + 1)
            .clamp(x0 as isize, x1 as isize) as usize;
        let sy1 = (libm::ceil(cy_max) as isize)
            .saturating_add(pad + 1)
            .clamp(y0 as isize, y1 as isize) as usize;
        if sx0 >= sx1 || sy0 >= sy1 {
            continue;
        }
        let scw = sx1 - sx0;
        let sch = sy1 - sy0;
        let local_path: Vec<(i64, i64)> = slice
            .iter()
            .map(|&(fx, fy)| {
                (
                    libm::rint(fx) as i64 - sx0 as i64,
                    libm::rint(fy) as i64 - sy0 as i64,
                )
            })
            .collect();

        let (bx0, by0) = (
            sx0 as f64 - (r_av + 2) as f64,
            sy0 as f64 - (r_av + 2) as f64,
        );
        let (bx1, by1) = (
            sx1 as f64 + (r_av + 2) as f64,
            sy1 as f64 + (r_av + 2) as f64,
        );
        let mut unhealed: Option<Vec<u8>> = None;
        for (r, (dense, _)) in runs.iter().enumerate() {
            for (i, pair) in dense.windows(2).enumerate() {
                if healed_in[r][i] < phase || (r == run_idx && (i0..i1).contains(&i)) {
                    continue;
                }
                let (ax, ay) = pair[0];
                let (bx, by) = pair[1];
                if ax.max(bx) < bx0 || ax.min(bx) > bx1 || ay.max(by) < by0 || ay.min(by) > by1 {
                    continue;
                }
                let seg_pts = [(ax, ay), (bx, by)].map(|(fx, fy)| {
                    (
                        libm::rint(fx) as i64 - sx0 as i64,
                        libm::rint(fy) as i64 - sy0 as i64,
                    )
                });
                let mask = unhealed.get_or_insert_with(|| vec![0u8; scw * sch]);
                rasterize_stroke_clipped(mask, scw, sch, &seg_pts, r_av);
            }
        }
        let avoid = unhealed.and_then(|mut mask| {
            let mut self_cover = vec![0u8; scw * sch];
            rasterize_stroke_clipped(&mut self_cover, scw, sch, &local_path, s.brush);
            for (av, &sc) in mask.iter_mut().zip(&self_cover) {
                if sc != 0 {
                    *av = 0;
                }
            }
            mask.iter().any(|&v| v != 0).then_some(mask)
        });
        subs.push(SubStroke {
            rect: (sx0, sy0, sx1, sy1),
            path: local_path,
            brush: s.brush,
            avoid,
            phase,
        });
    }

    if subs.len() >= 2 { Some(subs) } else { None }
}

#[inline]
pub(super) fn rects_overlap(
    a: (usize, usize, usize, usize),
    b: (usize, usize, usize, usize),
) -> bool {
    a.0 < b.2 && b.0 < a.2 && a.1 < b.3 && b.1 < a.3
}

/// Tight bounding box of pixels that `s` can write (`path_bbox ± (brush + 1)` clamped to `s.rect`).
pub(super) fn stroke_write_rect(s: &HealStroke) -> (usize, usize, usize, usize) {
    let (x0, y0, x1, y1) = s.rect;
    if s.path.is_empty() {
        return (x0, y0, x0, y0);
    }
    let mut min_px = i64::MAX;
    let mut max_px = i64::MIN;
    let mut min_py = i64::MAX;
    let mut max_py = i64::MIN;
    for &(px, py) in s.path {
        min_px = min_px.min(px);
        max_px = max_px.max(px);
        min_py = min_py.min(py);
        max_py = max_py.max(py);
    }
    let r = s.brush.saturating_add(1);
    let x0_i = x0 as i64;
    let y0_i = y0 as i64;
    let x1_i = x1 as i64;
    let y1_i = y1 as i64;
    let wx0 = x0_i
        .saturating_add(min_px)
        .saturating_sub(r)
        .clamp(x0_i, x1_i) as usize;
    let wy0 = y0_i
        .saturating_add(min_py)
        .saturating_sub(r)
        .clamp(y0_i, y1_i) as usize;
    let wx1 = x0_i
        .saturating_add(max_px)
        .saturating_add(r.saturating_add(1))
        .clamp(x0_i, x1_i) as usize;
    let wy1 = y0_i
        .saturating_add(max_py)
        .saturating_add(r.saturating_add(1))
        .clamp(y0_i, y1_i) as usize;
    (wx0, wy0, wx1, wy1)
}
