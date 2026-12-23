//! Pyramid levels of the crop: boundary state, gradients, grain floor and valid donors.

use super::*;

pub(super) struct Level {
    pub(super) h: usize,
    pub(super) w: usize,
    pub(super) img: Vec<[f32; 3]>,
    pub(super) hole: Vec<u8>,
    pub(super) hard_bad: Vec<u8>,
    pub(super) speck_bad: Vec<u8>,
    pub(super) grain_floor: (f32, f32, f32, f32),
}

/// Exterior 4-neighbours of `hole` form the Dirichlet boundary; interior hole pixels are solved.
/// A rare extreme collar outlier (`> 6.5 sigma` and `> 0.55` log jump, under 25% of the collar) is
/// released to `NEUMANN` only when no clean film `5..14 px` outside `hole` shares its tone, so a dust
/// crescent past the brush drops out and a line that continues into the scene stays anchored.
pub(super) fn build_boundary_state(
    img: &[[f32; 3]],
    hole: &[u8],
    hard_bad: &[u8],
    speck_bad: &[u8],
    (h, w): (usize, usize),
) -> Vec<u8> {
    let n = h * w;
    let mut raw_collar = vec![false; n];
    let mut collar = vec![false; n];
    for y in 0..h {
        for x in 0..w {
            let p = y * w + x;
            if hole[p] != 0 {
                continue;
            }
            let adj = (y > 0 && hole[p - w] != 0)
                || (y + 1 < h && hole[p + w] != 0)
                || (x > 0 && hole[p - 1] != 0)
                || (x + 1 < w && hole[p + 1] != 0);
            raw_collar[p] = adj && (hard_bad[p] & HARD_AVOID) == 0;
            collar[p] = adj && (hard_bad[p] & HARD_EXCL) == 0;
        }
    }
    if !collar.iter().any(|&c| c) {
        collar = raw_collar;
    }

    let lumas: Vec<f32> = (0..n)
        .filter(|&p| collar[p])
        .map(|p| luma_log(img[p]))
        .collect();
    let mut rim_outlier = vec![false; n];
    if h.min(w) >= 32 && lumas.len() >= 12 {
        let med = median(&lumas);
        let dev: Vec<f32> = lumas.iter().map(|&v| (v - med).abs()).collect();
        let sigma = (1.4826 * median(&dev)).max(0.085);
        let bar = (6.5 * sigma).max(0.55);
        // Compute `ext_dist` lazily when an extreme collar outlier exists.
        let mut ext_dist_opt: Option<Vec<f32>> = None;
        let mut out_n = 0usize;
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                if !collar[p] {
                    continue;
                }
                let lp = luma_log(img[p]);
                if speck_bad[p] == 0 && (lp - med).abs() <= bar {
                    continue;
                }
                let ext_dist = ext_dist_opt.get_or_insert_with(|| {
                    let inv_hole: Vec<u8> = hole.iter().map(|&v| (v == 0) as u8).collect();
                    crate::distance::distance_transform(
                        &inv_hole,
                        h,
                        w,
                        crate::distance::Metric::Chessboard,
                    )
                });
                // Check whether clean exterior film `5..14 px` from `hole` carries this tone.
                let ya = y.saturating_sub(14);
                let yb = (y + 15).min(h);
                let xa = x.saturating_sub(14);
                let xb = (x + 15).min(w);
                let mut clean_cand = 0usize;
                let mut support = 0usize;
                for sy in ya..yb {
                    let row = sy * w;
                    for sx in xa..xb {
                        let sp = row + sx;
                        if ext_dist[sp] >= 5.0
                            && (hard_bad[sp] & HARD_EXCL) == 0
                            && speck_bad[sp] == 0
                        {
                            clean_cand += 1;
                            if (luma_log(img[sp]) - lp).abs() <= 0.28 {
                                support += 1;
                            }
                        }
                    }
                }
                if clean_cand >= 16 && support < 3 {
                    rim_outlier[p] = true;
                    out_n += 1;
                }
            }
        }
        if out_n * 4 > lumas.len() || lumas.len().saturating_sub(out_n) < 6 {
            rim_outlier.fill(false);
        }
    }

    let mut state = vec![CELL_NEUMANN; n];
    for p in 0..n {
        if hole[p] != 0 {
            state[p] = CELL_INTERIOR;
        } else if collar[p] && !rim_outlier[p] {
            state[p] = CELL_DIRICHLET;
        }
    }
    state
}

pub(super) fn max_hole_depth(hole: &[u8], (h, w): (usize, usize)) -> f32 {
    if !hole.iter().any(|&v| v != 0) {
        return 0.0;
    }
    if hole.iter().all(|&v| v != 0) {
        return (h.min(w) as f32 * 0.5).max(1.0);
    }
    let d = crate::distance::distance_transform(hole, h, w, crate::distance::Metric::Chessboard);
    d.into_iter().fold(0.0f32, f32::max).min(h.max(w) as f32)
}

/// Detect isolated 0D point outliers that jump across all 8 orientations (`±3 px` ring).
/// Lines, curves and edges stay aligned with at least one tangent and pass with `dir_dev ≈ 0`.
pub(super) fn detect_point_specks(
    log_y: &[f32],
    hole: &[u8],
    hard_bad: &[u8],
    (h, w): (usize, usize),
    sigma_mult: f32,
    min_bar: f32,
) -> Vec<u8> {
    let n = h * w;
    if h < 8 || w < 8 {
        return vec![0u8; n];
    }
    let mut dir_devs = vec![0.0f32; n];
    for y in 0..h {
        let ym3 = reflect101(y as isize - 3, h);
        let yp3 = reflect101(y as isize + 3, h);
        let ym2 = reflect101(y as isize - 2, h);
        let yp2 = reflect101(y as isize + 2, h);
        let ym1 = reflect101(y as isize - 1, h);
        let yp1 = reflect101(y as isize + 1, h);
        let row = y * w;
        for x in 0..w {
            let xm3 = reflect101(x as isize - 3, w);
            let xp3 = reflect101(x as isize + 3, w);
            let xm2 = reflect101(x as isize - 2, w);
            let xp2 = reflect101(x as isize + 2, w);
            let xm1 = reflect101(x as isize - 1, w);
            let xp1 = reflect101(x as isize + 1, w);
            let ly = log_y[row + x];
            let d_h = (ly - 0.5 * (log_y[row + xm3] + log_y[row + xp3])).abs();
            let d_v = (ly - 0.5 * (log_y[ym3 * w + x] + log_y[yp3 * w + x])).abs();
            let d_d1 = (ly - 0.5 * (log_y[ym2 * w + xm2] + log_y[yp2 * w + xp2])).abs();
            let d_d2 = (ly - 0.5 * (log_y[yp2 * w + xm2] + log_y[ym2 * w + xp2])).abs();
            let d_k1 = (ly - 0.5 * (log_y[ym1 * w + xm2] + log_y[yp1 * w + xp2])).abs();
            let d_k2 = (ly - 0.5 * (log_y[yp1 * w + xm2] + log_y[ym1 * w + xp2])).abs();
            let d_k3 = (ly - 0.5 * (log_y[ym2 * w + xm1] + log_y[yp2 * w + xp1])).abs();
            let d_k4 = (ly - 0.5 * (log_y[yp2 * w + xm1] + log_y[ym2 * w + xp1])).abs();
            let m4 = d_h.min(d_v).min(d_d1.min(d_d2));
            let mk = d_k1.min(d_k2).min(d_k3.min(d_k4));
            dir_devs[row + x] = m4.min(mk);
        }
    }
    let ext_devs: Vec<f32> = (0..n)
        .filter(|&p| hole[p] == 0 && hard_bad[p] == 0)
        .map(|p| dir_devs[p])
        .collect();
    let dev_bar = if ext_devs.len() >= 16 {
        (sigma_mult * (1.4826 * median(&ext_devs)).max(0.05)).max(min_bar)
    } else {
        min_bar.max(0.55)
    };
    (0..n)
        .map(|p| (hole[p] == 0 && (hard_bad[p] & HARD_AVOID) == 0 && dir_devs[p] > dev_bar) as u8)
        .collect()
}

/// Clean exterior grain power at this level, `(s_floor, g_floor, tone_floor, xform_pen)`, from
/// `||img - s5||^2`, `||grad - grad_s5||^2` and `||s5 - s_bg||^2`. Each level measures its own,
/// because dye clouds are spatially correlated; the floors dead-zone patch-mean noise so PatchMatch
/// copies whole dye-cloud clumps.
pub(super) fn measure_grain_floor(
    img: &[[f32; 3]],
    hard_bad: &[u8],
    speck_bad: &[u8],
    (h, w): (usize, usize),
) -> (f32, f32, f32, f32) {
    let n = h * w;
    if n < 16 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let s5 = smooth3_rgb(&smooth3_rgb(img, (h, w)), (h, w));
    let box_rad = (h.min(w) as isize / 8).clamp(3, 5);
    let s_bg = smooth_box_rgb(&s5, box_rad, (h, w));
    let (gx_raw, gy_raw) = compute_luma_gradients(img, (h, w));
    let (gx_sm, gy_sm) = compute_luma_gradients(&s5, (h, w));

    let mut hp2_samples = Vec::new();
    let mut gp2_samples = Vec::new();
    let mut tp2_samples = Vec::new();
    let stride = (n / 4096).max(1);
    for p in (0..n).step_by(stride) {
        if hard_bad[p] == 0 && speck_bad[p] == 0 {
            let d0 = img[p][0] - s5[p][0];
            let d1 = img[p][1] - s5[p][1];
            let d2 = img[p][2] - s5[p][2];
            hp2_samples.push(d0 * d0 + d1 * d1 + d2 * d2);
            let dg0 = gx_raw[p] - gx_sm[p];
            let dg1 = gy_raw[p] - gy_sm[p];
            gp2_samples.push(dg0 * dg0 + dg1 * dg1);
            let t0 = s5[p][0] - s_bg[p][0];
            let t1 = s5[p][1] - s_bg[p][1];
            let t2 = s5[p][2] - s_bg[p][2];
            tp2_samples.push(t0 * t0 + t1 * t1 + t2 * t2);
        }
    }
    if hp2_samples.len() >= 8 {
        hp2_samples.sort_by(f32::total_cmp);
        gp2_samples.sort_by(f32::total_cmp);
        tp2_samples.sort_by(f32::total_cmp);
        let med_hp2 = hp2_samples[hp2_samples.len() / 2];
        let med_gp2 = gp2_samples[gp2_samples.len() / 2];
        let q25_hp2 = hp2_samples[hp2_samples.len() / 4];
        let q25_gp2 = gp2_samples[gp2_samples.len() / 4];
        let q25_tp2 = tp2_samples[tp2_samples.len() / 4];
        // Background `q25` grain shrinkage penalty for `rot != 0`: unaffected by foreground arcs
        // on small coarse crops while scaling unclamped on high-ISO grainy scans.
        let xform_grain_pen = (4.5 * q25_hp2 + 4.0 * q25_gp2).min(1.5);
        (
            (4.0 * med_hp2).min(0.20),
            (4.0 * med_gp2).min(0.08),
            (5.5 * q25_tp2).min(0.14),
            xform_grain_pen,
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    }
}

pub(super) fn downsample_level(prev: &Level) -> Level {
    let (ch, cw) = (prev.h.div_ceil(2), prev.w.div_ceil(2));
    let cn = ch * cw;
    let mut img = vec![[0.0f32; 3]; cn];
    let mut hole = vec![0u8; cn];
    let mut hard_bad = vec![0u8; cn];
    let mut speck_bad = vec![0u8; cn];

    for cy in 0..ch {
        for cx in 0..cw {
            let mut clean_acc = [0.0f32; 3];
            let mut clean_n = 0u32;
            let mut all_acc = [0.0f32; 3];
            let mut all_n = 0u32;
            let mut any_hard = 0u8;
            let mut speck_n = 0u32;
            for dy in 0..2 {
                let fy = 2 * cy + dy;
                if fy >= prev.h {
                    continue;
                }
                for dx in 0..2 {
                    let fx = 2 * cx + dx;
                    if fx >= prev.w {
                        continue;
                    }
                    let fp = fy * prev.w + fx;
                    let v = prev.img[fp];
                    all_acc[0] += v[0];
                    all_acc[1] += v[1];
                    all_acc[2] += v[2];
                    all_n += 1;
                    if prev.hole[fp] == 0 {
                        clean_acc[0] += v[0];
                        clean_acc[1] += v[1];
                        clean_acc[2] += v[2];
                        clean_n += 1;
                    }
                    if prev.hard_bad[fp] != 0 {
                        any_hard |= prev.hard_bad[fp];
                    }
                    if prev.speck_bad[fp] != 0 {
                        speck_n += 1;
                    }
                }
            }
            let cp = cy * cw + cx;
            if clean_n > 0 {
                let inv = 1.0 / clean_n as f32;
                img[cp] = [clean_acc[0] * inv, clean_acc[1] * inv, clean_acc[2] * inv];
                hole[cp] = 0;
            } else {
                let inv = 1.0 / all_n.max(1) as f32;
                img[cp] = [all_acc[0] * inv, all_acc[1] * inv, all_acc[2] * inv];
                hole[cp] = 1;
            }
            hard_bad[cp] = any_hard;
            speck_bad[cp] = (speck_n >= 2) as u8;
        }
    }
    if ch.min(cw) >= 32 {
        let coarse_log_y: Vec<f32> = img.iter().map(|&v| luma_log(v)).collect();
        let multi_speck = detect_point_specks(&coarse_log_y, &hole, &hard_bad, (ch, cw), 7.5, 0.55);
        for (sb, &ms) in speck_bad.iter_mut().zip(&multi_speck) {
            *sb |= ms;
        }
    }
    let m = measure_grain_floor(&img, &hard_bad, &speck_bad, (ch, cw));
    let grain_floor = (
        m.0.min(prev.grain_floor.0 * 0.85),
        m.1.min(prev.grain_floor.1 * 0.85),
        m.2.min(prev.grain_floor.2 * 0.85),
        m.3.min(prev.grain_floor.3 * 0.85),
    );
    Level {
        h: ch,
        w: cw,
        img,
        hole,
        hard_bad,
        speck_bad,
        grain_floor,
    }
}

#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
pub(super) fn compute_luma_gradients(
    img: &[[f32; 3]],
    (h, w): (usize, usize),
) -> (Vec<f32>, Vec<f32>) {
    let n = h * w;
    let luma: Vec<f32> = img.iter().map(|&v| luma_log(v)).collect();
    let mut gx = vec![0.0f32; n];
    let mut gy = vec![0.0f32; n];
    for y in 0..h {
        let ym = y.saturating_sub(1) * w;
        let yr = y * w;
        let yp = (y + 1).min(h - 1) * w;
        if w >= 2 {
            gx[yr] = 0.5 * (luma[yr + 1] - luma[yr]);
            for x in 1..w - 1 {
                gx[yr + x] = 0.5 * (luma[yr + x + 1] - luma[yr + x - 1]);
            }
            gx[yr + w - 1] = 0.5 * (luma[yr + w - 1] - luma[yr + w - 2]);
        }
        let su = &luma[ym..ym + w];
        let sd = &luma[yp..yp + w];
        let dst_y = &mut gy[yr..yr + w];
        for ((dy_out, &d), &u) in dst_y.iter_mut().zip(sd).zip(su) {
            *dy_out = 0.5 * (d - u);
        }
    }
    (gx, gy)
}

#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
pub(super) fn compute_rgb_gradients(
    img: &[[f32; 3]],
    (h, w): (usize, usize),
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let n = h * w;
    let mut gx = vec![[0.0f32; 3]; n];
    let mut gy = vec![[0.0f32; 3]; n];
    for y in 0..h {
        let ym = y.saturating_sub(1) * w;
        let yr = y * w;
        let yp = (y + 1).min(h - 1) * w;
        if w >= 2 {
            let l0 = img[yr];
            let r0 = img[yr + 1];
            gx[yr] = [
                0.5 * (r0[0] - l0[0]),
                0.5 * (r0[1] - l0[1]),
                0.5 * (r0[2] - l0[2]),
            ];
            for x in 1..w - 1 {
                let l = img[yr + x - 1];
                let r = img[yr + x + 1];
                gx[yr + x] = [
                    0.5 * (r[0] - l[0]),
                    0.5 * (r[1] - l[1]),
                    0.5 * (r[2] - l[2]),
                ];
            }
            let ll = img[yr + w - 2];
            let rl = img[yr + w - 1];
            gx[yr + w - 1] = [
                0.5 * (rl[0] - ll[0]),
                0.5 * (rl[1] - ll[1]),
                0.5 * (rl[2] - ll[2]),
            ];
        }
        let su = &img[ym..ym + w];
        let sd = &img[yp..yp + w];
        let dst_y = &mut gy[yr..yr + w];
        for ((dy_out, &d), &u) in dst_y.iter_mut().zip(sd).zip(su) {
            *dy_out = [
                0.5 * (d[0] - u[0]),
                0.5 * (d[1] - u[1]),
                0.5 * (d[2] - u[2]),
            ];
        }
    }
    (gx, gy)
}

/// Valid donor centres where the 5x5 patch avoids holes, `avoid` masks and unclicked dust.
pub(super) fn collect_valid_donors(lvl: &Level) -> (Vec<bool>, Vec<(i32, i32)>) {
    let (h, w) = (lvl.h, lvl.w);
    let n = h * w;
    let scan_pixels = |allow_skirt: bool, allow_dead: bool| -> (Vec<bool>, Vec<(i32, i32)>) {
        let mut ok = vec![false; n];
        let mut list = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                if lvl.hole[p] != 0 || (lvl.hard_bad[p] & HARD_AVOID) != 0 {
                    continue;
                }
                if !allow_dead && (lvl.hard_bad[p] & HARD_DEAD) != 0 {
                    continue;
                }
                if !allow_skirt && (lvl.hard_bad[p] & HARD_SKIRT) != 0 {
                    continue;
                }
                ok[p] = true;
                list.push((x as i32, y as i32));
            }
        }
        (ok, list)
    };

    if h <= (2 * R_PATCH) as usize || w <= (2 * R_PATCH) as usize {
        for (allow_skirt, allow_dead) in [(false, false), (true, false), (true, true)] {
            let (ok, list) = scan_pixels(allow_skirt, allow_dead);
            if !list.is_empty() {
                return (ok, list);
            }
        }
        return (vec![false; n], Vec::new());
    }

    let rp = R_PATCH as usize;
    let try_mask = |src_bad: &[u8]| -> (Vec<bool>, Vec<(i32, i32)>) {
        // Separable O(N) 5x5 dilation of `src_bad`.
        let mut h_dil = vec![0u8; n];
        for y in 0..h {
            let row = y * w;
            for x in rp..w - rp {
                let s = &src_bad[row + x - rp..=row + x + rp];
                h_dil[row + x] = (s[0] | s[1] | s[2] | s[3] | s[4] != 0) as u8;
            }
        }
        let mut ok = vec![false; n];
        let mut list = Vec::new();
        for y in rp..h - rp {
            for x in rp..w - rp {
                let mut any = 0u8;
                for dy in -R_PATCH..=R_PATCH {
                    any |= h_dil[(y as isize + dy) as usize * w + x];
                }
                if any == 0 {
                    ok[y * w + x] = true;
                    list.push((x as i32, y as i32));
                }
            }
        }
        (ok, list)
    };

    let combined: Vec<u8> = lvl
        .hard_bad
        .iter()
        .zip(&lvl.speck_bad)
        .map(|(&hb, &sb)| hb | sb)
        .collect();
    let (ok, list) = try_mask(&combined);
    if list.len() >= 16 {
        return (ok, list);
    }
    // Relax `speck_bad` first while keeping skirt, dead margin and `avoid` excluded.
    let (ok_hard, list_hard) = try_mask(&lvl.hard_bad);
    if !list_hard.is_empty() {
        return (ok_hard, list_hard);
    }
    // Relax `HARD_SKIRT` next, never relaxing `HARD_AVOID`.
    let hole_or_excl: Vec<u8> = lvl
        .hole
        .iter()
        .zip(&lvl.hard_bad)
        .map(|(&hv, &hb)| hv | (hb & HARD_EXCL))
        .collect();
    let (ok_no_skirt, list_no_skirt) = try_mask(&hole_or_excl);
    if !list_no_skirt.is_empty() {
        return (ok_no_skirt, list_no_skirt);
    }
    for (allow_skirt, allow_dead) in [(false, false), (true, false), (true, true)] {
        let (ok_px, list_px) = scan_pixels(allow_skirt, allow_dead);
        if !list_px.is_empty() {
            return (ok_px, list_px);
        }
    }
    (vec![false; n], Vec::new())
}

/// Active target patch centres: every pixel within `R_PATCH` of `hole != 0` via separable 5x5 dilation.
pub(super) fn collect_active_targets(
    hole: &[u8],
    (h, w): (usize, usize),
) -> (Vec<bool>, Vec<(i32, i32)>) {
    let n = h * w;
    let rp = R_PATCH as usize;
    let mut h_dil = vec![false; n];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let xa = x.saturating_sub(rp);
            let xb = (x + rp + 1).min(w);
            let mut any = 0u8;
            for &v in &hole[row + xa..row + xb] {
                any |= v;
            }
            h_dil[row + x] = any != 0;
        }
    }
    let mut active = vec![false; n];
    let mut list = Vec::new();
    for y in 0..h {
        let ya = y.saturating_sub(rp);
        let yb = (y + rp + 1).min(h);
        for x in 0..w {
            let mut touches = false;
            for ny in ya..yb {
                if h_dil[ny * w + x] {
                    touches = true;
                    break;
                }
            }
            if touches {
                active[y * w + x] = true;
                list.push((x as i32, y as i32));
            }
        }
    }
    (active, list)
}

/// 3x3 erosion of `donor_ok` (`±3 px` clean around `(qx, qy)`, `±4..5 px` from `cover` incl. `skirt`)
/// so rotated/scaled `5x5` patches (`max corner = 2.83 px`) stay clear of holes and dust while keeping
/// coarse pyramid levels (`h >= 7`) open for curved shoulder matching.
pub(super) fn build_donor_ok_rot(donor_ok: &[bool], (h, w): (usize, usize)) -> Vec<bool> {
    let n = h * w;
    if h <= 6 || w <= 6 {
        return vec![false; n];
    }
    let mut row_ok = vec![false; n];
    for y in 0..h {
        let r = y * w;
        for x in 1..w - 1 {
            row_ok[r + x] = donor_ok[r + x - 1] && donor_ok[r + x] && donor_ok[r + x + 1];
        }
    }
    let mut out = vec![false; n];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            out[y * w + x] =
                row_ok[(y - 1) * w + x] && row_ok[y * w + x] && row_ok[(y + 1) * w + x];
        }
    }
    out
}

#[inline]
pub(super) fn is_donor_valid(
    e: NnfEntry,
    donor_ok: &[bool],
    donor_ok_rot: &[bool],
    (h, w): (usize, usize),
) -> bool {
    let (qx, qy) = e.nearest_px();
    if qx < 0 || qx >= w as i32 || qy < 0 || qy >= h as i32 {
        return false;
    }
    let idx = qy as usize * w + qx as usize;
    if e.rot == 0 {
        donor_ok[idx]
    } else {
        donor_ok_rot[idx]
    }
}
