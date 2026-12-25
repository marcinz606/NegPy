//! Multi-scale PatchMatch and Image Melding in log-transmittance space for manual heal strokes.
//!
//! Deterministic across platforms and core counts via SplitMix64 and fixed-order relaxation.

use std::ops::Range;

use multiversion::multiversion;
use rayon::prelude::*;

use crate::mathf::{np_expf, np_logf};
use crate::morph::{self, Kernel, Op};
use crate::stats::median;

mod level;
mod patchmatch;
mod poisson;
mod sample;
mod strokes;
#[cfg(test)]
mod tests;
mod xform;

use level::*;
use patchmatch::*;
use poisson::*;
use sample::*;
use strokes::*;
use xform::*;

/// Upper bound on a heal brush radius in pixels (guards arithmetic and circle rasterization).
pub const MAX_HEAL_BRUSH: i64 = 4096;

const LOG_FLOOR: f32 = 1.0e-5;
const LOG_CEIL: f32 = 64.0;
const LUMA_R: f32 = 0.2974;
const LUMA_G: f32 = 0.6273;
const LUMA_B: f32 = 0.0753;

const R_PATCH: isize = 2; // 5x5 patches
/// Fewest pixels that repay a rayon job of their own.
const MIN_JOB_PX: usize = 32_768;
/// The same for patches and solver cells, which cost far more each.
const MIN_JOB_CELLS: usize = 512;
const SCREEN_LAMBDA: f32 = 0.08;
const CELL_NEUMANN: u8 = 0;
const CELL_INTERIOR: u8 = 1;
const CELL_DIRICHLET: u8 = 2;

const HARD_SKIRT: u8 = 1;
const HARD_DEAD: u8 = 2;
const HARD_AVOID: u8 = 4;
const HARD_EXCL: u8 = HARD_DEAD | HARD_AVOID;

#[inline]
fn valid_rgb_buf(buf: &[f32], (h, w): (usize, usize)) -> bool {
    h.checked_mul(w)
        .and_then(|n| n.checked_mul(3))
        .is_some_and(|len| len == buf.len())
}

#[inline]
fn context_pad(brush: i64, min_span: f64) -> isize {
    let bf = brush as f64;
    let extra = (0.4 * min_span + 2.0 * bf).min(120.0);
    (bf + (7.6 * bf).clamp(20.0, 384.0).max(extra)) as isize
}

/// One manual heal stroke in buffer pixel coordinates.
pub struct HealStroke<'a> {
    /// Working crop `(x0, y0, x1, y1)` in the full buffer.
    pub rect: (usize, usize, usize, usize),
    /// Smoothed polyline in crop coordinates.
    pub path: &'a [(i64, i64)],
    /// Brush radius in whole pixels (`>= 1`).
    pub brush: i64,
    /// Optional `ch * cw` mask of pixels to exclude from the donor pool (other strokes).
    pub avoid: Option<&'a [u8]>,
}

type HealWrites = Vec<(usize, [f32; 3])>;
type CropLog = (Vec<[f32; 3]>, Vec<f32>, Vec<f32>, Vec<bool>);

fn load_crop_log(
    img: &[f32],
    w: usize,
    (x0, y0): (usize, usize),
    (ch, cw): (usize, usize),
) -> CropLog {
    let n = ch * cw;
    let mut l0 = vec![[0.0f32; 3]; n];
    let mut log_y = vec![0.0f32; n];
    let mut lin_y = vec![0.0f32; n];
    let mut non_finite = vec![false; n];
    l0.par_chunks_mut(cw)
        .zip(log_y.par_chunks_mut(cw))
        .zip(lin_y.par_chunks_mut(cw))
        .zip(non_finite.par_chunks_mut(cw))
        .with_min_len(MIN_JOB_PX.div_ceil(cw))
        .enumerate()
        .for_each(|(y, (((l0, log_y), lin_y), nf))| {
            let src = &img[3 * ((y0 + y) * w + x0)..][..3 * cw];
            load_row_log(src.as_chunks().0, l0, log_y, lin_y, nf);
        });
    (l0, log_y, lin_y, non_finite)
}

#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn load_row_log(
    src: &[[f32; 3]],
    l0: &mut [[f32; 3]],
    log_y: &mut [f32],
    lin_y: &mut [f32],
    non_finite: &mut [bool],
) {
    for (x, px) in src.iter().enumerate() {
        non_finite[x] = !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite();
        let c0 = sanitize_trans(px[0]);
        let c1 = sanitize_trans(px[1]);
        let c2 = sanitize_trans(px[2]);
        lin_y[x] = (c0 * LUMA_R + c1 * LUMA_G) + c2 * LUMA_B;
        let lr = [np_logf(c0), np_logf(c1), np_logf(c2)];
        l0[x] = lr;
        log_y[x] = luma_log(lr);
    }
}

#[allow(clippy::too_many_arguments)]
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn encode_crop_writes(
    cover: &[u8],
    has_donor: &[bool],
    copied: &[[f32; 3]],
    shading: &[[f32; 3]],
    finest_img: &[[f32; 3]],
    (x0, y0): (usize, usize),
    (ch, cw): (usize, usize),
    w: usize,
) -> HealWrites {
    let mut writes = Vec::new();
    for y in 0..ch {
        for x in 0..cw {
            let p = y * cw + x;
            if cover[p] == 0 {
                continue;
            }
            let mut px = [0.0f32; 3];
            for c in 0..3 {
                let val = if has_donor[p] {
                    copied[p][c] + shading[p][c]
                } else {
                    finest_img[p][c]
                };
                px[c] = np_expf(val.clamp(-16.0, 8.0)).max(0.0);
            }
            writes.push(((y0 + y) * w + x0 + x, px));
        }
    }
    writes
}

fn compute_heal_patch(img: &[f32], (h, w): (usize, usize), s: &HealStroke) -> Option<HealWrites> {
    if !valid_rgb_buf(img, (h, w)) || s.brush < 1 || s.brush > MAX_HEAL_BRUSH {
        return None;
    }
    let (mut x0, mut y0, mut x1, mut y1) = s.rect;
    if x0 >= x1 || y0 >= y1 || x1 > w || y1 > h {
        return None;
    }
    let (mut ch, mut cw) = (y1 - y0, x1 - x0);
    let mut n = ch.checked_mul(cw)?;
    if let Some(av) = s.avoid
        && av.len() != n
    {
        return None;
    }
    if s.path.is_empty() {
        return Some(Vec::new());
    }

    let brush = s.brush;
    let mut shifted_path: Option<Vec<(i64, i64)>> = None;
    if s.avoid.is_none() && n > 262_144 {
        let r_clip = (2 * brush + 4) as f64;
        let bounds = (-r_clip, -r_clip, cw as f64 + r_clip, ch as f64 + r_clip);
        let mut px_min = f64::INFINITY;
        let mut px_max = f64::NEG_INFINITY;
        let mut py_min = f64::INFINITY;
        let mut py_max = f64::NEG_INFINITY;
        let mut any_hit = false;
        if s.path.len() == 1 {
            let p = (s.path[0].0 as f64, s.path[0].1 as f64);
            if let Some((ca, _)) = clip_segment_f64(p, p, bounds) {
                px_min = ca.0;
                px_max = ca.0;
                py_min = ca.1;
                py_max = ca.1;
                any_hit = true;
            }
        } else {
            for pair in s.path.windows(2) {
                let a = (pair[0].0 as f64, pair[0].1 as f64);
                let b = (pair[1].0 as f64, pair[1].1 as f64);
                if let Some((ca, cb)) = clip_segment_f64(a, b, bounds) {
                    px_min = px_min.min(ca.0.min(cb.0));
                    px_max = px_max.max(ca.0.max(cb.0));
                    py_min = py_min.min(ca.1.min(cb.1));
                    py_max = py_max.max(ca.1.max(cb.1));
                    any_hit = true;
                }
            }
        }
        if !any_hit {
            return Some(Vec::new());
        }
        let cx_min = px_min.clamp(0.0, cw as f64);
        let cx_max = px_max.clamp(0.0, cw as f64);
        let cy_min = py_min.clamp(0.0, ch as f64);
        let cy_max = py_max.clamp(0.0, ch as f64);
        let min_span = (cx_max - cx_min).min(cy_max - cy_min);
        let tight_pad = context_pad(brush, min_span) + 16;
        let tx0 = (libm::floor(cx_min) as isize)
            .saturating_sub(tight_pad)
            .clamp(0, cw as isize) as usize;
        let ty0 = (libm::floor(cy_min) as isize)
            .saturating_sub(tight_pad)
            .clamp(0, ch as isize) as usize;
        let tx1 = (libm::ceil(cx_max) as isize)
            .saturating_add(tight_pad + 1)
            .clamp(0, cw as isize) as usize;
        let ty1 = (libm::ceil(cy_max) as isize)
            .saturating_add(tight_pad + 1)
            .clamp(0, ch as isize) as usize;
        if tx0 < tx1 && ty0 < ty1 && (tx1 - tx0) * (ty1 - ty0) < (n / 4) * 3 {
            shifted_path = Some(
                s.path
                    .iter()
                    .map(|&(px, py)| (px.saturating_sub(tx0 as i64), py.saturating_sub(ty0 as i64)))
                    .collect(),
            );
            x1 = x0 + tx1;
            y1 = y0 + ty1;
            x0 += tx0;
            y0 += ty0;
            cw = x1 - x0;
            ch = y1 - y0;
            n = ch * cw;
        }
    }
    let path_ref: &[(i64, i64)] = shifted_path.as_deref().unwrap_or(s.path);

    let mut cover = vec![0u8; n];
    rasterize_stroke_clipped(&mut cover, cw, ch, path_ref, brush);
    if !cover.iter().any(|&c| c != 0) || cover.iter().all(|&c| c != 0) {
        return Some(Vec::new());
    }

    let (l0, log_y, lin_y, non_finite) = load_crop_log(img, w, (x0, y0), (ch, cw));

    // Dilate `cover` by a PSF skirt (`collect_valid_donors` adds another `R_PATCH = 2` px)
    // so donor patches clear soft defect rims while staying close enough to follow curves.
    let margin = (brush as usize / 8).clamp(1, 6);
    let m_side = 2 * margin + 1;
    let m_cells = morph::ellipse_kernel(m_side, m_side);
    let mut skirt = vec![0u8; n];
    morph::morphology_mask(
        &cover,
        &mut skirt,
        (ch, cw, 1),
        Op::Dilate,
        Kernel {
            mask: &m_cells,
            w: m_side,
            h: m_side,
        },
        1,
        crate::filter::Border::Constant,
    )?;

    let mut skirt_or_nf = vec![0u8; n];
    for p in 0..n {
        if skirt[p] != 0 {
            skirt_or_nf[p] |= HARD_SKIRT;
        }
        if non_finite[p] {
            skirt_or_nf[p] |= HARD_AVOID;
        }
    }
    let speck_0 = detect_point_specks(&log_y, &cover, &skirt_or_nf, (ch, cw), 6.5, 0.45);
    drop(skirt_or_nf);
    let mut severe_speck: Vec<bool> = speck_0.iter().map(|&v| v != 0).collect();

    let dst_lumas: Vec<f32> = (0..n)
        .filter(|&p| cover[p] == 0 && !severe_speck[p] && !non_finite[p])
        .map(|p| lin_y[p])
        .collect();
    let dst_live = !dst_lumas.is_empty() && median(&dst_lumas) > 5.0e-3;
    drop(dst_lumas);

    let mut hard_bad = vec![0u8; n];
    for p in 0..n {
        let av = s.avoid.is_some_and(|m| m[p] != 0);
        let dead = dst_live && lin_y[p] < 2.0e-4;
        let mut hb = 0u8;
        if skirt[p] != 0 {
            hb |= HARD_SKIRT;
        }
        if dead {
            hb |= HARD_DEAD;
        }
        if av || non_finite[p] {
            hb |= HARD_AVOID;
        }
        hard_bad[p] = hb;
    }
    drop(skirt);
    drop(lin_y);

    let ext_ly0: Vec<f32> = (0..n)
        .filter(|&p| cover[p] == 0 && (hard_bad[p] & HARD_EXCL) == 0 && !severe_speck[p])
        .map(|p| log_y[p])
        .collect();
    let med_ly0 = if !ext_ly0.is_empty() {
        Some(median(&ext_ly0))
    } else {
        None
    };
    drop(ext_ly0);

    let s5_l0 = smooth3_rgb(&smooth3_rgb(&l0, (ch, cw)), (ch, cw));
    let hole_depth_0 = max_hole_depth(&cover, (ch, cw));
    let grain_floor = measure_grain_floor(&l0, &hard_bad, &speck_0, (ch, cw));

    // Build coarse-to-fine pyramid until the hole's inner depth drops to <= 2 px.
    let mut pyramid = vec![Level {
        h: ch,
        w: cw,
        img: l0.clone(),
        hole: cover.clone(),
        hard_bad,
        speck_bad: speck_0,
        grain_floor,
    }];
    while pyramid.len() < 9 {
        let last = pyramid.last().unwrap();
        if last.h.min(last.w) < 16 || max_hole_depth(&last.hole, (last.h, last.w)) <= 2.0 {
            break;
        }
        let next = downsample_level(last);
        if !next.hole.iter().any(|&v| v != 0) {
            break;
        }
        pyramid.push(next);
    }

    // Back-project multi-scale point specks onto finer levels so level-0 random search
    // also excludes wide `8K`/`12K` dust blobs whose interiors look flat in a `±3 px` ring.
    if pyramid.len() > 1
        && let Some(med_y) = med_ly0
    {
        for lvl_idx in (1..pyramid.len()).rev() {
            let (ch_c, cw_c) = (pyramid[lvl_idx].h, pyramid[lvl_idx].w);
            let coarse_sb = pyramid[lvl_idx].speck_bad.clone();
            let fine = &mut pyramid[lvl_idx - 1];
            for fy in 0..fine.h {
                let cy = (fy / 2).min(ch_c - 1);
                for fx in 0..fine.w {
                    let cx = (fx / 2).min(cw_c - 1);
                    if coarse_sb[cy * cw_c + cx] != 0 {
                        let fp = fy * fine.w + fx;
                        if fine.hole[fp] == 0
                            && (fine.hard_bad[fp] & HARD_AVOID) == 0
                            && (luma_log(fine.img[fp]) - med_y).abs() > 0.35
                        {
                            fine.speck_bad[fp] = 1;
                        }
                    }
                }
            }
        }
        for (sv, &sb) in severe_speck.iter_mut().zip(&pyramid[0].speck_bad) {
            if sb != 0 {
                *sv = true;
            }
        }
    }
    drop(log_y);

    // Seed the coarsest level's hole with harmonic Laplace interpolation.
    {
        let top = pyramid.last_mut().unwrap();
        let bstate = build_boundary_state(
            &top.img,
            &top.hole,
            &top.hard_bad,
            &top.speck_bad,
            (top.h, top.w),
        );
        if bstate.contains(&CELL_DIRICHLET) {
            let init = solve_harmonic_init(&bstate, &top.img, (top.h, top.w));
            for ((dst, &hv), &iv) in top.img.iter_mut().zip(&top.hole).zip(&init) {
                if hv != 0 {
                    *dst = iv;
                }
            }
        } else {
            let mut sum = [0.0f64; 3];
            let mut cnt = 0usize;
            for p in 0..top.h * top.w {
                if top.hole[p] == 0 && (top.hard_bad[p] & HARD_EXCL) == 0 {
                    sum[0] += top.img[p][0] as f64;
                    sum[1] += top.img[p][1] as f64;
                    sum[2] += top.img[p][2] as f64;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let mean = [
                    (sum[0] / cnt as f64) as f32,
                    (sum[1] / cnt as f64) as f32,
                    (sum[2] / cnt as f64) as f32,
                ];
                for (dst, &hv) in top.img.iter_mut().zip(&top.hole) {
                    if hv != 0 {
                        *dst = mean;
                    }
                }
            }
        }
    }

    // Solve coarse-to-fine.
    let num_levels = pyramid.len();
    let mut prev_nnf: Option<OwnedNnf> = None;
    for lvl_idx in (0..num_levels).rev() {
        let coarse_ref = prev_nnf.as_ref().map(|(v, dims)| (v.as_slice(), *dims));
        let (nnf, _) = solve_level(&mut pyramid[lvl_idx], coarse_ref, lvl_idx);
        let dims = (pyramid[lvl_idx].h, pyramid[lvl_idx].w);
        if lvl_idx > 0 {
            let coarse_img = pyramid[lvl_idx].img.clone();
            let fine = &mut pyramid[lvl_idx - 1];
            for y in 0..fine.h {
                let cy = (y / 2).min(dims.0 - 1);
                for x in 0..fine.w {
                    let fp = y * fine.w + x;
                    if fine.hole[fp] != 0 {
                        let cx = (x / 2).min(dims.1 - 1);
                        fine.img[fp] = coarse_img[cy * dims.1 + cx];
                    }
                }
            }
        }
        prev_nnf = Some((nnf, dims));
    }

    let finest = pyramid.swap_remove(0);
    drop(pyramid);
    let (nnf_0, _) = prev_nnf.unwrap();
    let (donor_ok_0, donor_list_0) = collect_valid_donors(&finest);
    let donor_ok_rot_0 = build_donor_ok_rot(&donor_ok_0, (ch, cw));

    let clean_src: Vec<bool> = (0..n)
        .map(|p| {
            cover[p] == 0
                && !severe_speck[p]
                && !non_finite[p]
                && (finest.hard_bad[p] & HARD_EXCL) == 0
        })
        .collect();
    let clean_donors_0: Vec<(i32, i32)> = donor_list_0
        .into_iter()
        .filter(|&(dx, dy)| clean_src[dy as usize * cw + dx as usize])
        .collect();

    let mut has_donor = vec![false; n];
    let mut donors = vec![NnfEntry::int(0, 0); n];
    for y in 0..ch {
        for x in 0..cw {
            let p = y * cw + x;
            if cover[p] == 0 {
                continue;
            }
            let mut de = nnf_0[p];
            let (mut qx, mut qy) = de.nearest_px();
            qx = qx.clamp(0, cw as i32 - 1);
            qy = qy.clamp(0, ch as i32 - 1);
            let mut q = qy as usize * cw + qx as usize;
            if de.rot != 0 && !donor_ok_rot_0[q] {
                de = NnfEntry::int(qx, qy);
            }
            if (!donor_ok_0[q] || !clean_src[q]) && !clean_donors_0.is_empty() {
                let mut found = None;
                // Prefer coherent continuation from resolved left/top neighbors first.
                for (has_nbr, np, sx_step, sy_step) in [
                    (x > 0 && has_donor[p - 1], p.wrapping_sub(1), 1i32, 0i32),
                    (y > 0 && has_donor[p - cw], p.wrapping_sub(cw), 0, 1),
                ] {
                    if has_nbr {
                        let (nx, ny) = donors[np].step_target(sx_step, sy_step).nearest_px();
                        if nx >= 0 && nx < cw as i32 && ny >= 0 && ny < ch as i32 {
                            let nq = ny as usize * cw + nx as usize;
                            if donor_ok_0[nq] && clean_src[nq] {
                                found = Some((nx, ny));
                                break;
                            }
                        }
                    }
                }
                if found.is_none() {
                    'ring: for rad in 1..=12i32 {
                        for dy in -rad..=rad {
                            for dx in -rad..=rad {
                                if dx.abs().max(dy.abs()) != rad {
                                    continue;
                                }
                                let sx = qx + dx;
                                let sy = qy + dy;
                                if sx >= 0 && sx < cw as i32 && sy >= 0 && sy < ch as i32 {
                                    let sq = sy as usize * cw + sx as usize;
                                    if donor_ok_0[sq] && clean_src[sq] {
                                        found = Some((sx, sy));
                                        break 'ring;
                                    }
                                }
                            }
                        }
                    }
                }
                let (nx, ny) = found.unwrap_or_else(|| {
                    let mut best = clean_donors_0[0];
                    let mut best_d2 = i64::MAX;
                    let stride = (clean_donors_0.len() / 256).max(1);
                    for &(dx, dy) in clean_donors_0.iter().step_by(stride) {
                        let d2 = (dx as i64 - x as i64).pow(2) + (dy as i64 - y as i64).pow(2);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best = (dx, dy);
                        }
                    }
                    best
                });
                qx = nx;
                qy = ny;
                q = qy as usize * cw + qx as usize;
                de = NnfEntry::int(qx, qy);
            }
            if clean_src[q] {
                donors[p] = de;
                has_donor[p] = true;
            }
        }
    }

    // Remove isolated 1x1 confetti donor islands inside `cover` strictly within the scan's own
    // measured grain variance (`despeckle_bar`), preserving grainless 1-px curve pivots untouched.
    let despeckle_bar = 1.5 * (grain_floor.0 + grain_floor.2);
    if despeckle_bar > 2.0e-3 {
        for _ in 0..2 {
            let prev_donors = donors.clone();
            for y in 0..ch {
                for x in 0..cw {
                    let p = y * cw + x;
                    if !has_donor[p] {
                        continue;
                    }
                    let de = prev_donors[p];
                    let nbrs = [
                        (x as i32 - 1, y as i32, 1i32, 0i32),
                        (x as i32 + 1, y as i32, -1, 0),
                        (x as i32, y as i32 - 1, 0, 1),
                        (x as i32, y as i32 + 1, 0, -1),
                    ];
                    let mut coh_self = 0u8;
                    for &(nx, ny, sx, sy) in &nbrs {
                        if nx >= 0 && nx < cw as i32 && ny >= 0 && ny < ch as i32 {
                            let np = ny as usize * cw + nx as usize;
                            if has_donor[np] && entries_coherent(prev_donors[np], sx, sy, de) {
                                coh_self += 1;
                            }
                        }
                    }
                    if coh_self > 0 {
                        continue;
                    }
                    let mut best_cand = None;
                    let mut best_votes = 0u8;
                    let mut best_err = f32::INFINITY;
                    for &(nx, ny, sx, sy) in &nbrs {
                        if nx < 0 || nx >= cw as i32 || ny < 0 || ny >= ch as i32 {
                            continue;
                        }
                        let np = ny as usize * cw + nx as usize;
                        if !has_donor[np] {
                            continue;
                        }
                        let cand = prev_donors[np].step_target(sx, sy);
                        if !is_donor_valid(cand, &donor_ok_0, &donor_ok_rot_0, (ch, cw)) {
                            continue;
                        }
                        let (cqx, cqy) = cand.nearest_px();
                        let cq = cqy as usize * cw + cqx as usize;
                        if !clean_src[cq] {
                            continue;
                        }
                        let mut votes = 0u8;
                        for &(mx, my, msx, msy) in &nbrs {
                            if mx >= 0 && mx < cw as i32 && my >= 0 && my < ch as i32 {
                                let mp = my as usize * cw + mx as usize;
                                if has_donor[mp]
                                    && entries_coherent(prev_donors[mp], msx, msy, cand)
                                {
                                    votes += 1;
                                }
                            }
                        }
                        let sm_c = sample_donor_step_smooth(&s5_l0, (ch, cw), cand, 0, 0);
                        let d0 = sm_c[0] - finest.img[p][0];
                        let d1 = sm_c[1] - finest.img[p][1];
                        let d2 = sm_c[2] - finest.img[p][2];
                        let err = d0 * d0 + d1 * d1 + d2 * d2;
                        if err <= despeckle_bar
                            && (votes > best_votes || (votes == best_votes && err < best_err))
                        {
                            best_votes = votes;
                            best_err = err;
                            best_cand = Some(cand);
                        }
                    }
                    if let Some(cand) = best_cand {
                        donors[p] = cand;
                    }
                }
            }
        }
    }

    let mut copied = finest.img.clone();
    for p in 0..n {
        if has_donor[p] {
            let de = donors[p];
            copied[p] = if de.rot == 0 {
                let (qx, qy) = de.nearest_px();
                l0[qy as usize * cw + qx as usize]
            } else {
                catmull_rom_rgb(&l0, (ch, cw), de.qx_q8, de.qy_q8)
            };
        }
    }

    let bstate_0 = build_boundary_state(
        &finest.img,
        &finest.hole,
        &finest.hard_bad,
        &finest.speck_bad,
        (ch, cw),
    );
    let shading = solve_donor_shading(
        &finest.img,
        &l0,
        &s5_l0,
        hole_depth_0,
        grain_floor,
        &bstate_0,
        &clean_src,
        &has_donor,
        &donors,
        (ch, cw),
    );
    Some(encode_crop_writes(
        &cover,
        &has_donor,
        &copied,
        &shading,
        &finest.img,
        (x0, y0),
        (ch, cw),
        w,
    ))
}

/// `batches` splits `strokes` in order. The strokes of one batch all read the image as the batch
/// finds it, so they share a wave.
fn heal_strokes_flat(
    out: &mut [f32],
    (h, w): (usize, usize),
    strokes: &[HealStroke],
    batches: &[Range<usize>],
) -> Option<()> {
    const WAVE_AREA_BUDGET: usize = 16_777_216;
    if strokes.is_empty() {
        return Some(());
    }
    if strokes.len() == 1 {
        let writes = compute_heal_patch(out, (h, w), &strokes[0])?;
        for (p, px) in writes {
            out[3 * p..3 * p + 3].copy_from_slice(&px);
        }
        return Some(());
    }
    let m = strokes.len();
    let write_rects: Vec<(usize, usize, usize, usize)> =
        strokes.iter().map(stroke_write_rect).collect();
    let mut wave_of = vec![0usize; m];
    let mut max_wave = 0usize;
    for batch in batches {
        let mut w_idx = 0usize;
        for k in batch.clone() {
            let rk = strokes[k].rect;
            let wk = write_rects[k];
            for j in 0..batch.start {
                // RAW / WAW (`write[j]` touches `read[k]`): `k` runs in a strictly later wave.
                if rects_overlap(write_rects[j], rk) {
                    w_idx = w_idx.max(wave_of[j] + 1);
                } else if rects_overlap(strokes[j].rect, wk) {
                    // WAR (`write[k]` touches `read[j]`): `k` runs in the same or later wave.
                    w_idx = w_idx.max(wave_of[j]);
                }
            }
        }
        wave_of[batch.clone()].fill(w_idx);
        max_wave = max_wave.max(w_idx);
    }
    let mut waves: Vec<Vec<usize>> = vec![Vec::new(); max_wave + 1];
    for (k, &wv) in wave_of.iter().enumerate() {
        waves[wv].push(k);
    }
    for wave in waves {
        if wave.len() == 1 {
            let writes = compute_heal_patch(out, (h, w), &strokes[wave[0]])?;
            for (p, px) in writes {
                out[3 * p..3 * p + 3].copy_from_slice(&px);
            }
            continue;
        }
        let mut patches_all: Vec<HealWrites> = Vec::with_capacity(wave.len());
        let img_ref: &[f32] = out;
        let mut chunk_start = 0usize;
        while chunk_start < wave.len() {
            let mut chunk_end = chunk_start;
            let mut acc_area = 0usize;
            while chunk_end < wave.len() {
                let r = strokes[wave[chunk_end]].rect;
                let area = (r.2 - r.0).saturating_mul(r.3 - r.1);
                if chunk_end > chunk_start && acc_area.saturating_add(area) > WAVE_AREA_BUDGET {
                    break;
                }
                acc_area = acc_area.saturating_add(area);
                chunk_end += 1;
            }
            let sub = &wave[chunk_start..chunk_end];
            if sub.len() == 1 {
                patches_all.push(compute_heal_patch(img_ref, (h, w), &strokes[sub[0]])?);
            } else {
                let mut sub_patches = sub
                    .par_iter()
                    .map(|&idx| compute_heal_patch(img_ref, (h, w), &strokes[idx]))
                    .collect::<Option<Vec<_>>>()?;
                patches_all.append(&mut sub_patches);
            }
            chunk_start = chunk_end;
        }
        for writes in patches_all {
            for (p, px) in writes {
                out[3 * p..3 * p + 3].copy_from_slice(&px);
            }
        }
    }
    Some(())
}

/// Apply an ordered slice of manual heal strokes in place, parallelizing non-overlapping crops
/// across rayon waves so the output is bit-for-bit identical to sequential stroke application.
/// A long stroke heals as phases of sub-strokes.
pub fn heal_strokes(out: &mut [f32], (h, w): (usize, usize), strokes: &[HealStroke]) -> Option<()> {
    if !valid_rgb_buf(out, (h, w)) {
        return None;
    }
    if strokes.is_empty() {
        return Some(());
    }
    for s in strokes {
        if s.brush < 1 || s.brush > MAX_HEAL_BRUSH {
            return None;
        }
        let (x0, y0, x1, y1) = s.rect;
        if x0 >= x1 || y0 >= y1 || x1 > w || y1 > h {
            return None;
        }
    }

    let sub_storage: Vec<Option<Vec<SubStroke>>> = strokes
        .iter()
        .map(|s| subdivide_long_stroke(s, (h, w)))
        .collect();
    let mut expanded: Vec<HealStroke<'_>> = Vec::new();
    let mut batches: Vec<Range<usize>> = Vec::new();
    for (s, maybe_subs) in strokes.iter().zip(&sub_storage) {
        let Some(subs) = maybe_subs else {
            batches.push(expanded.len()..expanded.len() + 1);
            expanded.push(HealStroke {
                rect: s.rect,
                path: s.path,
                brush: s.brush,
                avoid: s.avoid,
            });
            continue;
        };
        for phase in subs.chunk_by(|a, b| a.phase == b.phase) {
            batches.push(expanded.len()..expanded.len() + phase.len());
            expanded.extend(phase.iter().map(|sub| HealStroke {
                rect: sub.rect,
                path: &sub.path,
                brush: sub.brush,
                avoid: sub.avoid.as_deref(),
            }));
        }
    }
    heal_strokes_flat(out, (h, w), &expanded, &batches)
}
