//! The patch search and vote loop at one pyramid level.

use super::*;

pub(super) struct TargetPatch {
    pub(super) vp_c: [[f32; 3]; 25],
    pub(super) tgx: [f32; 25],
    pub(super) tgy: [f32; 25],
    pub(super) mu_p: [f32; 3],
    pub(super) inv_w: f32,
    pub(super) tone_deadzone: f32,
    pub(super) collar_w_frac: f32,
    pub(super) collar_mask: u32,
    pub(super) skip_mask: u32,
    pub(super) has_edge: bool,
}

pub(super) fn build_target_patches(
    lvl: &Level,
    s5_img: &[[f32; 3]],
    gx: &[f32],
    gy: &[f32],
    gx_s5: &[f32],
    gy_s5: &[f32],
    active_list: &[(i32, i32)],
) -> Vec<TargetPatch> {
    active_list
        .par_iter()
        .with_min_len(MIN_JOB_CELLS)
        .map(|&at| build_target_patch(lvl, s5_img, gx, gy, gx_s5, gy_s5, at))
        .collect()
}

#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn build_target_patch(
    lvl: &Level,
    s5_img: &[[f32; 3]],
    gx: &[f32],
    gy: &[f32],
    gx_s5: &[f32],
    gy_s5: &[f32],
    (px, py): (i32, i32),
) -> TargetPatch {
    let (h, w) = (lvl.h, lvl.w);
    let edge_span_bar = 3.5 * lvl.grain_floor.0.max(lvl.grain_floor.3) + 0.06;
    let mut vp_raw = [[0.0f32; 3]; 25];
    let mut tgx = [0.0f32; 25];
    let mut tgy = [0.0f32; 25];
    let mut mu_p = [0.0f32; 3];
    let mut w_sum = 0.0f32;
    let mut collar_mask = 0u32;
    let mut skip_mask = 0u32;
    let mut s5_lo = [f32::INFINITY; 3];
    let mut s5_hi = [f32::NEG_INFINITY; 3];
    let mut k = 0usize;

    for dy in -R_PATCH..=R_PATCH {
        let ty = reflect101(py as isize + dy, h);
        let trow = ty * w;
        for dx in -R_PATCH..=R_PATCH {
            let tx = reflect101(px as isize + dx, w);
            let tp = trow + tx;
            let excl = lvl.hole[tp] == 0 && (lvl.hard_bad[tp] & HARD_EXCL) != 0;
            if excl {
                skip_mask |= 1u32 << k;
                k += 1;
                continue;
            }
            let sv = s5_img[tp];
            for c in 0..3 {
                s5_lo[c] = s5_lo[c].min(sv[c]);
                s5_hi[c] = s5_hi[c].max(sv[c]);
            }
            let wt = if lvl.hole[tp] == 0 {
                collar_mask |= 1u32 << k;
                vp_raw[k] = lvl.img[tp];
                tgx[k] = gx[tp];
                tgy[k] = gy[tp];
                4.0
            } else {
                vp_raw[k] = sv;
                tgx[k] = gx_s5[tp];
                tgy[k] = gy_s5[tp];
                1.0
            };
            mu_p[0] += wt * vp_raw[k][0];
            mu_p[1] += wt * vp_raw[k][1];
            mu_p[2] += wt * vp_raw[k][2];
            w_sum += wt;
            k += 1;
        }
    }
    let inv_w = 1.0 / w_sum.max(1.0e-6);
    mu_p[0] *= inv_w;
    mu_p[1] *= inv_w;
    mu_p[2] *= inv_w;
    let mut vp_c = [[0.0f32; 3]; 25];
    for i in 0..25 {
        if ((skip_mask >> i) & 1) == 0 {
            vp_c[i] = [
                vp_raw[i][0] - mu_p[0],
                vp_raw[i][1] - mu_p[1],
                vp_raw[i][2] - mu_p[2],
            ];
        }
    }
    let d0 = (s5_hi[0] - s5_lo[0]).max(0.0);
    let d1 = (s5_hi[1] - s5_lo[1]).max(0.0);
    let d2 = (s5_hi[2] - s5_lo[2]).max(0.0);
    let has_edge = w_sum > 0.0 && (d0 * d0 + d1 * d1 + d2 * d2) > edge_span_bar;
    let valid_n = (25 - skip_mask.count_ones()).max(1);
    let int_n = valid_n.saturating_sub(collar_mask.count_ones());
    let int_frac = int_n as f32 / valid_n as f32;
    let tone_deadzone = int_frac * lvl.grain_floor.2;
    let collar_w_frac = ((4.0 * collar_mask.count_ones() as f32) * inv_w).clamp(0.0, 1.0);

    TargetPatch {
        vp_c,
        tgx,
        tgy,
        mu_p,
        inv_w,
        tone_deadzone,
        collar_w_frac,
        collar_mask,
        skip_mask,
        has_edge,
    }
}

/// `(gain, best)`: a caller rejects every cost `c` with `c * gain >= best`.
pub(super) type RejectBar = (f32, f32);
pub(super) const KEEP_ALL: RejectBar = (1.0, f32::INFINITY);

/// Cost of donor `e` for the target patch, and the tone shift that fits it. The terms are all
/// non-negative and rounding is monotone, so a partial sum past `bar` proves the full cost is too:
/// the function then returns an infinite cost.
#[allow(clippy::too_many_arguments)]
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
pub(super) fn patch_distance_tp(
    tp: &TargetPatch,
    lvl: &Level,
    s5_img: &[[f32; 3]],
    gx: &[f32],
    gy: &[f32],
    gx_s5: &[f32],
    gy_s5: &[f32],
    (px, py): (i32, i32),
    e: NnfEntry,
    diag_inv: f32,
    bar: RejectBar,
) -> (f32, [f32; 3]) {
    let (h, w) = (lvl.h, lvl.w);
    let (s_floor, g_floor, _, xform_grain_pen) = lvl.grain_floor;
    let inv_w = tp.inv_w;
    let tone_shift = |mu_q: [f32; 3]| {
        let shift = [
            tp.mu_p[0] - mu_q[0],
            tp.mu_p[1] - mu_q[1],
            tp.mu_p[2] - mu_q[2],
        ];
        let raw_tone = shift[0] * shift[0] + shift[1] * shift[1] + shift[2] * shift[2];
        (shift, (raw_tone - tp.tone_deadzone).max(0.0))
    };
    let rejected = |cost: f32| cost * bar.0 >= bar.1;

    if e.rot == 0 {
        let qx = e.qx_q8 >> 8;
        let qy = e.qy_q8 >> 8;
        let mut mu_q = [0.0f32; 3];
        let mut struct_ssd = 0.0f32;
        let mut grad_ssd = 0.0f32;
        let ddx = (px - qx) as f32;
        let ddy = (py - qy) as f32;
        let dist_pen = (ddx * ddx + ddy * ddy) * diag_inv;
        let full_cost = |struct_ssd: f32, grad_ssd: f32, tone_pen: f32| {
            (struct_ssd + 0.90 * grad_ssd) * inv_w + 0.50 * tone_pen + 0.025 * dist_pen
        };

        if tp.skip_mask == 0 && qx >= 2 && qx + 2 < w as i32 && qy >= 2 && qy + 2 < h as i32 {
            let base_x = (qx - 2) as usize;
            let base_y = (qy - 2) as usize;
            if tp.collar_mask == 0 {
                // Fast path A: all 25 taps are interior (`hole != 0`), branchless contiguous 5x5 read.
                for ry in 0..5 {
                    let srow = (base_y + ry) * w + base_x;
                    for rx in 0..5 {
                        let vq = s5_img[srow + rx];
                        mu_q[0] += vq[0];
                        mu_q[1] += vq[1];
                        mu_q[2] += vq[2];
                    }
                }
                mu_q[0] *= inv_w;
                mu_q[1] *= inv_w;
                mu_q[2] *= inv_w;
                let (_, tone_pen) = tone_shift(mu_q);
                let mut k = 0usize;
                for ry in 0..5 {
                    if rejected(full_cost(struct_ssd, grad_ssd, tone_pen)) {
                        return (f32::INFINITY, [0.0; 3]);
                    }
                    let srow = (base_y + ry) * w + base_x;
                    for rx in 0..5 {
                        let sp = srow + rx;
                        let vq = s5_img[sp];
                        let vc = tp.vp_c[k];
                        let d0 = vc[0] - (vq[0] - mu_q[0]);
                        let d1 = vc[1] - (vq[1] - mu_q[1]);
                        let d2 = vc[2] - (vq[2] - mu_q[2]);
                        let raw_s = d0 * d0 + d1 * d1 + d2 * d2;
                        let dgx = tp.tgx[k] - gx_s5[sp];
                        let dgy = tp.tgy[k] - gy_s5[sp];
                        let raw_g = dgx * dgx + dgy * dgy;
                        struct_ssd += (raw_s - s_floor).max(0.0);
                        grad_ssd += (raw_g - g_floor).max(0.0);
                        k += 1;
                    }
                }
            } else {
                // Fast path B: mixed collar/hole patch, contiguous 5x5 read without `reflect101`.
                let mut k = 0usize;
                let mask = tp.collar_mask;
                for ry in 0..5 {
                    let srow = (base_y + ry) * w + base_x;
                    for rx in 0..5 {
                        let sp = srow + rx;
                        if ((mask >> k) & 1) != 0 {
                            let vq = lvl.img[sp];
                            mu_q[0] += 4.0 * vq[0];
                            mu_q[1] += 4.0 * vq[1];
                            mu_q[2] += 4.0 * vq[2];
                        } else {
                            let vq = s5_img[sp];
                            mu_q[0] += vq[0];
                            mu_q[1] += vq[1];
                            mu_q[2] += vq[2];
                        }
                        k += 1;
                    }
                }
                mu_q[0] *= inv_w;
                mu_q[1] *= inv_w;
                mu_q[2] *= inv_w;
                let (_, tone_pen) = tone_shift(mu_q);
                k = 0;
                for ry in 0..5 {
                    if rejected(full_cost(struct_ssd, grad_ssd, tone_pen)) {
                        return (f32::INFINITY, [0.0; 3]);
                    }
                    let srow = (base_y + ry) * w + base_x;
                    for rx in 0..5 {
                        let sp = srow + rx;
                        let vc = tp.vp_c[k];
                        if ((mask >> k) & 1) != 0 {
                            let vq = lvl.img[sp];
                            let d0 = vc[0] - (vq[0] - mu_q[0]);
                            let d1 = vc[1] - (vq[1] - mu_q[1]);
                            let d2 = vc[2] - (vq[2] - mu_q[2]);
                            struct_ssd += 4.0 * (d0 * d0 + d1 * d1 + d2 * d2);
                            let dgx = tp.tgx[k] - gx[sp];
                            let dgy = tp.tgy[k] - gy[sp];
                            grad_ssd += 4.0 * (dgx * dgx + dgy * dgy);
                        } else {
                            let vq = s5_img[sp];
                            let d0 = vc[0] - (vq[0] - mu_q[0]);
                            let d1 = vc[1] - (vq[1] - mu_q[1]);
                            let d2 = vc[2] - (vq[2] - mu_q[2]);
                            let raw_s = d0 * d0 + d1 * d1 + d2 * d2;
                            let dgx = tp.tgx[k] - gx_s5[sp];
                            let dgy = tp.tgy[k] - gy_s5[sp];
                            let raw_g = dgx * dgx + dgy * dgy;
                            struct_ssd += (raw_s - s_floor).max(0.0);
                            grad_ssd += (raw_g - g_floor).max(0.0);
                        }
                        k += 1;
                    }
                }
            }
        } else {
            let mut k = 0usize;
            let mask = tp.collar_mask;
            let skip = tp.skip_mask;
            for dy in -R_PATCH..=R_PATCH {
                let sy = reflect101(qy as isize + dy, h);
                for dx in -R_PATCH..=R_PATCH {
                    if ((skip >> k) & 1) != 0 {
                        k += 1;
                        continue;
                    }
                    let sx = reflect101(qx as isize + dx, w);
                    let sp = sy * w + sx;
                    if ((mask >> k) & 1) != 0 {
                        let vq = lvl.img[sp];
                        mu_q[0] += 4.0 * vq[0];
                        mu_q[1] += 4.0 * vq[1];
                        mu_q[2] += 4.0 * vq[2];
                    } else {
                        let vq = s5_img[sp];
                        mu_q[0] += vq[0];
                        mu_q[1] += vq[1];
                        mu_q[2] += vq[2];
                    }
                    k += 1;
                }
            }
            mu_q[0] *= inv_w;
            mu_q[1] *= inv_w;
            mu_q[2] *= inv_w;
            k = 0;
            for dy in -R_PATCH..=R_PATCH {
                let sy = reflect101(qy as isize + dy, h);
                for dx in -R_PATCH..=R_PATCH {
                    if ((skip >> k) & 1) != 0 {
                        k += 1;
                        continue;
                    }
                    let sx = reflect101(qx as isize + dx, w);
                    let sp = sy * w + sx;
                    let vc = tp.vp_c[k];
                    if ((mask >> k) & 1) != 0 {
                        let vq = lvl.img[sp];
                        let d0 = vc[0] - (vq[0] - mu_q[0]);
                        let d1 = vc[1] - (vq[1] - mu_q[1]);
                        let d2 = vc[2] - (vq[2] - mu_q[2]);
                        struct_ssd += 4.0 * (d0 * d0 + d1 * d1 + d2 * d2);
                        let dgx = tp.tgx[k] - gx[sp];
                        let dgy = tp.tgy[k] - gy[sp];
                        grad_ssd += 4.0 * (dgx * dgx + dgy * dgy);
                    } else {
                        let vq = s5_img[sp];
                        let d0 = vc[0] - (vq[0] - mu_q[0]);
                        let d1 = vc[1] - (vq[1] - mu_q[1]);
                        let d2 = vc[2] - (vq[2] - mu_q[2]);
                        let raw_s = d0 * d0 + d1 * d1 + d2 * d2;
                        let dgx = tp.tgx[k] - gx_s5[sp];
                        let dgy = tp.tgy[k] - gy_s5[sp];
                        let raw_g = dgx * dgx + dgy * dgy;
                        struct_ssd += (raw_s - s_floor).max(0.0);
                        grad_ssd += (raw_g - g_floor).max(0.0);
                    }
                    k += 1;
                }
            }
        }

        return (
            full_cost(struct_ssd, grad_ssd, tone_shift(mu_q).1),
            tone_shift(mu_q).0,
        );
    }

    let spec = &XFORM_TABLE[e.rot as usize];
    let mask = tp.collar_mask;
    let skip = tp.skip_mask;
    let qx_f = e.qx_q8 as f32 * (1.0 / 256.0);
    let qy_f = e.qy_q8 as f32 * (1.0 / 256.0);
    let ddx = px as f32 - qx_f;
    let ddy = py as f32 - qy_f;
    let dist_pen = (ddx * ddx + ddy * ddy) * diag_inv;
    let xform_pen =
        (0.55 * s_floor).max((0.55 + 0.65 * tp.collar_w_frac) * xform_grain_pen) + spec.pen;
    let full_cost = |struct_ssd: f32, grad_ssd: f32, tone_pen: f32| {
        (struct_ssd + 0.90 * grad_ssd) * inv_w + 0.50 * tone_pen + 0.025 * dist_pen + xform_pen
    };
    if rejected(full_cost(0.0, 0.0, 0.0)) {
        return (f32::INFINITY, [0.0; 3]);
    }

    let mut mu_q = [0.0f32; 3];
    let mut vq_cache = [[0.0f32; 3]; 25];
    let mut k = 0usize;

    for dy in -R_PATCH..=R_PATCH {
        for dx in -R_PATCH..=R_PATCH {
            if ((skip >> k) & 1) != 0 {
                k += 1;
                continue;
            }
            let sx_q8 = e.qx_q8 + (dx as i32) * spec.a_q8 - (dy as i32) * spec.b_q8;
            let sy_q8 = e.qy_q8 + (dx as i32) * spec.b_q8 + (dy as i32) * spec.a_q8;
            let (wt, vq) = if ((mask >> k) & 1) != 0 {
                (4.0, bilerp_rgb(&lvl.img, (h, w), sx_q8, sy_q8))
            } else {
                (1.0, bilerp_rgb(s5_img, (h, w), sx_q8, sy_q8))
            };
            vq_cache[k] = vq;
            k += 1;
            mu_q[0] += wt * vq[0];
            mu_q[1] += wt * vq[1];
            mu_q[2] += wt * vq[2];
        }
    }
    mu_q[0] *= inv_w;
    mu_q[1] *= inv_w;
    mu_q[2] *= inv_w;

    let mut struct_ssd = 0.0f32;
    let mut grad_ssd = 0.0f32;
    let (shift, tone_pen) = tone_shift(mu_q);
    k = 0;
    for dy in -R_PATCH..=R_PATCH {
        if rejected(full_cost(struct_ssd, grad_ssd, tone_pen)) {
            return (f32::INFINITY, [0.0; 3]);
        }
        for dx in -R_PATCH..=R_PATCH {
            if ((skip >> k) & 1) != 0 {
                k += 1;
                continue;
            }
            let sx_q8 = e.qx_q8 + (dx as i32) * spec.a_q8 - (dy as i32) * spec.b_q8;
            let sy_q8 = e.qy_q8 + (dx as i32) * spec.b_q8 + (dy as i32) * spec.a_q8;
            let vq = vq_cache[k];
            let vc = tp.vp_c[k];
            let d0 = vc[0] - (vq[0] - mu_q[0]);
            let d1 = vc[1] - (vq[1] - mu_q[1]);
            let d2 = vc[2] - (vq[2] - mu_q[2]);
            if ((mask >> k) & 1) != 0 {
                struct_ssd += 4.0 * (d0 * d0 + d1 * d1 + d2 * d2);
                let sgx = bilerp_f32(gx, (h, w), sx_q8, sy_q8);
                let sgy = bilerp_f32(gy, (h, w), sx_q8, sy_q8);
                let r_gx = spec.a_f * sgx + spec.b_f * sgy;
                let r_gy = -spec.b_f * sgx + spec.a_f * sgy;
                let dgx = tp.tgx[k] - r_gx;
                let dgy = tp.tgy[k] - r_gy;
                grad_ssd += 4.0 * (dgx * dgx + dgy * dgy);
            } else {
                let raw_s = d0 * d0 + d1 * d1 + d2 * d2;
                let sgx = bilerp_f32(gx_s5, (h, w), sx_q8, sy_q8);
                let sgy = bilerp_f32(gy_s5, (h, w), sx_q8, sy_q8);
                let r_gx = spec.a_f * sgx + spec.b_f * sgy;
                let r_gy = -spec.b_f * sgx + spec.a_f * sgy;
                let dgx = tp.tgx[k] - r_gx;
                let dgy = tp.tgy[k] - r_gy;
                let raw_g = dgx * dgx + dgy * dgy;
                struct_ssd += (raw_s - s_floor).max(0.0);
                grad_ssd += (raw_g - g_floor).max(0.0);
            }
            k += 1;
        }
    }
    (full_cost(struct_ssd, grad_ssd, tone_pen), shift)
}

#[inline]
pub(super) fn coherent_degree(
    (px, py): (i32, i32),
    e: NnfEntry,
    nnf: &[NnfEntry],
    active: &[bool],
    (h, w): (usize, usize),
) -> u8 {
    let mut deg = 0u8;
    for (nx, ny, sx, sy) in [
        (px - 1, py, 1, 0),
        (px + 1, py, -1, 0),
        (px, py - 1, 0, 1),
        (px, py + 1, 0, -1),
    ] {
        if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
            let np = ny as usize * w + nx as usize;
            if active[np] && entries_coherent(nnf[np], sx, sy, e) {
                deg += 1;
            }
        }
    }
    deg
}

#[inline]
pub(super) fn coherence_eff(cost: f32, deg: u8, coh_gain: f32, coh_floor: f32) -> f32 {
    match deg {
        0 => cost + coh_floor,
        1 => cost * coh_gain + 0.15 * coh_floor,
        _ => cost * coh_gain,
    }
}

pub(super) type VoteMaps = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<f32>);

#[allow(clippy::too_many_arguments)]
pub(super) fn vote_m_step(
    lvl: &Level,
    active_list: &[(i32, i32)],
    nnf: &[NnfEntry],
    shifts: &[[f32; 3]],
    costs: &[f32],
    sigma_cost: f32,
    rgb_gx: &[[f32; 3]],
    rgb_gy: &[[f32; 3]],
) -> VoteMaps {
    let (h, w) = (lvl.h, lvl.w);
    let n = h * w;
    let mut c_vote = vec![[0.0f32; 3]; n];
    let mut gx_vote = vec![[0.0f32; 3]; n];
    let mut gy_vote = vec![[0.0f32; 3]; n];
    let mut w_vote = vec![0.0f32; n];

    // Each band sums its own rows over the patches that reach them, in list order.
    let band = MIN_JOB_CELLS.div_ceil(w).max(16);
    c_vote
        .par_chunks_mut(band * w)
        .zip(gx_vote.par_chunks_mut(band * w))
        .zip(gy_vote.par_chunks_mut(band * w))
        .zip(w_vote.par_chunks_mut(band * w))
        .enumerate()
        .for_each(|(b, (((c_vote, gx_vote), gy_vote), w_vote))| {
            let (ya, yb) = (b * band, ((b + 1) * band).min(h));
            let reach = |y: usize, r: isize| {
                active_list.partition_point(|&(_, py)| (py as isize) < y as isize + r)
            };
            vote_band(
                lvl,
                &active_list[reach(ya, -R_PATCH)..reach(yb, R_PATCH)],
                nnf,
                shifts,
                costs,
                sigma_cost,
                (rgb_gx, rgb_gy),
                (ya, yb),
                (c_vote, gx_vote, gy_vote, w_vote),
            );
        });
    (c_vote, gx_vote, gy_vote, w_vote)
}

type VoteRows<'a> = (
    &'a mut [[f32; 3]],
    &'a mut [[f32; 3]],
    &'a mut [[f32; 3]],
    &'a mut [f32],
);

#[allow(clippy::too_many_arguments)]
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
fn vote_band<'a>(
    lvl: &Level,
    patches: &[(i32, i32)],
    nnf: &[NnfEntry],
    shifts: &[[f32; 3]],
    costs: &[f32],
    sigma_cost: f32,
    (rgb_gx, rgb_gy): (&[[f32; 3]], &[[f32; 3]]),
    (ya, yb): (usize, usize),
    (c_vote, gx_vote, gy_vote, w_vote): VoteRows<'a>,
) {
    let (h, w) = (lvl.h, lvl.w);
    for &(px, py) in patches {
        let p = py as usize * w + px as usize;
        let e = nnf[p];
        let sh = shifts[p];
        let wp = np_expf(-(costs[p] / sigma_cost).clamp(0.0, 12.0)).max(1.0e-5);

        if e.rot == 0 {
            let qx = e.qx_q8 >> 8;
            let qy = e.qy_q8 >> 8;
            for dy in -R_PATCH..=R_PATCH {
                let ty = py as isize + dy;
                if ty < ya as isize || ty >= yb as isize {
                    continue;
                }
                let wy = (3 - dy.abs()) as f32;
                let sy = reflect101(qy as isize + dy, h);
                for dx in -R_PATCH..=R_PATCH {
                    let tx = px as isize + dx;
                    if tx < 0 || tx >= w as isize {
                        continue;
                    }
                    let tp = ty as usize * w + tx as usize;
                    if lvl.hole[tp] == 0 {
                        continue;
                    }
                    let vp = tp - ya * w;
                    let w_tap = wp * wy * (3 - dx.abs()) as f32;
                    let sp = sy * w + reflect101(qx as isize + dx, w);
                    let sv = lvl.img[sp];
                    let sgx = rgb_gx[sp];
                    let sgy = rgb_gy[sp];
                    for c in 0..3 {
                        c_vote[vp][c] += w_tap * (sv[c] + sh[c]);
                        gx_vote[vp][c] += w_tap * sgx[c];
                        gy_vote[vp][c] += w_tap * sgy[c];
                    }
                    w_vote[vp] += w_tap;
                }
            }
        } else {
            let spec = &XFORM_TABLE[e.rot as usize];
            for dy in -R_PATCH..=R_PATCH {
                let ty = py as isize + dy;
                if ty < ya as isize || ty >= yb as isize {
                    continue;
                }
                let wy = (3 - dy.abs()) as f32;
                for dx in -R_PATCH..=R_PATCH {
                    let tx = px as isize + dx;
                    if tx < 0 || tx >= w as isize {
                        continue;
                    }
                    let tp = ty as usize * w + tx as usize;
                    if lvl.hole[tp] == 0 {
                        continue;
                    }
                    let vp = tp - ya * w;
                    let w_tap = wp * wy * (3 - dx.abs()) as f32;
                    let sx_q8 = e.qx_q8 + (dx as i32) * spec.a_q8 - (dy as i32) * spec.b_q8;
                    let sy_q8 = e.qy_q8 + (dx as i32) * spec.b_q8 + (dy as i32) * spec.a_q8;
                    let sv = bilerp_rgb(&lvl.img, (h, w), sx_q8, sy_q8);
                    let sgx = bilerp_rgb(rgb_gx, (h, w), sx_q8, sy_q8);
                    let sgy = bilerp_rgb(rgb_gy, (h, w), sx_q8, sy_q8);
                    for c in 0..3 {
                        c_vote[vp][c] += w_tap * (sv[c] + sh[c]);
                        gx_vote[vp][c] += w_tap * (spec.a_f * sgx[c] + spec.b_f * sgy[c]);
                        gy_vote[vp][c] += w_tap * (-spec.b_f * sgx[c] + spec.a_f * sgy[c]);
                    }
                    w_vote[vp] += w_tap;
                }
            }
        }
    }
}

pub(super) type CoarseNnf<'a> = (&'a [NnfEntry], (usize, usize));
pub(super) type OwnedNnf = (Vec<NnfEntry>, (usize, usize));

/// Cost and shift of every active patch's current donor.
fn eval_costs(
    tps: &[TargetPatch],
    active_list: &[(i32, i32)],
    nnf: &[NnfEntry],
    w: usize,
    dist: impl Fn(&TargetPatch, (i32, i32), NnfEntry) -> (f32, [f32; 3]) + Sync,
    costs: &mut [f32],
    shifts: &mut [[f32; 3]],
) {
    let at_px = |(px, py): (i32, i32)| py as usize * w + px as usize;
    let found: Vec<(f32, [f32; 3])> = tps
        .par_iter()
        .zip(active_list)
        .with_min_len(MIN_JOB_CELLS)
        .map(|(tp, &at)| dist(tp, at, nnf[at_px(at)]))
        .collect();
    for (&at, (c, sh)) in active_list.iter().zip(found) {
        costs[at_px(at)] = c;
        shifts[at_px(at)] = sh;
    }
}

/// Run EM PatchMatch + screened Poisson melding at level `lvl`, updating `lvl.img` inside `lvl.hole`
/// and returning the final `(nnf, shifts)` on `(lvl.h, lvl.w)`.
pub(super) fn solve_level(
    lvl: &mut Level,
    coarse_nnf: Option<CoarseNnf<'_>>,
    level_idx: usize,
) -> (Vec<NnfEntry>, Vec<[f32; 3]>) {
    let (h, w) = (lvl.h, lvl.w);
    let n = h * w;
    let mut nnf = vec![NnfEntry::int(0, 0); n];
    for y in 0..h {
        for x in 0..w {
            nnf[y * w + x] = NnfEntry::int(x as i32, y as i32);
        }
    }
    let mut final_shifts = vec![[0.0f32; 3]; n];
    if !lvl.hole.iter().any(|&v| v != 0) {
        return (nnf, final_shifts);
    }

    let (donor_ok, donor_list) = collect_valid_donors(lvl);
    if donor_list.is_empty() {
        // Fallback: pure harmonic Laplace fill.
        let bstate =
            build_boundary_state(&lvl.img, &lvl.hole, &lvl.hard_bad, &lvl.speck_bad, (h, w));
        let filled = solve_harmonic_init(&bstate, &lvl.img, (h, w));
        for ((dst, &hv), &fv) in lvl.img.iter_mut().zip(&lvl.hole).zip(&filled) {
            if hv != 0 {
                *dst = fv;
            }
        }
        return (nnf, final_shifts);
    }
    let donor_ok_rot = build_donor_ok_rot(&donor_ok, (h, w));

    let (active, active_list) = collect_active_targets(&lvl.hole, (h, w));
    let diag_inv = 1.0 / ((h * h + w * w).max(1) as f32);

    // Initialize NNF on active targets from upsampled coarse NNF or deterministic random donors.
    let s5_up = if coarse_nnf.is_some() && level_idx == 0 && lvl.grain_floor.3 > 0.05 {
        Some(smooth3_rgb(&smooth3_rgb(&lvl.img, (h, w)), (h, w)))
    } else {
        None
    };
    let mut rng = Rng64::new(0xA5A5_5A5A_0123_4567 ^ ((level_idx as u64) << 32) ^ (n as u64));
    for &(px, py) in &active_list {
        let p = py as usize * w + px as usize;
        let mut picked = None;
        if let Some((c_nnf, (ch, cw))) = coarse_nnf {
            let cx = ((px as usize) / 2).min(cw - 1);
            let cy = ((py as usize) / 2).min(ch - 1);
            let ce = c_nnf[cy * cw + cx];
            if ce.rot != 0 {
                let cs = &XFORM_TABLE[ce.rot as usize];
                let ox = if (px & 1) == 0 { -1 } else { 1 };
                let oy = if (py & 1) == 0 { -1 } else { 1 };
                // On grainy scans at full resolution, keep `rot != 0` ONLY where a strong
                // local contrast edge exceeds the grain floor; otherwise snap to the exact `0°`
                // integer lattice so Catmull-Rom resampling never creates subpixel moiré swirls.
                let keep_rot = if let Some(ref s5u) = s5_up {
                    let (cqx, cqy) = ce.nearest_px();
                    let dqx = (2 * cqx).clamp(0, w as i32 - 1);
                    let dqy = (2 * cqy).clamp(0, h as i32 - 1);
                    let span2_at = |cx0: i32, cy0: i32| -> f32 {
                        let ya = (cy0 - 2).max(0) as usize;
                        let yb = (cy0 + 2).min(h as i32 - 1) as usize;
                        let xa = (cx0 - 2).max(0) as usize;
                        let xb = (cx0 + 2).min(w as i32 - 1) as usize;
                        let mut lo = [f32::INFINITY; 3];
                        let mut hi = [f32::NEG_INFINITY; 3];
                        for sy in ya..=yb {
                            for sx in xa..=xb {
                                let v = s5u[sy * w + sx];
                                for c in 0..3 {
                                    lo[c] = lo[c].min(v[c]);
                                    hi[c] = hi[c].max(v[c]);
                                }
                            }
                        }
                        let d0 = hi[0] - lo[0];
                        let d1 = hi[1] - lo[1];
                        let d2 = hi[2] - lo[2];
                        d0 * d0 + d1 * d1 + d2 * d2
                    };
                    span2_at(px, py).max(span2_at(dqx, dqy)) > 5.0 * lvl.grain_floor.3 + 0.12
                } else {
                    true
                };
                if keep_rot {
                    let cand = NnfEntry {
                        qx_q8: 2 * ce.qx_q8 + 128 + (ox * cs.a_q8 - oy * cs.b_q8) / 2,
                        qy_q8: 2 * ce.qy_q8 + 128 + (ox * cs.b_q8 + oy * cs.a_q8) / 2,
                        rot: ce.rot,
                    };
                    if is_donor_valid(cand, &donor_ok, &donor_ok_rot, (h, w)) {
                        picked = Some(cand);
                    }
                }
            }
            if picked.is_none() {
                let (cqx, cqy) = ce.nearest_px();
                let ux = (2 * cqx + (px & 1)).clamp(0, w as i32 - 1);
                let uy = (2 * cqy + (py & 1)).clamp(0, h as i32 - 1);
                if donor_ok[uy as usize * w + ux as usize] {
                    picked = Some(NnfEntry::int(ux, uy));
                } else {
                    'jitter: for dy in -2..=2 {
                        for dx in -2..=2 {
                            let jx = (ux + dx).clamp(0, w as i32 - 1);
                            let jy = (uy + dy).clamp(0, h as i32 - 1);
                            if donor_ok[jy as usize * w + jx as usize] {
                                picked = Some(NnfEntry::int(jx, jy));
                                break 'jitter;
                            }
                        }
                    }
                }
            }
        }
        nnf[p] = picked.unwrap_or_else(|| {
            let idx = rng.next_u32() as usize % donor_list.len();
            let (dx, dy) = donor_list[idx];
            NnfEntry::int(dx, dy)
        });
    }

    let hole_count = lvl.hole.iter().filter(|&&v| v != 0).count();
    let em_steps = if coarse_nnf.is_none() {
        if hole_count <= 200 { 2 } else { 3 }
    } else if hole_count > 12_000 {
        1
    } else {
        2
    };
    let pm_iters = if coarse_nnf.is_some() && hole_count > 32_768 {
        0
    } else if coarse_nnf.is_some() && (level_idx == 0 || hole_count > 6_000) {
        2
    } else {
        3
    };
    let max_search_rad = if coarse_nnf.is_some() {
        14i32
    } else {
        (h.max(w) as i32 / 2).max(4)
    };
    let coh_gain = if level_idx == 0 {
        0.72f32
    } else if coarse_nnf.is_none() {
        0.85f32
    } else {
        0.88f32
    };
    let coh_floor = 0.50 * (lvl.grain_floor.0 + lvl.grain_floor.2);
    let xform_gate = 1.5 * lvl.grain_floor.0.max(lvl.grain_floor.3) + 0.025;

    let bstate = build_boundary_state(&lvl.img, &lvl.hole, &lvl.hard_bad, &lvl.speck_bad, (h, w));

    // Synthesize fine-level sharpness from upsampled `coarse_nnf` BEFORE running fine PatchMatch,
    // so interior hole patches carry crisp lines/curves rather than blurry 2x-upsampled pixels.
    if coarse_nnf.is_some() && hole_count <= 32_768 {
        let (gx0, gy0) = compute_luma_gradients(&lvl.img, (h, w));
        let s5_0 = smooth3_rgb(&smooth3_rgb(&lvl.img, (h, w)), (h, w));
        let (gx_s5_0, gy_s5_0) = compute_luma_gradients(&s5_0, (h, w));
        let tps_0 = build_target_patches(lvl, &s5_0, &gx0, &gy0, &gx_s5_0, &gy_s5_0, &active_list);
        let mut init_costs = vec![f32::INFINITY; n];
        let mut init_shifts = vec![[0.0f32; 3]; n];
        let dist = |tp: &TargetPatch, at, e| {
            patch_distance_tp(
                tp, lvl, &s5_0, &gx0, &gy0, &gx_s5_0, &gy_s5_0, at, e, diag_inv, KEEP_ALL,
            )
        };
        eval_costs(
            &tps_0,
            &active_list,
            &nnf,
            w,
            dist,
            &mut init_costs,
            &mut init_shifts,
        );
        let mut ac: Vec<f32> = active_list
            .iter()
            .map(|&(px, py)| init_costs[py as usize * w + px as usize])
            .filter(|c| c.is_finite())
            .collect();
        let sc = if ac.is_empty() {
            0.01
        } else {
            (crate::stats::np_median(&mut ac) * 1.5).max(1.0e-3)
        };
        let (rgb_gx, rgb_gy) = compute_rgb_gradients(&lvl.img, (h, w));
        let (cv, gxv_raw, gyv_raw, wv) = vote_m_step(
            lvl,
            &active_list,
            &nnf,
            &init_shifts,
            &init_costs,
            sc,
            &rgb_gx,
            &rgb_gy,
        );
        let mut data = lvl.img.clone();
        let mut gxv = rgb_gx;
        let mut gyv = rgb_gy;
        for p in 0..n {
            if lvl.hole[p] != 0 && wv[p] > 0.0 {
                let inv = 1.0 / wv[p];
                for c in 0..3 {
                    data[p][c] = cv[p][c] * inv;
                    gxv[p][c] = gxv_raw[p][c] * inv;
                    gyv[p][c] = gyv_raw[p][c] * inv;
                }
            }
        }
        let sharp_init = solve_screened_poisson(&bstate, &data, &gxv, &gyv, SCREEN_LAMBDA, (h, w));
        for ((dst, &hv), &sv) in lvl.img.iter_mut().zip(&lvl.hole).zip(&sharp_init) {
            if hv != 0 {
                *dst = sv;
            }
        }
    }

    for em in 0..em_steps {
        let (gx, gy) = compute_luma_gradients(&lvl.img, (h, w));
        let s5_buf;
        let gx_s5_buf;
        let gy_s5_buf;
        let (s5_img, gx_s5, gy_s5): (&[[f32; 3]], &[f32], &[f32]) =
            if level_idx == 0 || lvl.grain_floor.0 > 0.015 {
                s5_buf = smooth3_rgb(&smooth3_rgb(&lvl.img, (h, w)), (h, w));
                let (gxs, gys) = compute_luma_gradients(&s5_buf, (h, w));
                gx_s5_buf = gxs;
                gy_s5_buf = gys;
                (&s5_buf, &gx_s5_buf, &gy_s5_buf)
            } else {
                (&lvl.img, &gx, &gy)
            };
        let tps = build_target_patches(lvl, s5_img, &gx, &gy, gx_s5, gy_s5, &active_list);
        let dist = |tp: &TargetPatch, at, e, bar| {
            patch_distance_tp(
                tp, lvl, s5_img, &gx, &gy, gx_s5, gy_s5, at, e, diag_inv, bar,
            )
        };
        let mut costs = vec![f32::INFINITY; n];
        let mut shifts = vec![[0.0f32; 3]; n];

        // On the coarsest level's initial pass, find a default background ring offset AND allow
        // each pixel to pick the best of the 36 directional ring offsets (plus similarity sweep on
        // structural mismatches) so curves and wide multi-scratch bands lock onto clean context.
        if coarse_nnf.is_none() && em == 0 {
            let step_probe = active_list.len().div_ceil(24).max(1);
            let probe_indices: Vec<usize> = (0..active_list.len()).step_by(step_probe).collect();
            let r1 = (max_hole_depth(&lvl.hole, (h, w)) as i32 + 2 * R_PATCH as i32 + 1).max(4);
            let r2 = (r1 * 7) / 4 + 2;
            const DIRS: [(i32, i32); 12] = [
                (4, 0),
                (-4, 0),
                (0, 4),
                (0, -4),
                (3, 3),
                (-3, 3),
                (3, -3),
                (-3, -3),
                (4, 2),
                (-4, 2),
                (2, 4),
                (2, -4),
            ];
            let mut offsets = Vec::with_capacity(24);
            for rad_mul in [r1, r2] {
                for &(ux, uy) in &DIRS {
                    let odx = (ux * rad_mul) / 4;
                    let ody = (uy * rad_mul) / 4;
                    if (odx != 0 || ody != 0) && !offsets.contains(&(odx, ody)) {
                        offsets.push((odx, ody));
                    }
                }
            }
            let mut best_global = None;
            let mut best_score = f32::INFINITY;
            for &(odx, ody) in &offsets {
                let mut sum = 0.0f32;
                let mut ok_n = 0usize;
                for &p_i in &probe_indices {
                    let (px, py) = active_list[p_i];
                    let tx = px + odx;
                    let ty = py + ody;
                    if tx >= 0
                        && tx < w as i32
                        && ty >= 0
                        && ty < h as i32
                        && donor_ok[ty as usize * w + tx as usize]
                    {
                        sum += dist(&tps[p_i], (px, py), NnfEntry::int(tx, ty), KEEP_ALL).0;
                        ok_n += 1;
                    }
                }
                if ok_n * 4 >= probe_indices.len() * 3 {
                    let avg = sum / ok_n as f32;
                    if avg < best_score {
                        best_score = avg;
                        best_global = Some((odx, ody));
                    }
                }
            }
            let sweep = |tp: &TargetPatch, (px, py): (i32, i32)| {
                let mut best_e = nnf[py as usize * w + px as usize];
                let mut best_eff = dist(tp, (px, py), best_e, KEEP_ALL).0;
                for &(odx, ody) in &offsets {
                    let tx = px + odx;
                    let ty = py + ody;
                    if tx >= 0
                        && tx < w as i32
                        && ty >= 0
                        && ty < h as i32
                        && donor_ok[ty as usize * w + tx as usize]
                    {
                        let cand = NnfEntry::int(tx, ty);
                        let gain = if best_global == Some((odx, ody)) {
                            0.90
                        } else {
                            1.0
                        };
                        let c = dist(tp, (px, py), cand, (gain, best_eff)).0;
                        let eff = c * gain;
                        if eff < best_eff {
                            best_eff = eff;
                            best_e = cand;
                        }
                    }
                }
                if tp.has_edge && best_eff > xform_gate {
                    const COARSE_XFORMS: [u8; 10] = [3, 4, 7, 8, 11, 12, 13, 14, 15, 20];
                    for &(odx, ody) in &offsets {
                        let tx = px + odx;
                        let ty = py + ody;
                        if tx >= 0
                            && tx < w as i32
                            && ty >= 0
                            && ty < h as i32
                            && donor_ok_rot[ty as usize * w + tx as usize]
                        {
                            for xf in COARSE_XFORMS {
                                let cand = NnfEntry::with_xform(tx, ty, xf);
                                let c = dist(tp, (px, py), cand, (1.0, best_eff)).0;
                                if c < best_eff {
                                    best_eff = c;
                                    best_e = cand;
                                }
                            }
                        }
                    }
                }
                best_e
            };
            let swept: Vec<NnfEntry> = tps
                .par_iter()
                .zip(&active_list)
                .with_min_len(MIN_JOB_CELLS / 16)
                .map(|(tp, &at)| sweep(tp, at))
                .collect();
            for (&(px, py), e) in active_list.iter().zip(swept) {
                nnf[py as usize * w + px as usize] = e;
            }
        }

        eval_costs(
            &tps,
            &active_list,
            &nnf,
            w,
            |tp, at, e| dist(tp, at, e, KEEP_ALL),
            &mut costs,
            &mut shifts,
        );

        for iter in 0..pm_iters {
            let rev = iter % 2 == 1;
            let len = active_list.len();
            for k in 0..len {
                let idx = if rev { len - 1 - k } else { k };
                let tp = &tps[idx];
                let (px, py) = active_list[idx];
                let p = py as usize * w + px as usize;
                let mut best_e = nnf[p];
                let mut best_cost = costs[p];
                let mut best_shift = shifts[p];
                let mut best_deg = coherent_degree((px, py), best_e, &nnf, &active, (h, w));
                let mut best_eff = coherence_eff(best_cost, best_deg, coh_gain, coh_floor);

                // 1. Coherent spatial propagation under 2D sheet Lyapunov energy.
                let nbrs = if !rev {
                    [(px - 1, py, 1, 0), (px, py - 1, 0, 1)]
                } else {
                    [(px + 1, py, -1, 0), (px, py + 1, 0, -1)]
                };
                for (nx, ny, sx, sy) in nbrs {
                    if nx < 0 || nx >= w as i32 || ny < 0 || ny >= h as i32 {
                        continue;
                    }
                    let np = ny as usize * w + nx as usize;
                    if !active[np] {
                        continue;
                    }
                    let cand = nnf[np].step_target(sx, sy);
                    if cand == best_e {
                        let deg = coherent_degree((px, py), best_e, &nnf, &active, (h, w));
                        if deg > best_deg {
                            best_deg = deg;
                            best_eff = coherence_eff(best_cost, best_deg, coh_gain, coh_floor);
                        }
                        continue;
                    }
                    if !is_donor_valid(cand, &donor_ok, &donor_ok_rot, (h, w)) {
                        continue;
                    }
                    let (c, sh) = dist(tp, (px, py), cand, (coh_gain, best_eff));
                    let deg = coherent_degree((px, py), cand, &nnf, &active, (h, w)).max(1);
                    let eff = coherence_eff(c, deg, coh_gain, coh_floor);
                    if eff < best_eff {
                        best_eff = eff;
                        best_cost = c;
                        best_e = cand;
                        best_shift = sh;
                        best_deg = deg;
                    }
                }

                // 2. Exponential random search around `best_e` + edge-gated similarity refinement.
                let mut rad = max_search_rad;
                while rad >= 1 {
                    let (bqx, bqy) = best_e.nearest_px();
                    let rx = (bqx + rng.range_i32(-rad, rad)).clamp(0, w as i32 - 1);
                    let ry = (bqy + rng.range_i32(-rad, rad)).clamp(0, h as i32 - 1);
                    let cand0 = NnfEntry::int(rx, ry);
                    if cand0 != best_e && donor_ok[ry as usize * w + rx as usize] {
                        let (c, sh) = dist(tp, (px, py), cand0, (coh_gain, best_eff));
                        let deg = coherent_degree((px, py), cand0, &nnf, &active, (h, w));
                        let eff = coherence_eff(c, deg, coh_gain, coh_floor);
                        if eff < best_eff {
                            best_eff = eff;
                            best_cost = c;
                            best_e = cand0;
                            best_shift = sh;
                        }
                    }
                    if best_e.rot != 0 {
                        let cand_r = NnfEntry::with_xform(rx, ry, best_e.rot);
                        if cand_r != best_e && donor_ok_rot[ry as usize * w + rx as usize] {
                            let (c, sh) = dist(tp, (px, py), cand_r, (coh_gain, best_eff));
                            let deg = coherent_degree((px, py), cand_r, &nnf, &active, (h, w));
                            let eff = coherence_eff(c, deg, coh_gain, coh_floor);
                            if eff < best_eff {
                                best_eff = eff;
                                best_cost = c;
                                best_e = cand_r;
                                best_shift = sh;
                            }
                        }
                    }
                    if tp.has_edge
                        && best_cost > xform_gate
                        && donor_ok_rot[ry as usize * w + rx as usize]
                    {
                        for _ in 0..2 {
                            let r_xf = 1 + (rng.next_u32() as usize % (N_XFORM - 1)) as u8;
                            let cand_x = NnfEntry::with_xform(rx, ry, r_xf);
                            if cand_x != best_e {
                                let (c, sh) = dist(tp, (px, py), cand_x, (coh_gain, best_eff));
                                let deg = coherent_degree((px, py), cand_x, &nnf, &active, (h, w));
                                let eff = coherence_eff(c, deg, coh_gain, coh_floor);
                                if eff < best_eff {
                                    best_eff = eff;
                                    best_cost = c;
                                    best_e = cand_x;
                                    best_shift = sh;
                                }
                            }
                        }
                    }
                    rad /= 2;
                }

                // 3. Pivot refinement around `best_e`'s center on structural curves/edges.
                if tp.has_edge && best_cost > xform_gate {
                    let (bqx, bqy) = best_e.nearest_px();
                    if bqx >= 0
                        && bqx < w as i32
                        && bqy >= 0
                        && bqy < h as i32
                        && donor_ok_rot[bqy as usize * w + bqx as usize]
                    {
                        let (n1, n2) = XFORM_NEIGHBORS[best_e.rot as usize];
                        let r_xf = 1 + (rng.next_u32() as usize % (N_XFORM - 1)) as u8;
                        for xf in [n1, n2, r_xf] {
                            let cand_p = if xf == 0 {
                                NnfEntry::int(bqx, bqy)
                            } else {
                                NnfEntry {
                                    qx_q8: best_e.qx_q8,
                                    qy_q8: best_e.qy_q8,
                                    rot: xf,
                                }
                            };
                            if cand_p == best_e
                                || !is_donor_valid(cand_p, &donor_ok, &donor_ok_rot, (h, w))
                            {
                                continue;
                            }
                            let (c, sh) = dist(tp, (px, py), cand_p, (coh_gain, best_eff));
                            let deg = coherent_degree((px, py), cand_p, &nnf, &active, (h, w));
                            let eff = coherence_eff(c, deg, coh_gain, coh_floor);
                            if eff < best_eff {
                                best_eff = eff;
                                best_cost = c;
                                best_e = cand_p;
                                best_shift = sh;
                            }
                        }
                    }
                }

                nnf[p] = best_e;
                costs[p] = best_cost;
                shifts[p] = best_shift;
            }
        }

        // M-step: coherence-weighted color + gradient patch voting, then screened Poisson solve.
        let mut active_costs: Vec<f32> = active_list
            .iter()
            .map(|&(px, py)| costs[py as usize * w + px as usize])
            .filter(|c| c.is_finite())
            .collect();
        let sigma_cost = if active_costs.is_empty() {
            0.01
        } else {
            let med = crate::stats::np_median(&mut active_costs);
            (med * 1.5).max(1.0e-3)
        };

        let (rgb_gx, rgb_gy) = compute_rgb_gradients(&lvl.img, (h, w));
        let (c_vote, gx_vote, gy_vote, w_vote) = vote_m_step(
            lvl,
            &active_list,
            &nnf,
            &shifts,
            &costs,
            sigma_cost,
            &rgb_gx,
            &rgb_gy,
        );

        let mut data = lvl.img.clone();
        let mut gxv = rgb_gx;
        let mut gyv = rgb_gy;
        for p in 0..n {
            if lvl.hole[p] != 0 && w_vote[p] > 0.0 {
                let inv = 1.0 / w_vote[p];
                for c in 0..3 {
                    data[p][c] = c_vote[p][c] * inv;
                    gxv[p][c] = gx_vote[p][c] * inv;
                    gyv[p][c] = gy_vote[p][c] * inv;
                }
            }
        }

        let melded = solve_screened_poisson(&bstate, &data, &gxv, &gyv, SCREEN_LAMBDA, (h, w));
        for ((dst, &hv), &mv) in lvl.img.iter_mut().zip(&lvl.hole).zip(&melded) {
            if hv != 0 {
                *dst = mv;
            }
        }
        final_shifts = shifts;
    }

    (nnf, final_shifts)
}
