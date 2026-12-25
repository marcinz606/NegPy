//! Boundary shading and the screened Poisson solve that melds a patch into its surround.

use super::*;

/// Tone shift at Dirichlet rim pixel `(nx, ny)` against the stepped donor `de_ext`, compared only
/// over clean exterior film (`clean_src`) within `±rad_ext`. The hole's Poisson blur never biases it,
/// so thin curves and step edges keep their contrast; a `9x9` reference cancels sub-pixel flank offsets.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn exterior_collar_shift(
    l0: &[[f32; 3]],
    s5_l0: &[[f32; 3]],
    clean_src: &[bool],
    (h, w): (usize, usize),
    (nx, ny): (usize, usize),
    de_ext: NnfEntry,
    rad_ext: isize,
    grain_var: f32,
) -> [f32; 3] {
    let np = ny * w + nx;
    let sv_sm0 = sample_donor_step_smooth(s5_l0, (h, w), de_ext, 0, 0);
    let seed_d = [
        s5_l0[np][0] - sv_sm0[0],
        s5_l0[np][1] - sv_sm0[1],
        s5_l0[np][2] - sv_sm0[2],
    ];
    let seed_scale = 1.5 / (1.0 + 3.5 * grain_var);
    let collar_scale = 4.5 / (1.0 + 6.5 * grain_var);

    let mut ref_acc = [0.0f32; 3];
    let mut ref_w = 0.0f32;
    for oy in -4isize..=4 {
        let ty = ny as isize + oy;
        if ty < 0 || ty >= h as isize {
            continue;
        }
        let wy = (5 - oy.abs()) as f32;
        for ox in -4isize..=4 {
            let tx = nx as isize + ox;
            if tx < 0 || tx >= w as isize {
                continue;
            }
            let tp = ty as usize * w + tx as usize;
            if !clean_src[tp] {
                continue;
            }
            let Some(sv) =
                sample_donor_step_l0(l0, clean_src, (h, w), de_ext, ox as i32, oy as i32)
            else {
                continue;
            };
            let d0 = l0[tp][0] - sv[0];
            let d1 = l0[tp][1] - sv[1];
            let d2 = l0[tp][2] - sv[2];
            let s0 = d0 - seed_d[0];
            let s1 = d1 - seed_d[1];
            let s2 = d2 - seed_d[2];
            let u = (s0 * s0 + s1 * s1 + s2 * s2) * seed_scale;
            let wt = wy * (5 - ox.abs()) as f32 / (1.0 + u * u);
            ref_acc[0] += wt * d0;
            ref_acc[1] += wt * d1;
            ref_acc[2] += wt * d2;
            ref_w += wt;
        }
    }
    let ref_d = if ref_w > 1.0e-6 {
        let inv = 1.0 / ref_w;
        [ref_acc[0] * inv, ref_acc[1] * inv, ref_acc[2] * inv]
    } else {
        seed_d
    };

    let r_lim = rad_ext.max(6);
    let r_top = (r_lim + 1) as f32;
    let mut acc = [0.0f32; 3];
    let mut w_sum = 0.0f32;
    for oy in -r_lim..=r_lim {
        let ty = ny as isize + oy;
        if ty < 0 || ty >= h as isize {
            continue;
        }
        let wy = r_top - oy.abs() as f32;
        for ox in -r_lim..=r_lim {
            let tx = nx as isize + ox;
            if tx < 0 || tx >= w as isize {
                continue;
            }
            let tp = ty as usize * w + tx as usize;
            if !clean_src[tp] {
                continue;
            }
            let Some(sv) =
                sample_donor_step_l0(l0, clean_src, (h, w), de_ext, ox as i32, oy as i32)
            else {
                continue;
            };
            let d0 = l0[tp][0] - sv[0];
            let d1 = l0[tp][1] - sv[1];
            let d2 = l0[tp][2] - sv[2];
            let r0 = d0 - ref_d[0];
            let r1 = d1 - ref_d[1];
            let r2 = d2 - ref_d[2];
            let u = (r0 * r0 + r1 * r1 + r2 * r2) * collar_scale;
            let wt = wy * (r_top - ox.abs() as f32) / (1.0 + u * u);
            acc[0] += wt * d0;
            acc[1] += wt * d1;
            acc[2] += wt * d2;
            w_sum += wt;
        }
    }
    if w_sum > 1.0e-6 {
        let inv = 1.0 / w_sum;
        [acc[0] * inv, acc[1] * inv, acc[2] * inv]
    } else {
        ref_d
    }
}

/// Screened-Poisson shading `phi = u - copied` on `CELL_INTERIOR`: `Delta phi = 0` inside coherent
/// NNF islands, so donor grain and edges copy intact; across incoherent seams it cancels the donor
/// jump and keeps the scene's own transition. `lambda_shade` and `macro_rad` scale with `hole_depth`,
/// and `exterior_collar_shift` anchors the rim on clean exterior film.
#[allow(clippy::too_many_arguments)]
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
pub(super) fn solve_donor_shading(
    finest_img: &[[f32; 3]],
    l0: &[[f32; 3]],
    s5_l0: &[[f32; 3]],
    hole_depth: f32,
    grain_floor: (f32, f32, f32, f32),
    bstate: &[u8],
    clean_src: &[bool],
    has_donor: &[bool],
    donors: &[NnfEntry],
    (h, w): (usize, usize),
) -> Vec<[f32; 3]> {
    let n = h * w;
    if !has_donor.iter().any(|&b| b) {
        return vec![[0.0f32; 3]; n];
    }
    let depth_px = hole_depth.clamp(0.0, 4096.0) as isize;
    let lambda_shade = (0.25 / (hole_depth * hole_depth + 16.0)).clamp(0.001, 0.008);
    let macro_rad = (depth_px + 4).clamp(8, 18);
    let rad_ext = (depth_px + 5).clamp(9, 15);
    let grain_var = grain_floor.0.max(grain_floor.3) + grain_floor.2;
    let macro_mix = (2.8 * grain_floor.2).clamp(0.0, 0.55);
    let fine_mix = 1.0 - macro_mix;

    let shade_state_owned: Option<Vec<u8>> =
        if (0..n).any(|p| bstate[p] == CELL_INTERIOR && !has_donor[p]) {
            Some(
                bstate
                    .iter()
                    .enumerate()
                    .map(|(p, &st)| {
                        if st == CELL_INTERIOR && !has_donor[p] {
                            CELL_NEUMANN
                        } else {
                            st
                        }
                    })
                    .collect(),
            )
        } else {
            None
        };
    let eff_bstate = shade_state_owned.as_deref().unwrap_or(bstate);

    let cells = collect_interior_cells(eff_bstate, lambda_shade, (h, w));
    if cells.is_empty() {
        return vec![[0.0f32; 3]; n];
    }

    let s_macro_l0 = smooth_box_rgb(s5_l0, macro_rad, (h, w));
    let mut phi = vec![[0.0f32; 3]; n];
    {
        let s5_fin = smooth3_rgb(&smooth3_rgb(finest_img, (h, w)), (h, w));
        let s_macro_fin = smooth_box_rgb(&s5_fin, macro_rad, (h, w));
        drop(s5_fin);
        for &c_info in &cells {
            let p = c_info.p;
            let mq = sample_donor_step_smooth(&s_macro_l0, (h, w), donors[p], 0, 0);
            phi[p] = [
                s_macro_fin[p][0] - mq[0],
                s_macro_fin[p][1] - mq[1],
                s_macro_fin[p][2] - mq[2],
            ];
        }
    }
    let seam_l0: Vec<[f32; 3]> = s5_l0
        .iter()
        .zip(&s_macro_l0)
        .map(|(&f, &m)| {
            [
                fine_mix * f[0] + macro_mix * m[0],
                fine_mix * f[1] + macro_mix * m[1],
                fine_mix * f[2] + macro_mix * m[2],
            ]
        })
        .collect();
    drop(s_macro_l0);

    let rhs_at = |c_info: &InteriorCell| {
        let p = c_info.p;
        let mut b = [
            lambda_shade * phi[p][0],
            lambda_shade * phi[p][1],
            lambda_shade * phi[p][2],
        ];
        let de_p = donors[p];
        let s5_p0 = sample_donor_step_smooth(&seam_l0, (h, w), de_p, 0, 0);

        let faces: [(bool, usize, i32, i32); 4] = [
            ((c_info.mask & 1) != 0, p.wrapping_sub(w), 0, -1),
            ((c_info.mask & 2) != 0, p + w, 0, 1),
            ((c_info.mask & 4) != 0, p.wrapping_sub(1), -1, 0),
            ((c_info.mask & 8) != 0, p + 1, 1, 0),
        ];
        for (enabled, np, dx, dy) in faces {
            if !enabled {
                continue;
            }
            if eff_bstate[np] == CELL_DIRICHLET {
                let ext_sh = exterior_collar_shift(
                    l0,
                    s5_l0,
                    clean_src,
                    (h, w),
                    (np % w, np / w),
                    de_p.step_target(dx, dy),
                    rad_ext,
                    grain_var,
                );
                for c in 0..3 {
                    b[c] += ext_sh[c];
                }
            } else if eff_bstate[np] == CELL_INTERIOR {
                let de_n = donors[np];
                if !entries_coherent(de_p, dx, dy, de_n) {
                    let s5_pn = sample_donor_step_smooth(&seam_l0, (h, w), de_p, dx, dy);
                    let s5_n0 = sample_donor_step_smooth(&seam_l0, (h, w), de_n, 0, 0);
                    let s5_np = sample_donor_step_smooth(&seam_l0, (h, w), de_n, -dx, -dy);
                    let j0 = 0.5 * (s5_n0[0] + s5_np[0]) - 0.5 * (s5_p0[0] + s5_pn[0]);
                    let j1 = 0.5 * (s5_n0[1] + s5_np[1]) - 0.5 * (s5_p0[1] + s5_pn[1]);
                    let j2 = 0.5 * (s5_n0[2] + s5_np[2]) - 0.5 * (s5_p0[2] + s5_pn[2]);
                    let u = (j0 * j0 + j1 * j1 + j2 * j2) * 2.5;
                    let w_seam = 1.0 / (1.0 + u * u);
                    b[0] += j0 * w_seam;
                    b[1] += j1 * w_seam;
                    b[2] += j2 * w_seam;
                }
            }
        }
        b
    };
    let rhs: Vec<[f32; 3]> = cells
        .par_iter()
        .with_min_len(MIN_JOB_CELLS / 16)
        .map(rhs_at)
        .collect();
    drop(seam_l0);

    let (iters_sor, omega_sor) = if cells.len() <= 256 {
        (36, 1.65)
    } else if hole_depth <= 28.0 {
        (56, 1.65)
    } else {
        (((2.2 * hole_depth) as usize).clamp(64, 220), 1.82)
    };
    relax_poisson_sparse(&mut phi, &cells, Some(&rhs), w, iters_sor, omega_sor);
    relax_poisson_sparse(&mut phi, &cells, Some(&rhs), w, 6, 1.0);
    phi
}

#[derive(Clone, Copy)]
pub(super) struct InteriorCell {
    pub(super) p: usize,
    pub(super) mask: u8,
    pub(super) inv_denom: f32,
}

pub(super) fn collect_interior_cells(
    state: &[u8],
    lambda: f32,
    (h, w): (usize, usize),
) -> Vec<InteriorCell> {
    let mut cells = Vec::new();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let p = row + x;
            if state[p] != CELL_INTERIOR {
                continue;
            }
            let mut mask = 0u8;
            let mut deg = 0u32;
            if y > 0 && state[p - w] != CELL_NEUMANN {
                mask |= 1;
                deg += 1;
            }
            if y + 1 < h && state[p + w] != CELL_NEUMANN {
                mask |= 2;
                deg += 1;
            }
            if x > 0 && state[p - 1] != CELL_NEUMANN {
                mask |= 4;
                deg += 1;
            }
            if x + 1 < w && state[p + 1] != CELL_NEUMANN {
                mask |= 8;
                deg += 1;
            }
            let denom = deg as f32 + lambda;
            let inv_denom = if denom > 1.0e-6 { 1.0 / denom } else { 0.0 };
            cells.push(InteriorCell { p, mask, inv_denom });
        }
    }
    cells
}

/// Multi-grid Gauss-Seidel / SOR solver for screened Poisson:
/// `(deg(p) + lambda) * u(p) - sum_{n ~ p} u(n) = rhs(p)` on `CELL_INTERIOR`,
/// with `u = data` fixed on `CELL_DIRICHLET` and zero normal flux on `CELL_NEUMANN`.
pub(super) fn solve_screened_poisson(
    state: &[u8],
    data: &[[f32; 3]],
    gx: &[[f32; 3]],
    gy: &[[f32; 3]],
    lambda: f32,
    (h, w): (usize, usize),
) -> Vec<[f32; 3]> {
    let cells = collect_interior_cells(state, lambda, (h, w));
    let mut rhs = Vec::with_capacity(cells.len());
    for &c_info in &cells {
        let p = c_info.p;
        let m = c_info.mask;
        let mut b = [
            lambda * data[p][0],
            lambda * data[p][1],
            lambda * data[p][2],
        ];
        if (m & 1) != 0 {
            for c in 0..3 {
                b[c] += 0.5 * (gy[p][c] + gy[p - w][c]);
            }
        }
        if (m & 2) != 0 {
            for c in 0..3 {
                b[c] -= 0.5 * (gy[p][c] + gy[p + w][c]);
            }
        }
        if (m & 4) != 0 {
            for c in 0..3 {
                b[c] += 0.5 * (gx[p][c] + gx[p - 1][c]);
            }
        }
        if (m & 8) != 0 {
            for c in 0..3 {
                b[c] -= 0.5 * (gx[p][c] + gx[p + 1][c]);
            }
        }
        rhs.push(b);
    }

    let int_count = cells.len();
    let mut u = solve_harmonic_init(state, data, (h, w));
    let iters_sor = if int_count <= 160 {
        16
    } else if int_count <= 800 {
        24
    } else {
        32
    };
    relax_poisson_sparse(&mut u, &cells, Some(&rhs), w, iters_sor, 1.55);
    relax_poisson_sparse(&mut u, &cells, Some(&rhs), w, 4, 1.0);
    u
}

pub(super) fn solve_harmonic_init(
    state: &[u8],
    bc: &[[f32; 3]],
    (h, w): (usize, usize),
) -> Vec<[f32; 3]> {
    let n = h * w;
    let mut u = vec![[0.0f32; 3]; n];
    let mut dir_sum = [0.0f64; 3];
    let mut dir_count = 0usize;
    let mut int_count = 0usize;
    for p in 0..n {
        match state[p] {
            CELL_DIRICHLET => {
                u[p] = bc[p];
                dir_sum[0] += bc[p][0] as f64;
                dir_sum[1] += bc[p][1] as f64;
                dir_sum[2] += bc[p][2] as f64;
                dir_count += 1;
            }
            CELL_INTERIOR => int_count += 1,
            _ => {}
        }
    }
    if int_count == 0 {
        return u;
    }
    let mean_bc = if dir_count > 0 {
        [
            (dir_sum[0] / dir_count as f64) as f32,
            (dir_sum[1] / dir_count as f64) as f32,
            (dir_sum[2] / dir_count as f64) as f32,
        ]
    } else {
        [0.0; 3]
    };
    let cells = collect_interior_cells(state, 0.0, (h, w));

    if h.min(w) > 16 && int_count > 64 && dir_count > 0 {
        let (ch, cw) = (h.div_ceil(2), w.div_ceil(2));
        let mut c_state = vec![CELL_NEUMANN; ch * cw];
        let mut c_bc = vec![[0.0f32; 3]; ch * cw];
        for cy in 0..ch {
            for cx in 0..cw {
                let mut d_acc = [0.0f32; 3];
                let mut d_n = 0u32;
                let mut i_acc = [0.0f32; 3];
                let mut i_n = 0u32;
                for dy in 0..2 {
                    let fy = 2 * cy + dy;
                    if fy >= h {
                        continue;
                    }
                    for dx in 0..2 {
                        let fx = 2 * cx + dx;
                        if fx >= w {
                            continue;
                        }
                        let fp = fy * w + fx;
                        match state[fp] {
                            CELL_DIRICHLET => {
                                d_acc[0] += bc[fp][0];
                                d_acc[1] += bc[fp][1];
                                d_acc[2] += bc[fp][2];
                                d_n += 1;
                            }
                            CELL_INTERIOR => {
                                i_acc[0] += bc[fp][0];
                                i_acc[1] += bc[fp][1];
                                i_acc[2] += bc[fp][2];
                                i_n += 1;
                            }
                            _ => {}
                        }
                    }
                }
                let cp = cy * cw + cx;
                if d_n > 0 {
                    let inv = 1.0 / d_n as f32;
                    c_state[cp] = CELL_DIRICHLET;
                    c_bc[cp] = [d_acc[0] * inv, d_acc[1] * inv, d_acc[2] * inv];
                } else if i_n > 0 {
                    let inv = 1.0 / i_n as f32;
                    c_state[cp] = CELL_INTERIOR;
                    c_bc[cp] = [i_acc[0] * inv, i_acc[1] * inv, i_acc[2] * inv];
                }
            }
        }
        let coarse = solve_harmonic_init(&c_state, &c_bc, (ch, cw));
        for &c_info in &cells {
            let p = c_info.p;
            let cp = ((p / w) / 2) * cw + ((p % w) / 2);
            u[p] = if c_state[cp] != CELL_NEUMANN {
                coarse[cp]
            } else {
                mean_bc
            };
        }
        relax_poisson_sparse(&mut u, &cells, None, w, 16, 1.5);
    } else {
        for &c_info in &cells {
            let p = c_info.p;
            u[p] = if dir_count > 0 { mean_bc } else { bc[p] };
        }
        if dir_count > 0 {
            relax_poisson_sparse(&mut u, &cells, None, w, 36, 1.5);
        }
    }
    u
}

/// Successive over-relaxation in raster order. `SWEEPS` sweeps run interleaved, each one row behind
/// the sweep before it: every cell reads the same values as in sweeps run one after the other.
#[multiversion(targets("x86_64+avx2+fma", "aarch64+neon"))]
pub(super) fn relax_poisson_sparse(
    u: &mut [[f32; 3]],
    cells: &[InteriorCell],
    rhs: Option<&[[f32; 3]]>,
    w: usize,
    iters: usize,
    omega: f32,
) {
    const SWEEPS: usize = 4;
    let keep = 1.0 - omega;
    let mut relax = |idx: usize| {
        let c_info = cells[idx];
        if c_info.inv_denom == 0.0 {
            return;
        }
        let p = c_info.p;
        let m = c_info.mask;
        let mut sum = match rhs {
            Some(r) => r[idx],
            None => [0.0f32; 3],
        };
        if (m & 1) != 0 {
            let v = u[p - w];
            sum[0] += v[0];
            sum[1] += v[1];
            sum[2] += v[2];
        }
        if (m & 2) != 0 {
            let v = u[p + w];
            sum[0] += v[0];
            sum[1] += v[1];
            sum[2] += v[2];
        }
        if (m & 4) != 0 {
            let v = u[p - 1];
            sum[0] += v[0];
            sum[1] += v[1];
            sum[2] += v[2];
        }
        if (m & 8) != 0 {
            let v = u[p + 1];
            sum[0] += v[0];
            sum[1] += v[1];
            sum[2] += v[2];
        }
        let inv = c_info.inv_denom;
        let cur = u[p];
        u[p] = [
            cur[0] * keep + (sum[0] * inv) * omega,
            cur[1] * keep + (sum[1] * inv) * omega,
            cur[2] * keep + (sum[2] * inv) * omega,
        ];
    };

    // The most cells from one cell to the first one past its lower neighbour.
    let mut lag = 1;
    let mut end = 0;
    for (i, c) in cells.iter().enumerate() {
        while end < cells.len() && cells[end].p <= c.p + w {
            end += 1;
        }
        lag = lag.max(end - i);
    }
    let n = cells.len();
    let mut left = iters;
    while left > 0 {
        let sweeps = left.min(SWEEPS);
        for step in 0..n + (sweeps - 1) * lag {
            for k in 0..sweeps {
                let Some(idx) = step.checked_sub(k * lag) else {
                    break;
                };
                if idx < n {
                    relax(idx);
                }
            }
        }
        left -= sweeps;
    }
}
