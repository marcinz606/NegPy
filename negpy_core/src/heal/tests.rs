use super::*;

fn synthetic_grain(h: usize, w: usize, base: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; 3 * h * w];
    let mut s = 0x1234_5678u32;
    for v in &mut out {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        let n = ((s >> 8) as f32 / (1u32 << 24) as f32) - 0.5;
        *v = (base + 0.03 * n).clamp(0.01, 0.99);
    }
    out
}

#[test]
fn heals_speck_dodges_neighbour_dust_and_preserves_film_grain() {
    let (h, w) = (120, 120);
    let clean = synthetic_grain(h, w, 0.45);
    let mut img = clean.clone();
    // Primary speck at (60, 60) and unclicked neighbour dust specks nearby.
    for (cy, cx) in [(60usize, 60usize), (60, 76), (46, 60)] {
        for y in cy - 3..=cy + 3 {
            for x in cx - 3..=cx + 3 {
                let i = 3 * (y * w + x);
                img[i..i + 3].fill(0.95);
            }
        }
    }
    let orig = img.clone();
    heal_strokes(
        &mut img,
        (h, w),
        &[HealStroke {
            rect: (20, 20, 100, 100),
            path: &[(40, 40)],
            brush: 8,
            avoid: None,
        }],
    )
    .unwrap();

    // Mean level restored and real grain variance preserved inside healed disc!
    let mut vals = Vec::new();
    for y in 57..=63 {
        for x in 57..=63 {
            vals.push(img[3 * (y * w + x)]);
        }
    }
    let mean: f32 = vals.iter().sum::<f32>() / vals.len() as f32;
    let var: f32 = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / vals.len() as f32;
    assert!((mean - 0.45).abs() < 0.02, "mean={mean}");
    assert!(
        var.sqrt() > 0.004,
        "grain was blurred away: std={}",
        var.sqrt()
    );

    // Outside the brush radius (8 px) must stay byte-identical.
    assert_eq!(img[3 * (60 * w + 76)], orig[3 * (60 * w + 76)]);
}

#[test]
fn takes_no_donor_from_the_avoid_mask() {
    let (h, w) = (96, 96);
    let mut img = synthetic_grain(h, w, 0.35);
    let mut avoid = vec![0u8; h * w];
    for y in 0..45 {
        avoid[y * w..(y + 1) * w].fill(1);
    }
    for y in 0..44 {
        for x in 0..w {
            img[3 * (y * w + x) + 1] = 0.90;
        }
    }
    for y in 46..51 {
        img[3 * (y * w + 46)..3 * (y * w + 51)].fill(0.98);
    }
    let stroke = HealStroke {
        rect: (0, 0, w, h),
        path: &[(48, 48)],
        brush: 5,
        avoid: Some(&avoid),
    };
    heal_strokes(&mut img, (h, w), &[stroke]).unwrap();
    let green: f32 = (46..51)
        .flat_map(|y| (46..51).map(move |x| 3 * (y * w + x) + 1))
        .map(|i| img[i])
        .sum::<f32>()
        / 25.0;
    assert!((green - 0.35).abs() < 0.04, "green={green}");
}

#[test]
fn never_relaxes_the_avoid_mask() {
    let (h, w) = (48, 48);
    let at = |y: usize, x: usize| 3 * (y * w + x);
    let heal = |img: &mut [f32], brush: i64, avoid: &[u8]| {
        let stroke = HealStroke {
            rect: (0, 0, w, h),
            path: &[(24, 24)],
            brush,
            avoid: Some(avoid),
        };
        heal_strokes(img, (h, w), &[stroke]).unwrap();
    };

    // Only a 2 px border is clean.
    let mut img = synthetic_grain(h, w, 0.32);
    let mut avoid = vec![0u8; h * w];
    for y in 2..h - 2 {
        avoid[y * w + 2..(y + 1) * w - 2].fill(1);
        img[at(y, 2)..at(y, w - 2)].fill(0.96);
    }
    for y in 22..27 {
        img[at(y, 22)..at(y, 27)].fill(0.85);
    }
    heal(&mut img, 5, &avoid);
    let core: f32 = (23..26)
        .map(|y| img[at(y, 23)..at(y, 26)].iter().sum::<f32>())
        .sum::<f32>()
        / 27.0;
    assert!(core < 0.42, "core={core}");

    // Nothing is clean: the hole keeps out of the masked tone.
    let mut img = vec![0.98f32; 3 * h * w];
    for y in 20..29 {
        img[at(y, 20)..at(y, 29)].fill(0.25);
    }
    heal(&mut img, 3, &vec![1u8; h * w]);
    assert!(img[at(24, 24)] < 0.35, "hole={}", img[at(24, 24)]);
}

#[test]
fn reconstructs_horizon_and_gradient_across_curved_hair() {
    let (h, w) = (140, 180);
    let mut clean = vec![0.0f32; 3 * h * w];
    for y in 0..h {
        for x in 0..w {
            let ramp = 0.25 + 0.35 * (x as f32 / w as f32);
            let step = if y < 70 { 1.0 } else { 0.40 };
            let i = 3 * (y * w + x);
            clean[i..i + 3].fill(ramp * step);
        }
    }
    let mut img = clean.clone();
    // Curved hair crossing sky -> horizon -> ground!
    let mut path = Vec::new();
    for y in 30..110 {
        let x = 90 + ((y as i64 - 70) * (y as i64 - 70)) / 80;
        path.push((x - 40, y as i64 - 10));
        for dy in -1..=1 {
            for dx in -1..=1 {
                let yy = (y as i64 + dy) as usize;
                let xx = (x + dx) as usize;
                let i = 3 * (yy * w + xx);
                img[i..i + 3].fill(0.96);
            }
        }
    }

    heal_strokes(
        &mut img,
        (h, w),
        &[HealStroke {
            rect: (40, 10, 150, 130),
            path: &path,
            brush: 5,
            avoid: None,
        }],
    )
    .unwrap();

    for y in 35..105 {
        let x = (90 + ((y as i64 - 70) * (y as i64 - 70)) / 80) as usize;
        let got = img[3 * (y * w + x)];
        let want = clean[3 * (y * w + x)];
        assert!(
            (got - want).abs() < 0.03,
            "row {y} col {x}: got {got:.4}, want {want:.4}"
        );
    }
}

#[test]
fn reconstructs_tight_circular_arc_via_rotated_patches() {
    // Upper semicircle only (`rect` stops above circle center `(60, 58)`), with the horizontal
    // top apex `(60, 32)` wiped out by a vertical scratch: NO unrotated horizontal arc segment
    // exists anywhere in the crop, so PatchMatch must rotate shoulder patches (`±18°..±38°`).
    let (h, w) = (80, 120);
    let mut clean = synthetic_grain(h, w, 0.22);
    let (cx, cy, rad) = (60.0f32, 58.0f32, 26.0f32);
    for y in 0..h {
        for x in 0..w {
            let d = ((x as f32 - cx).hypot(y as f32 - cy) - rad).abs();
            if d <= 2.2 {
                let w_ring = ((2.2 - d) / 1.4).clamp(0.0, 1.0);
                let i = 3 * (y * w + x);
                for c in 0..3 {
                    clean[i + c] = clean[i + c] * (1.0 - w_ring) + 0.82 * w_ring;
                }
            }
        }
    }
    let mut img = clean.clone();
    let mut path = Vec::new();
    for y in 22..=44 {
        path.push((60 - 12, y - 10));
        for dx in -3..=3 {
            let i = 3 * (y as usize * w + (60 + dx) as usize);
            img[i..i + 3].fill(0.04);
        }
    }
    heal_strokes(
        &mut img,
        (h, w),
        &[HealStroke {
            rect: (12, 10, 108, 56),
            path: &path,
            brush: 5,
            avoid: None,
        }],
    )
    .unwrap();

    // Apex `(60, 32)` must be reconstructed as a bright ring peak (`> 0.62`), while inside `(60, 40)`
    // and outside `(60, 24)` stay dark background (`< 0.34`).
    let apex = img[3 * (32 * w + 60)];
    let outside = img[3 * (24 * w + 60)];
    let inside = img[3 * (40 * w + 60)];
    assert!(apex > 0.60, "circle apex broken: apex={apex:.4}");
    assert!(
        outside < 0.34 && inside < 0.34,
        "ring smeared: out={outside:.4}, in={inside:.4}"
    );
}

#[test]
fn reconstructs_tapered_perspective_stripe_via_scaled_patches() {
    let (h, w) = (120, 120);
    let mut clean = synthetic_grain(h, w, 0.20);
    for y in 0..h {
        let hw = 1.6 + 0.045 * y as f32;
        for x in 0..w {
            let d = (x as f32 - 60.0).abs();
            if d <= hw + 1.0 {
                let t = ((hw + 1.0 - d) / 1.2).clamp(0.0, 1.0);
                let i = 3 * (y * w + x);
                for c in 0..3 {
                    clean[i + c] = clean[i + c] * (1.0 - t) + 0.80 * t;
                }
            }
        }
    }
    let mut img = clean.clone();
    let mut path = Vec::new();
    for x in 40..=80 {
        path.push((x - 20, 56 - 20));
        for dy in -2..=2 {
            let i = 3 * ((56 + dy) as usize * w + x as usize);
            img[i..i + 3].fill(0.04);
        }
    }
    heal_strokes(
        &mut img,
        (h, w),
        &[HealStroke {
            rect: (20, 20, 100, 96),
            path: &path,
            brush: 4,
            avoid: None,
        }],
    )
    .unwrap();

    let center = img[3 * (56 * w + 60)];
    let flank = img[3 * (56 * w + 52)];
    assert!(
        center > 0.68 && flank < 0.30,
        "center={center:.4}, flank={flank:.4}"
    );
}

#[test]
fn preserves_correlated_coarse_dye_cloud_clumps_without_confetti() {
    let (h, w) = (160, 160);
    // Synthesize spatially correlated ~6 px dye-cloud clumps (not 1x1 white noise).
    let raw = synthetic_grain(h, w, 0.32);
    let mut rgb = vec![[0.0f32; 3]; h * w];
    for p in 0..h * w {
        rgb[p] = [
            (raw[3 * p] - 0.32) * 5.5,
            (raw[3 * p + 1] - 0.32) * 5.5,
            (raw[3 * p + 2] - 0.32) * 5.5,
        ];
    }
    let clouds = smooth_box_rgb(&smooth3_rgb(&rgb, (h, w)), 2, (h, w));
    let fine = synthetic_grain(h, w, 0.0);
    let mut clean = vec![0.0f32; 3 * h * w];
    for p in 0..h * w {
        for c in 0..3 {
            let fn_v = (fine[3 * p + c] - 0.025) * 0.35;
            clean[3 * p + c] = (0.32 + clouds[p][c] + fn_v).clamp(0.05, 0.92);
        }
    }
    let mut img = clean.clone();
    let mut path = Vec::new();
    for y in 40..=120 {
        path.push((80 - 20, y - 20));
        for dx in -5..=5 {
            let i = 3 * (y as usize * w + (80 + dx) as usize);
            img[i..i + 3].fill(0.95);
        }
    }
    heal_strokes(
        &mut img,
        (h, w),
        &[HealStroke {
            rect: (20, 10, 140, 150),
            path: &path,
            brush: 8,
            avoid: None,
        }],
    )
    .unwrap();

    // Measure lag-4 RMS (multi-pixel clump amplitude) and lag-1 / lag-4 ratio inside healed strip vs clean.
    let band_stats = |buf: &[f32]| -> (f32, f32) {
        let mut s1 = 0.0f64;
        let mut n1 = 0usize;
        let mut s4 = 0.0f64;
        let mut n4 = 0usize;
        for y in 44..116 {
            for x in 74..85 {
                for c in 0..3 {
                    let d1 = buf[3 * (y * w + x + 1) + c] - buf[3 * (y * w + x) + c];
                    s1 += (d1 * d1) as f64;
                    n1 += 1;
                }
            }
            for x in 74..82 {
                for c in 0..3 {
                    let d4 = buf[3 * (y * w + x + 4) + c] - buf[3 * (y * w + x) + c];
                    s4 += (d4 * d4) as f64;
                    n4 += 1;
                }
            }
        }
        (
            (s1 / n1 as f64).sqrt() as f32,
            (s4 / n4 as f64).sqrt() as f32,
        )
    };
    let (c_l1, c_l4) = band_stats(&clean);
    let (h_l1, h_l4) = band_stats(&img);
    assert!(
        h_l4 > 0.75 * c_l4,
        "coarse dye-cloud clumps collapsed: healed_lag4={h_l4:.4}, clean_lag4={c_l4:.4}"
    );
    assert!(
        h_l1 / h_l4 < 1.25 * (c_l1 / c_l4),
        "clumpy grain turned into 1x1 confetti: healed_ratio={:.3}, clean_ratio={:.3}",
        h_l1 / h_l4,
        c_l1 / c_l4
    );
}

#[test]
fn long_diagonal_stroke_splits_into_bounded_crops() {
    // A full-frame diagonal at export scale: every crop stays near the brush, never the bbox.
    let (h, w) = (2400usize, 3600usize);
    let path = [(180i64, 120i64), (3420, 2280)];
    let stroke = HealStroke {
        rect: (0, 0, w, h),
        path: &path,
        brush: 6,
        avoid: None,
    };
    let subs = subdivide_long_stroke(&stroke, (h, w)).expect("a long stroke subdivides");
    assert!(subs.len() >= 8, "only {} sub-strokes", subs.len());
    let mut total = 0usize;
    for sub in &subs {
        let (x0, y0, x1, y1) = sub.rect;
        assert!(
            x1 - x0 <= 512 && y1 - y0 <= 512,
            "crop {:?} grows with the stroke",
            sub.rect
        );
        assert!(!sub.path.is_empty());
        total += (x1 - x0) * (y1 - y0);
    }
    assert!(total * 4 < h * w, "sub-crops cover {total} of {} px", h * w);
}

#[test]
fn long_stroke_heals_in_few_phases_that_never_share_a_pixel() {
    let (h, w) = (900usize, 1400usize);
    // The last leg crosses the first one.
    let crossing = [
        (60i64, 450i64),
        (1300, 450),
        (1300, 700),
        (400, 700),
        (400, 60),
    ];
    for (path, most) in [(&crossing[..2], 2), (&crossing[..], 4)] {
        let stroke = HealStroke {
            rect: (0, 0, w, h),
            path,
            brush: 9,
            avoid: None,
        };
        let subs = subdivide_long_stroke(&stroke, (h, w)).expect("a long stroke subdivides");
        let phases = subs.last().unwrap().phase + 1;
        assert!(phases <= most, "{phases} phases");
        let mut full = vec![0u8; h * w];
        rasterize_stroke_clipped(&mut full, w, h, path, 9);
        let mut healed = vec![0u8; h * w];
        for phase in subs.chunk_by(|a, b| a.phase == b.phase) {
            let mut now = vec![0u8; h * w];
            for sub in phase {
                let (x0, y0, x1, y1) = sub.rect;
                let (cw, ch) = (x1 - x0, y1 - y0);
                let mut cover = vec![0u8; cw * ch];
                rasterize_stroke_clipped(&mut cover, cw, ch, &sub.path, 9);
                for y in 0..ch {
                    for x in 0..cw {
                        let (p, q) = (y * cw + x, (y0 + y) * w + x0 + x);
                        if cover[p] != 0 {
                            assert_eq!(now[q], 0, "two sub-strokes of a phase write one pixel");
                            now[q] = 1;
                        } else if full[q] != 0 && healed[q] == 0 {
                            let masked = sub.avoid.as_ref().is_some_and(|m| m[p] != 0);
                            assert!(masked, "an unhealed pixel is open to donors");
                        }
                    }
                }
            }
            healed.iter_mut().zip(&now).for_each(|(a, &b)| *a |= b);
        }
    }
}

#[test]
fn upsamples_rotated_coarse_nnf_centered() {
    // A 2x2 fine block upsampled from a rotated coarse donor must center at (2*cqx + 0.5, 2*cqy + 0.5),
    // matching the unrotated `2*cqx + (px & 1)` lattice mean without a -0.5 px shift.
    let (h, w) = (220usize, 220usize);
    let (ch, cw) = (h / 2, w / 2);
    let mut hole = vec![0u8; h * w];
    let mut count = 0usize;
    for y in 16..204 {
        for x in 16..204 {
            hole[y * w + x] = 1;
            count += 1;
        }
    }
    assert!(count > 32_768);
    let mut lvl = Level {
        h,
        w,
        img: vec![[0.4f32; 3]; h * w],
        hole,
        hard_bad: vec![0u8; h * w],
        speck_bad: vec![0u8; h * w],
        grain_floor: (0.0, 0.0, 0.0, 0.0),
    };
    let c_entry = NnfEntry::with_xform(4, 5, 9); // +30 deg at coarse (4, 5) -> fine center (8.5, 10.5)
    let coarse_nnf = vec![c_entry; ch * cw];
    let (nnf, _) = solve_level(&mut lvl, Some((&coarse_nnf, (ch, cw))), 0);

    let mut sum_x = 0i32;
    let mut sum_y = 0i32;
    for py in 100..102 {
        for px in 100..102 {
            let e = nnf[py * w + px];
            assert_eq!(e.rot, 9);
            sum_x += e.qx_q8;
            sum_y += e.qy_q8;
        }
    }
    // Mean of 4 sub-pixels in Q8 must equal `256 * (2 * 4 + 0.5) = 2176` and `256 * (2 * 5 + 0.5) = 2688`.
    assert!((sum_x - 4 * (8 * 256 + 128)).abs() <= 4, "sum_x={sum_x}");
    assert!((sum_y - 4 * (10 * 256 + 128)).abs() <= 4, "sum_y={sum_y}");
}
