//! The toe expansion of negpy/features/process/thin.py on the linear source.

use multiversion::multiversion;
use rayon::prelude::*;

use crate::mathf::{exp_f64, exp10_f64, log10_f64};

const LOG_FLOOR: f64 = 1e-6;

/// The numbers of one frame's lift, all from `thin.py`.
#[derive(Clone, Copy, Debug)]
pub struct Lift {
    /// The clear film base, per-channel log10 transmittance.
    pub base: [f64; 3],
    pub luma: [f64; 3],
    pub gain: f64,
    pub knee: f64,
    /// The share of the toe gain the color differences take, and their scale at the film base
    /// and at a dense tone.
    pub chroma: f64,
    pub saturation: f64,
    pub dense_saturation: f64,
    /// The density over which the gain rises from none above the film base, so base grain stays.
    pub noise: f64,
}

impl Lift {
    /// (the extra slope over the gain, its integral from the base) at a density above the base, with
    /// t = e^(-d / knee) and u = e^(-d / noise): the slope is t * (1 - u)^2.
    #[inline(always)]
    fn guarded(&self, d: f64) -> (f64, f64, f64) {
        let d = d.max(0.0);
        let t = exp_f64(-d / self.knee);
        let u = exp_f64(-d / self.noise);
        let m1 = 1.0 / (1.0 / self.knee + 1.0 / self.noise);
        let m2 = 1.0 / (1.0 / self.knee + 2.0 / self.noise);
        let area = self.knee * (1.0 - t) - 2.0 * m1 * (1.0 - t * u) + m2 * (1.0 - t * u * u);
        (t, t * (1.0 - u) * (1.0 - u), area)
    }
}

/// The luma density l above the base becomes l + gain * knee * (1 - e^(-l / knee)), less what
/// `noise` holds back; film at the base or thinner stays. The color differences from the luma take `chroma` of the slope.
pub fn lift(src: &[f32], dst: &mut [f32], p: Lift) {
    dst.par_chunks_mut(3 * 4096)
        .zip(src.par_chunks(3 * 4096))
        .for_each(|(d, s)| lift_block(s, d, p));
}

#[multiversion(targets(
    "x86_64+avx512f+avx512bw+avx512vl+avx512dq",
    "x86_64+avx2+fma",
    "aarch64+neon"
))]
fn lift_block(src: &[f32], dst: &mut [f32], p: Lift) {
    for (o, x) in dst
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<3>().0)
    {
        let d0 = p.base[0] - log10_f64((x[0] as f64).max(LOG_FLOOR));
        let d1 = p.base[1] - log10_f64((x[1] as f64).max(LOG_FLOOR));
        let d2 = p.base[2] - log10_f64((x[2] as f64).max(LOG_FLOOR));
        let l = p.luma[0] * d0 + p.luma[1] * d1 + p.luma[2] * d2;
        let (t, slope, area) = p.guarded(l);
        let e = l + p.gain * area;
        let s = p.dense_saturation + (p.saturation - p.dense_saturation) * t;
        let k = (1.0 + p.chroma * p.gain * slope) * s;
        o[0] = exp10_f64(p.base[0] - (e + (d0 - l) * k)) as f32;
        o[1] = exp10_f64(p.base[1] - (e + (d1 - l) * k)) as f32;
        o[2] = exp10_f64(p.base[2] - (e + (d2 - l) * k)) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> Lift {
        Lift {
            base: [-0.3, -0.6, -0.9],
            luma: [0.2974, 0.6273, 0.0753],
            gain: 3.0,
            knee: 0.18,
            chroma: 0.25,
            saturation: 0.7,
            dense_saturation: 0.7,
            noise: 0.01,
        }
    }

    fn at(d: f64) -> f64 {
        let p = params();
        let src: Vec<f32> = p.base.iter().map(|b| 10f64.powf(b - d) as f32).collect();
        let mut out = vec![0.0f32; 3];
        lift(&src, &mut out, p);
        p.base[1] - (out[1] as f64).log10()
    }

    #[test]
    fn the_base_stays_and_the_order_of_tones_holds() {
        assert!(at(0.0).abs() < 1e-6);
        let tones: Vec<f64> = (0..40).map(|i| at(i as f64 * 0.05)).collect();
        assert!(tones.windows(2).all(|w| w[1] > w[0]));
    }

    #[test]
    fn a_dense_tone_moves_by_the_whole_lift_and_keeps_its_slope() {
        let area = params().guarded(9.0).2;
        assert!(area > 0.9 * 0.18 - 0.01 && (at(2.0) - 2.0 - 3.0 * area).abs() < 1e-4);
        assert!(((at(2.1) - at(2.0)) - 0.1).abs() < 1e-3);
    }
}
