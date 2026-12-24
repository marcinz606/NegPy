//! The log code of NegPy's demosaic and its integer metric. A constant colour ratio (white
//! balance, a film mask) is a constant offset between the codes of two channels.
//!
//! The tables come from `libm` and all else is integer math, so every CPU gives the same bits.

use std::sync::LazyLock;

use super::{Metric, Sample};

/// Added to each linear sample: keeps the noise near black from dominating the code.
const OFFSET: f64 = 8.0;
const MAX: f64 = 65535.0;

pub(super) struct Tables {
    code: Vec<u16>,
    linear: Vec<u16>,
    unit: Vec<f32>,
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let range = libm::log2((MAX + OFFSET) / OFFSET);
    let code = |v: u16| libm::round(MAX * libm::log2((v as f64 + OFFSET) / OFFSET) / range);
    let linear = |c: u16| (OFFSET * (libm::exp2(c as f64 * range / MAX) - 1.0)).clamp(0.0, MAX);
    Tables {
        code: (0..=u16::MAX).map(|v| code(v) as u16).collect(),
        linear: (0..=u16::MAX)
            .map(|c| libm::round(linear(c)) as u16)
            .collect(),
        unit: (0..=u16::MAX).map(|c| (linear(c) / MAX) as f32).collect(),
    }
});

impl Tables {
    #[inline(always)]
    pub(super) fn linear(&self, code: u16) -> u16 {
        self.linear[code as usize]
    }
    #[inline(always)]
    pub(super) fn unit(&self, code: u16) -> f32 {
        self.unit[code as usize]
    }
}

pub(crate) struct LogCode(&'static Tables);

impl LogCode {
    pub(crate) fn new() -> Self {
        LogCode(&TABLES)
    }
}

impl Metric for LogCode {
    const CODED: bool = true;

    #[inline(always)]
    fn encode(&self, v: u16) -> u16 {
        self.0.code[v as usize]
    }

    /// Fits a short, and so do the differences of two triples.
    #[inline(always)]
    fn triple(&self, rgb: [u16; 3]) -> [i16; 3] {
        let [r, g, b] = rgb.map(i32::from);
        [
            ((r + 2 * g + b) >> 3) as i16,
            ((r - g) >> 2) as i16,
            ((b - g) >> 2) as i16,
        ]
    }

    #[inline(always)]
    fn roughness(&self, second: [i32; 3]) -> f32 {
        let [l, a, b] = second.map(|v| v as f32);
        l * l + a * a + b * b
    }

    #[inline(always)]
    fn output<P: Sample>(&self, rgb: [u16; 3], own: usize, measured: u16) -> P {
        P::from_codes(rgb, self.0, own, measured)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_spans_the_range_and_returns_close_to_the_sample() {
        let t = &*TABLES;
        assert_eq!((t.code[0], t.code[65535]), (0, 65535));
        assert_eq!((t.linear(0), t.linear(65535)), (0, 65535));
        assert_eq!((t.unit(0), t.unit(65535)), (0.0, 1.0));
        assert!(t.code.is_sorted() && t.linear.is_sorted() && t.unit.is_sorted());
        for v in 0..=u16::MAX {
            let back = t.linear(t.code[v as usize]);
            assert!(back.abs_diff(v) <= 5, "{v} -> {back}");
        }
    }
}
