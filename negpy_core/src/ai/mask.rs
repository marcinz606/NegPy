//! A row-major single-channel soft mask.

/// A soft mask: one probability per pixel, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Mask {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// The probabilities, `width * height` of them.
    pub values: Vec<f32>,
}

impl Mask {
    /// A mask of the given size, all zero.
    pub fn zeros(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            values: vec![0.0; width.saturating_mul(height)],
        }
    }

    /// The value at a pixel, zero outside the mask.
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.values
            .get(y.saturating_mul(self.width).saturating_add(x))
            .copied()
            .unwrap_or(0.0)
    }

    /// The value at a point, bilinearly sampled. The coordinates are pixel centres and
    /// the edges clamp.
    pub fn sample(&self, x: f64, y: f64) -> f32 {
        if self.width == 0 || self.height == 0 || !x.is_finite() || !y.is_finite() {
            return 0.0;
        }
        let x = x.clamp(0.0, self.width.saturating_sub(1) as f64);
        let y = y.clamp(0.0, self.height.saturating_sub(1) as f64);
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let fx = (x - x0 as f64) as f32;
        let fy = (y - y0 as f64) as f32;
        let top = self.get(x0, y0) * (1.0 - fx) + self.get(x1, y0) * fx;
        let bottom = self.get(x0, y1) * (1.0 - fx) + self.get(x1, y1) * fx;
        top * (1.0 - fy) + bottom * fy
    }

    /// The share of the mask above a threshold, 0 to 1.
    pub fn coverage(&self, threshold: f32) -> f64 {
        if self.values.is_empty() {
            return 0.0;
        }
        self.values
            .iter()
            .filter(|value| **value >= threshold)
            .count() as f64
            / self.values.len() as f64
    }

    /// The largest value in the mask.
    pub fn peak(&self) -> f32 {
        self.values.iter().copied().fold(0.0, f32::max)
    }

    /// The bounding box of the pixels above a threshold, as `(left, top, right, bottom)`
    /// in pixels. `None` when nothing crosses the threshold.
    pub fn bounds(&self, threshold: f32) -> Option<[usize; 4]> {
        let mut left = self.width;
        let mut top = self.height;
        let mut right = 0usize;
        let mut bottom = 0usize;
        let mut found = false;
        for y in 0..self.height {
            for x in 0..self.width {
                if self.get(x, y) >= threshold {
                    found = true;
                    left = left.min(x);
                    top = top.min(y);
                    right = right.max(x + 1);
                    bottom = bottom.max(y + 1);
                }
            }
        }
        found.then_some([left, top, right, bottom])
    }

    /// The mask resampled to another size, bilinearly.
    pub fn resized(&self, width: usize, height: usize) -> Self {
        let mut output = Self::zeros(width, height);
        if width == 0 || height == 0 {
            return output;
        }
        for y in 0..height {
            for x in 0..width {
                let sx = (x as f64 + 0.5) * self.width as f64 / width as f64 - 0.5;
                let sy = (y as f64 + 0.5) * self.height as f64 / height as f64 - 0.5;
                output.values[y * width + x] = self.sample(sx, sy);
            }
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 覆盖率只算过门槛的像素() {
        let mut mask = Mask::zeros(2, 2);
        mask.values[0] = 0.9;
        mask.values[3] = 0.4;
        assert!((mask.coverage(0.5) - 0.25).abs() < 1e-9);
        assert!((mask.coverage(0.1) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn 边界框取过门槛像素的外沿() {
        let mut mask = Mask::zeros(4, 4);
        mask.values[5] = 1.0;
        mask.values[6] = 1.0;
        assert_eq!(mask.bounds(0.5), Some([1, 1, 3, 2]));
    }

    #[test]
    fn 全零掩膜没有边界框() {
        assert_eq!(Mask::zeros(4, 4).bounds(0.5), None);
    }
}
