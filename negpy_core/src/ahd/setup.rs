//! The tables LibRaw's AHD derives from the camera's colour matrix, recomputed from what rawpy
//! exposes. Each must equal LibRaw's value bit for bit, because AHD compares the Lab values they
//! give: the operations, their order and their precision follow the C++ code, fused where its
//! compiler fuses them (see `super::madd`).

use std::sync::OnceLock;

use super::madd;

/// LibRaw_constants::xyz_rgb, sRGB to XYZ.
const XYZ_RGB: [[f64; 3]; 3] = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];
/// LibRaw_constants::d65_white.
const D65_WHITE: [f32; 3] = [0.95047, 1.0, 1.08883];

/// `super::madd` in f64.
#[inline(always)]
fn madd64(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(target_arch = "aarch64")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a * b + c
    }
}

/// cam_xyz_coeff() for 3 colours: the camera to sRGB matrix (LibRaw's `rgb_cam`) of a camera's
/// XYZ matrix, and the daylight multipliers it stores as `pre_mul` on the way.
pub fn rgb_cam(cam_xyz: &[[f32; 3]; 3]) -> ([[f32; 3]; 3], [f32; 3]) {
    let mut cam_rgb = [[0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                cam_rgb[i][j] = madd64(cam_xyz[i][k] as f64, XYZ_RGB[k][j], cam_rgb[i][j]);
            }
        }
    }
    let mut pre_mul = [1f32; 3];
    for (row, pre) in cam_rgb.iter_mut().zip(&mut pre_mul) {
        let num = row[0] + row[1] + row[2];
        if num > 0.00001 {
            *row = row.map(|v| v / num);
            *pre = (1.0 / num) as f32;
        } else {
            *row = [0.0; 3];
        }
    }
    let inverse = pseudoinverse(&cam_rgb);
    let out = [0, 1, 2].map(|i| [0, 1, 2].map(|j| inverse[j][i] as f32));
    (out, pre_mul)
}

/// pseudoinverse() for size 3.
fn pseudoinverse(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut work = [[0f64; 6]; 3];
    for i in 0..3 {
        work[i][i + 3] = 1.0;
        for j in 0..3 {
            for row in m {
                work[i][j] = madd64(row[i], row[j], work[i][j]);
            }
        }
    }
    for i in 0..3 {
        let num = work[i][i];
        if num.abs() > 0.00001f32 as f64 {
            work[i] = work[i].map(|v| v / num);
        }
        let pivot = work[i];
        for (k, row) in work.iter_mut().enumerate() {
            if k != i {
                let num = row[i];
                for (v, p) in row.iter_mut().zip(pivot) {
                    *v = madd64(-p, num, *v);
                }
            }
        }
    }
    let mut out = [[0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                out[i][j] = madd64(work[j][k + 3], m[i][k], out[i][j]);
            }
        }
    }
    out
}

/// cielab(0, 0)'s `xyz_cam`: camera RGB to XYZ over the D65 white. The fourth column is unused.
pub(super) fn xyz_cam(rgb_cam: &[[f32; 3]; 3]) -> [[f32; 4]; 3] {
    let mut out = [[0f32; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                out[i][j] += (XYZ_RGB[i][k] * rgb_cam[k][j] as f64 / D65_WHITE[i] as f64) as f32;
            }
        }
    }
    out
}

/// cielab(0, 0)'s `cbrt`. `powf` is the platform's C `powf`, which is what LibRaw calls: the
/// `libm` crate, the rule elsewhere, rounds a tenth of these entries differently from macOS.
pub(super) fn cbrt_table() -> &'static [f32; 0x10000] {
    static TABLE: OnceLock<Box<[f32; 0x10000]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = Box::new([0f32; 0x10000]);
        for (i, v) in t.iter_mut().enumerate() {
            let r = i as f32 / 65535.0;
            *v = if r > 0.008856 {
                r.powf(1.0 / 3.0)
            } else {
                madd(7.787, r, 16.0 / 116.0)
            };
        }
        t
    })
}

// The values were read on AArch64, where LibRaw fuses its multiply-adds.
#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    /// LibRaw 0.22.1's own values for a Sony ILCE-6400 file, read from its structs.
    #[test]
    fn matches_libraw_values() {
        const RGB_BITS: [[u32; 3]; 3] = [
            [0x3fc391fd, 0xbe9aba0c, 0xbe671bd3],
            [0xbe45028c, 0x3fcf9b38, 0xbedbeb9a],
            [0x3c6c0d4e, 0xbed859e5, 0x3fb43e5f],
        ];
        const XYZ_BITS: [[u32; 3]; 3] = [
            [0x3f17e806, 0x3ecc32c4, 0x3bff4c80],
            [0x3e40e9a5, 0x3f8856fc, 0xbe81d0c0],
            [0x3c98baee, 0xbe49563d, 0x3f96c7dc],
        ];
        const PRE_BITS: [u32; 3] = [0x4029c4dd, 0x3f6f8e47, 0x3fb37f79];
        let (rgb, pre_mul) = rgb_cam(&[
            [0.7657, -0.2847, -0.0607],
            [-0.4083, 1.1966, 0.2389],
            [-0.0684, 0.1418, 0.5844],
        ]);
        assert_eq!(rgb.map(|r| r.map(f32::to_bits)), RGB_BITS);
        assert_eq!(
            xyz_cam(&rgb).map(|r| [r[0], r[1], r[2]].map(f32::to_bits)),
            XYZ_BITS
        );
        assert_eq!(pre_mul.map(f32::to_bits), PRE_BITS);
        // A matrix whose result changes if any of this is not fused as LibRaw's is.
        let (rgb, _) = rgb_cam(&[
            [0.998, 0.2566, -0.2569],
            [-0.3768, 0.6387, -0.2572],
            [-0.6839, 0.3518, 0.8501],
        ]);
        let want: [[u32; 3]; 3] = [
            [0x3fc5e333, 0xbaafc963, 0xbf0b6e80],
            [0x3ee5332a, 0x3a98c0ab, 0x3f0d1a0b],
            [0x3eb1cc71, 0xba0d2719, 0x3f273d12],
        ];
        assert_eq!(rgb.map(|r| r.map(f32::to_bits)), want);
    }

    /// LibRaw's threshold, 0.008856, falls between entries 580 and 581.
    #[test]
    fn the_cube_root_starts_where_libraws_does() {
        let r = |i: usize| i as f32 / 65535.0;
        let line = |i| madd(7.787, r(i), 16.0 / 116.0);
        let root = |i| r(i).powf(1.0 / 3.0);
        let t = cbrt_table();
        assert!(line(580) != root(580) && line(581) != root(581));
        assert_eq!([t[580], t[581]], [line(580), root(581)]);
    }
}
