//! The rotation and scale table of the patch search, and an entry of the nearest-neighbor field.

pub(super) const N_XFORM: usize = 25;

#[derive(Clone, Copy)]
pub(super) struct XformSpec {
    pub(super) a_f: f32,
    pub(super) b_f: f32,
    pub(super) a_q8: i32,
    pub(super) b_q8: i32,
    pub(super) pen: f32,
}

/// Deterministic 2D similarity table (`a = s cos(theta), b = s sin(theta)`):
/// `[0]` exact integer identity (`0°, 1.00x`), `[1..=14]` small-angle rotations (`±6°..±45°` at `1.00x`),
/// and `[15..=24]` tight perspective foreshortening scales (`0.88x` and `1.14x` at `0°, ±8°, ±18°`).
/// Stored as exact Q8 fixed-point and IEEE-754 f32 literals so bits never depend on libm/CPU trig.
#[allow(clippy::excessive_precision)]
pub(super) const XFORM_TABLE: [XformSpec; N_XFORM] = [
    XformSpec {
        a_f: 1.00000000,
        b_f: 0.00000000,
        a_q8: 256,
        b_q8: 0,
        pen: 0.00000000,
    }, // [ 0]  +0 deg, 1.00x
    XformSpec {
        a_f: 0.99452190,
        b_f: 0.10452846,
        a_q8: 255,
        b_q8: 27,
        pen: 0.02631595,
    }, // [ 1]  +6 deg, 1.00x
    XformSpec {
        a_f: 0.99452190,
        b_f: -0.10452846,
        a_q8: 255,
        b_q8: -27,
        pen: 0.02631595,
    }, // [ 2]  -6 deg, 1.00x
    XformSpec {
        a_f: 0.97814760,
        b_f: 0.20791169,
        a_q8: 250,
        b_q8: 53,
        pen: 0.03026379,
    }, // [ 3] +12 deg, 1.00x
    XformSpec {
        a_f: 0.97814760,
        b_f: -0.20791169,
        a_q8: 250,
        b_q8: -53,
        pen: 0.03026379,
    }, // [ 4] -12 deg, 1.00x
    XformSpec {
        a_f: 0.95105652,
        b_f: 0.30901699,
        a_q8: 243,
        b_q8: 79,
        pen: 0.03684353,
    }, // [ 5] +18 deg, 1.00x
    XformSpec {
        a_f: 0.95105652,
        b_f: -0.30901699,
        a_q8: 243,
        b_q8: -79,
        pen: 0.03684353,
    }, // [ 6] -18 deg, 1.00x
    XformSpec {
        a_f: 0.91354546,
        b_f: 0.40673664,
        a_q8: 234,
        b_q8: 104,
        pen: 0.04605516,
    }, // [ 7] +24 deg, 1.00x
    XformSpec {
        a_f: 0.91354546,
        b_f: -0.40673664,
        a_q8: 234,
        b_q8: -104,
        pen: 0.04605516,
    }, // [ 8] -24 deg, 1.00x
    XformSpec {
        a_f: 0.86602540,
        b_f: 0.50000000,
        a_q8: 222,
        b_q8: 128,
        pen: 0.05789868,
    }, // [ 9] +30 deg, 1.00x
    XformSpec {
        a_f: 0.86602540,
        b_f: -0.50000000,
        a_q8: 222,
        b_q8: -128,
        pen: 0.05789868,
    }, // [10] -30 deg, 1.00x
    XformSpec {
        a_f: 0.78801075,
        b_f: 0.61566148,
        a_q8: 202,
        b_q8: 158,
        pen: 0.07778411,
    }, // [11] +38 deg, 1.00x
    XformSpec {
        a_f: 0.78801075,
        b_f: -0.61566148,
        a_q8: 202,
        b_q8: -158,
        pen: 0.07778411,
    }, // [12] -38 deg, 1.00x
    XformSpec {
        a_f: core::f32::consts::FRAC_1_SQRT_2,
        b_f: core::f32::consts::FRAC_1_SQRT_2,
        a_q8: 181,
        b_q8: 181,
        pen: 0.09902203,
    }, // [13] +45 deg, 1.00x
    XformSpec {
        a_f: core::f32::consts::FRAC_1_SQRT_2,
        b_f: -core::f32::consts::FRAC_1_SQRT_2,
        a_q8: 181,
        b_q8: -181,
        pen: 0.09902203,
    }, // [14] -45 deg, 1.00x
    XformSpec {
        a_f: 0.88000000,
        b_f: 0.00000000,
        a_q8: 225,
        b_q8: 0,
        pen: 0.03317069,
    }, // [15]  +0 deg, 0.88x
    XformSpec {
        a_f: 0.87143590,
        b_f: 0.12247233,
        a_q8: 223,
        b_q8: 31,
        pen: 0.03551015,
    }, // [16]  +8 deg, 0.88x
    XformSpec {
        a_f: 0.87143590,
        b_f: -0.12247233,
        a_q8: 223,
        b_q8: -31,
        pen: 0.03551015,
    }, // [17]  -8 deg, 0.88x
    XformSpec {
        a_f: 0.83692973,
        b_f: 0.27193496,
        a_q8: 214,
        b_q8: 70,
        pen: 0.04501421,
    }, // [18] +18 deg, 0.88x
    XformSpec {
        a_f: 0.83692973,
        b_f: -0.27193496,
        a_q8: 214,
        b_q8: -70,
        pen: 0.04501421,
    }, // [19] -18 deg, 0.88x
    XformSpec {
        a_f: 1.14000000,
        b_f: 0.00000000,
        a_q8: 292,
        b_q8: 0,
        pen: 0.03358420,
    }, // [20]  +0 deg, 1.14x
    XformSpec {
        a_f: 1.12890560,
        b_f: 0.15865734,
        a_q8: 289,
        b_q8: 41,
        pen: 0.03592366,
    }, // [21]  +8 deg, 1.14x
    XformSpec {
        a_f: 1.12890560,
        b_f: -0.15865734,
        a_q8: 289,
        b_q8: -41,
        pen: 0.03592366,
    }, // [22]  -8 deg, 1.14x
    XformSpec {
        a_f: 1.08420443,
        b_f: 0.35227937,
        a_q8: 278,
        b_q8: 90,
        pen: 0.04542773,
    }, // [23] +18 deg, 1.14x
    XformSpec {
        a_f: 1.08420443,
        b_f: -0.35227937,
        a_q8: 278,
        b_q8: -90,
        pen: 0.04542773,
    }, // [24] -18 deg, 1.14x
];

pub(super) const XFORM_NEIGHBORS: [(u8, u8); N_XFORM] = [
    (1, 2),
    (0, 3),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
    (4, 8),
    (5, 9),
    (6, 10),
    (7, 11),
    (8, 12),
    (9, 13),
    (10, 14),
    (11, 15),
    (12, 20),
    (0, 16),
    (15, 18),
    (15, 19),
    (16, 5),
    (17, 6),
    (0, 21),
    (20, 23),
    (20, 24),
    (21, 5),
    (22, 6),
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct NnfEntry {
    pub(super) qx_q8: i32,
    pub(super) qy_q8: i32,
    pub(super) rot: u8,
}

impl NnfEntry {
    #[inline]
    pub(super) fn int(qx: i32, qy: i32) -> Self {
        Self {
            qx_q8: qx * 256,
            qy_q8: qy * 256,
            rot: 0,
        }
    }

    #[inline]
    pub(super) fn with_xform(qx: i32, qy: i32, rot: u8) -> Self {
        Self {
            qx_q8: qx * 256,
            qy_q8: qy * 256,
            rot,
        }
    }

    #[inline]
    pub(super) fn nearest_px(self) -> (i32, i32) {
        ((self.qx_q8 + 128) >> 8, (self.qy_q8 + 128) >> 8)
    }

    #[inline]
    pub(super) fn step_target(self, sx: i32, sy: i32) -> Self {
        if self.rot == 0 {
            Self {
                qx_q8: self.qx_q8 + sx * 256,
                qy_q8: self.qy_q8 + sy * 256,
                rot: 0,
            }
        } else {
            let spec = &XFORM_TABLE[self.rot as usize];
            Self {
                qx_q8: self.qx_q8 + sx * spec.a_q8 - sy * spec.b_q8,
                qy_q8: self.qy_q8 + sx * spec.b_q8 + sy * spec.a_q8,
                rot: self.rot,
            }
        }
    }
}
