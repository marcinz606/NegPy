use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::meter::{self, Activity, ChannelNorm, NeutralConsts};

/// Per channel (floor, floor is float64, span, span is float64), as the caller's types decide.
type Norm = [(f64, bool, f64, bool); 3];

/// The data and size of an HxWx3 float32 grid.
fn grid_of<'a>(grid: &'a PyReadonlyArrayDyn<'_, f32>) -> PyResult<(&'a [f32], usize, usize)> {
    let [h, w, 3] = grid.shape()[..] else {
        return Err(PyValueError::new_err("needs an HxWx3 array"));
    };
    let data = grid
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    Ok((data, h, w))
}

fn activity((block, gate, min_fraction): (usize, f32, f64)) -> PyResult<Activity> {
    if block == 0 {
        return Err(PyValueError::new_err("block must be positive"));
    }
    Ok(Activity {
        block,
        gate,
        min_fraction,
    })
}

/// The per-channel normalization of a reading, as `ChannelNorm` reads it.
fn normalize(norm: Option<Norm>) -> Option<[ChannelNorm; 3]> {
    let norm = norm.map(|n| {
        n.map(|(floor, floor_wide, span, span_wide)| ChannelNorm {
            floor,
            floor_wide,
            span,
            span_wide,
        })
    });
    norm
}

/// The textured luma of a grid, normalized when `norm` is given.
fn textured((data, h, w): (&[f32], usize, usize), norm: Option<Norm>, a: Activity) -> Vec<f32> {
    let norm = normalize(norm);
    meter::textured_cells(meter::luma(data, norm.as_ref()), h, w, a)
}

/// The metering mask of a grid: an HxW uint8 array, non-zero inside the region.
fn mask_of(mask: &PyReadonlyArrayDyn<'_, u8>, h: usize, w: usize) -> PyResult<Vec<u8>> {
    let [mh, mw] = mask.shape()[..] else {
        return Err(PyValueError::new_err("the mask needs an HxW array"));
    };
    if mh != h || mw != w {
        return Err(PyValueError::new_err("the mask must match the grid's size"));
    }
    mask.as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous mask"))
        .map(|data| data.to_vec())
}

/// The textured luma of a grid, reading only the cells the mask holds.
///
/// The mask is the metering region the AI found, in the grid's own cells. A cell
/// outside the region never reaches the reading.
fn masked_textured(
    (data, h, w): (&[f32], usize, usize),
    mask: &[u8],
    norm: Option<Norm>,
    a: Activity,
) -> Vec<f32> {
    let norm = normalize(norm);
    meter::textured_cells_masked(&meter::luma(data, norm.as_ref()), h, w, a, Some(mask))
}

/// The textured luma of a grid, reading only the cells the mask holds.
///
/// The result is the luma plane with the masked-out cells dropped.
#[pyfunction]
#[pyo3(signature = (grid, mask, norm, gate))]
fn masked_textured_luma(
    py: Python<'_>,
    grid: PyReadonlyArrayDyn<'_, f32>,
    mask: PyReadonlyArrayDyn<'_, u8>,
    norm: Option<Norm>,
    gate: (usize, f32, f64),
) -> PyResult<Vec<f32>> {
    let (g, h, w) = grid_of(&grid)?;
    let mask_data = mask_of(&mask, h, w)?;
    let (a, norm) = (activity(gate)?, normalize(norm));
    Ok(super::detach(py, g.len(), || {
        meter::textured_cells_masked(&meter::luma(g, norm.as_ref()), h, w, a, Some(&mask_data))
    }))
}

/// `np.percentile` of the grid's textured normalized luma over the masked cells:
/// shadow reach, highlight hold.
#[pyfunction]
#[pyo3(signature = (grid, mask, norm, gate, q))]
fn masked_textured_percentile(
    py: Python<'_>,
    grid: PyReadonlyArrayDyn<'_, f32>,
    mask: PyReadonlyArrayDyn<'_, u8>,
    norm: Option<Norm>,
    gate: (usize, f32, f64),
    q: f64,
) -> PyResult<f32> {
    let (g, h, w) = grid_of(&grid)?;
    let mask_data = mask_of(&mask, h, w)?;
    let a = activity(gate)?;
    Ok(super::detach(py, g.len(), || {
        let lum = masked_textured((g, h, w), &mask_data, norm, a);
        meter::percentile(&lum, q)
    }))
}

/// The anchor meter's measurement over the grid's textured normalized luma, masked.
#[pyfunction]
#[pyo3(signature = (grid, mask, norm, gate, clip))]
fn masked_textured_anchor(
    py: Python<'_>,
    grid: PyReadonlyArrayDyn<'_, f32>,
    mask: PyReadonlyArrayDyn<'_, u8>,
    norm: Option<Norm>,
    gate: (usize, f32, f64),
    clip: f64,
) -> PyResult<f64> {
    let (g, h, w) = grid_of(&grid)?;
    let mask_data = mask_of(&mask, h, w)?;
    let a = activity(gate)?;
    Ok(super::detach(py, g.len(), || {
        let lum = masked_textured((g, h, w), &mask_data, norm, a);
        meter::anchor_measure(&lum, clip)
    }))
}

/// The textural range of the grid's textured raw-log luma, masked.
#[pyfunction]
#[pyo3(signature = (grid, mask, gate, clip))]
fn masked_textured_range(
    py: Python<'_>,
    grid: PyReadonlyArrayDyn<'_, f32>,
    mask: PyReadonlyArrayDyn<'_, u8>,
    gate: (usize, f32, f64),
    clip: f64,
) -> PyResult<f64> {
    let (g, h, w) = grid_of(&grid)?;
    let mask_data = mask_of(&mask, h, w)?;
    let a = activity(gate)?;
    Ok(super::detach(py, g.len(), || {
        let lum = masked_textured((g, h, w), &mask_data, None, a);
        meter::textural_range(&lum, clip)
    }))
}

/// `np.percentile` (float32 q) of the grid's textured normalized luma: shadow reach, highlight hold.
#[pyfunction]
fn textured_percentile(
    py: Python<'_>,
    grid: PyReadonlyArrayDyn<'_, f32>,
    norm: Norm,
    gate: (usize, f32, f64),
    q: f64,
) -> PyResult<f32> {
    let (g, a) = (grid_of(&grid)?, activity(gate)?);
    Ok(super::detach(py, g.0.len(), || {
        meter::percentile(&textured(g, Some(norm), a), q)
    }))
}

/// The anchor meter's measurement over the grid's textured normalized luma.
#[pyfunction]
fn textured_anchor(
    py: Python<'_>,
    grid: PyReadonlyArrayDyn<'_, f32>,
    norm: Norm,
    gate: (usize, f32, f64),
    clip: f64,
) -> PyResult<f64> {
    let (g, a) = (grid_of(&grid)?, activity(gate)?);
    Ok(super::detach(py, g.0.len(), || {
        meter::anchor_measure(&textured(g, Some(norm), a), clip)
    }))
}

/// The textural range of the grid's textured raw-log luma.
#[pyfunction]
fn textured_range(
    py: Python<'_>,
    grid: PyReadonlyArrayDyn<'_, f32>,
    gate: (usize, f32, f64),
    clip: f64,
) -> PyResult<f64> {
    let (g, a) = (grid_of(&grid)?, activity(gate)?);
    Ok(super::detach(py, g.0.len(), || {
        meter::textural_range(&textured(g, None, a), clip)
    }))
}

type Band = (f32, f32);
type Sector = (f32, f32, f32);
type Triplet = (f64, f64, f64);
/// (midtone, shadow, highlight or None, confidence).
type Axis = (Triplet, Triplet, Option<Triplet>, f64);
/// quantile, cap, first-pass cap, min pixels, highlight/mid/shadow bands, foliage and sky
/// sectors, n0, agreement (dead zone, scale), width (dead zone, scale).
type Consts = (
    f64,
    f64,
    f64,
    usize,
    Band,
    Band,
    Band,
    Sector,
    Sector,
    f64,
    (f64, f64),
    (f64, f64),
);

fn triplet(r: [f64; 3]) -> Triplet {
    (r[0], r[1], r[2])
}

/// `measure_neutral_axis_from_log` of a cropped block-median grid: (midtone, shadow,
/// highlight or None, confidence), or None.
#[pyfunction]
fn neutral_axis(
    py: Python<'_>,
    grid: PyReadonlyArrayDyn<'_, f32>,
    floors: Triplet,
    ceils: Triplet,
    exclude_subjects: bool,
    consts: Consts,
) -> PyResult<Option<Axis>> {
    let (data, _, _) = grid_of(&grid)?;
    let (
        quantile,
        cap,
        first_pass_cap,
        min_pixels,
        highlight,
        mid,
        shadow,
        foliage,
        sky,
        n0,
        agreement,
        width,
    ) = consts;
    let c = NeutralConsts {
        quantile,
        cap,
        first_pass_cap,
        min_pixels,
        highlight,
        mid,
        shadow,
        subjects: [foliage, sky],
        n0,
        agreement,
        width,
    };
    let f = [floors.0, floors.1, floors.2];
    let e = [ceils.0, ceils.1, ceils.2];
    let axis = super::detach(py, data.len(), || {
        meter::neutral_axis(
            data,
            (f.map(|v| v as f32), e.map(|v| v as f32)),
            (f, e),
            exclude_subjects,
            &c,
        )
    });
    Ok(axis.map(|a| {
        (
            triplet(a.mid),
            triplet(a.shadow),
            a.highlight.map(triplet),
            a.confidence,
        )
    }))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(textured_percentile, m)?)?;
    m.add_function(wrap_pyfunction!(textured_anchor, m)?)?;
    m.add_function(wrap_pyfunction!(textured_range, m)?)?;
    m.add_function(wrap_pyfunction!(masked_textured_luma, m)?)?;
    m.add_function(wrap_pyfunction!(masked_textured_percentile, m)?)?;
    m.add_function(wrap_pyfunction!(masked_textured_anchor, m)?)?;
    m.add_function(wrap_pyfunction!(masked_textured_range, m)?)?;
    m.add_function(wrap_pyfunction!(neutral_axis, m)?)
}
