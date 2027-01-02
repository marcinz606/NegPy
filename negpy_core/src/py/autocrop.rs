use numpy::{
    IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::autocrop::{self, Template};

/// `_top_edge_slope(lum, (y1, y2, x1, x2))` on an HxW float32 luminance plane: degrees or None.
#[pyfunction]
fn top_edge_slope(
    py: Python<'_>,
    lum: PyReadonlyArray2<'_, f32>,
    roi: (i64, i64, i64, i64),
) -> PyResult<Option<f64>> {
    let dims = (lum.shape()[0], lum.shape()[1]);
    let img = lum
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous plane"))?;
    let (y1, _, x1, x2) = roi;
    Ok(super::detach(py, img.len(), || {
        autocrop::top_edge_slope(img, dims, (y1, x1, x2))
    }))
}

/// `_rect_from_edge_profile` for a float32 profile, its contrast and the roll template's
/// (center_x, width, fallback_width, top, height, center_mad, width_mad).
#[pyfunction]
fn rect_from_edge_profile(
    py: Python<'_>,
    profile: PyReadonlyArray1<'_, f32>,
    contrast: f64,
    template: (f64, f64, f64, f64, f64, f64, f64),
) -> PyResult<Option<(f64, f64, f64, f64)>> {
    let p = profile
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous profile"))?;
    let (center_x, width, fallback_width, top, height, center_mad, width_mad) = template;
    let t = Template {
        center_x,
        width,
        fallback_width,
        top,
        height,
        center_mad,
        width_mad,
    };
    Ok(super::detach(py, p.len(), || {
        autocrop::rect_from_edge_profile(p, contrast, &t)
    }))
}

/// `_place_window_by_occupancy(start, end, target_len, occupancy, scale)` for a float32 profile.
#[pyfunction]
fn place_window_by_occupancy(
    py: Python<'_>,
    start: i64,
    end: i64,
    target_len: f64,
    occupancy: PyReadonlyArray1<'_, f32>,
    scale: f64,
) -> PyResult<i64> {
    let occ = occupancy
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous profile"))?;
    Ok(super::detach(py, occ.len(), || {
        autocrop::place_window_by_occupancy(start, end, target_len, occ, scale)
    }))
}

type SprocketResult = ((i64, i64, i64, i64), Option<f64>, Option<f32>);

/// `detect_sprocket_band(lum, (y1, y2, x1, x2))` on an HxW float32 detection luminance plane.
/// Returns `((top, bottom, left, right), rail_angle_or_none, bridge_luma_or_none)`.
#[pyfunction]
fn detect_sprocket_band(
    py: Python<'_>,
    lum: PyReadonlyArray2<'_, f32>,
    roi: (i64, i64, i64, i64),
) -> PyResult<SprocketResult> {
    let dims = (lum.shape()[0], lum.shape()[1]);
    let img = lum
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous plane"))?;
    let res = super::detach(py, img.len(), || {
        autocrop::detect_sprocket_band(img, dims, roi)
    });
    Ok((
        (res.insets[0], res.insets[1], res.insets[2], res.insets[3]),
        res.rail_angle,
        res.bridge_luma,
    ))
}

type OccupancyResult<'py> = (
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Option<(f32, f32, f32)>,
);

/// `picture_occupancy_profiles(rgb, (y1, y2, x1, x2), bridge_luma=None)` on an HxWx3 float32
/// detection image. Returns `(row_occupancy, col_occupancy, base_rgb_or_none)`.
#[pyfunction]
#[pyo3(signature = (rgb, roi, bridge_luma=None))]
fn picture_occupancy_profiles<'py>(
    py: Python<'py>,
    rgb: PyReadonlyArray3<'py, f32>,
    roi: (i64, i64, i64, i64),
    bridge_luma: Option<f32>,
) -> PyResult<OccupancyResult<'py>> {
    let shape = rgb.shape();
    if shape[2] != 3 {
        return Err(PyValueError::new_err("needs an HxWx3 RGB array"));
    }
    let dims = (shape[0], shape[1]);
    let data = rgb
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous RGB image"))?;
    let (row_occ, col_occ, base_rgb) = super::detach(py, data.len(), || {
        autocrop::picture_occupancy_profiles(data, dims, roi, bridge_luma)
    });
    Ok((
        row_occ.into_pyarray(py),
        col_occ.into_pyarray(py),
        base_rgb.map(|b| (b[0], b[1], b[2])),
    ))
}

/// `border_inside_occupancy(row_occ, col_occ, roi, (t, b, l, r))` -> `(t, b, l, r)` mean
/// picture occupancy in the strip just inward of each measured border.
#[pyfunction]
fn border_inside_occupancy(
    py: Python<'_>,
    row_occ: PyReadonlyArray1<'_, f32>,
    col_occ: PyReadonlyArray1<'_, f32>,
    roi: (i64, i64, i64, i64),
    borders: (f64, f64, f64, f64),
) -> PyResult<(f32, f32, f32, f32)> {
    let r = row_occ
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs contiguous row_occ"))?;
    let c = col_occ
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs contiguous col_occ"))?;
    let res = super::detach(py, r.len() + c.len(), || {
        autocrop::border_inside_occupancy(r, c, roi, [borders.0, borders.1, borders.2, borders.3])
    });
    Ok((res[0], res[1], res[2], res[3]))
}

/// `settle_border_ramps(lum, roi, (t, b, l, r))` -> settled `(t, b, l, r)` border fractions
/// advanced past the inner half of any soft film-gate optical ramp or rounded corner.
#[pyfunction]
fn settle_border_ramps(
    py: Python<'_>,
    lum: PyReadonlyArray2<'_, f32>,
    roi: (i64, i64, i64, i64),
    borders: (f64, f64, f64, f64),
) -> PyResult<(f64, f64, f64, f64)> {
    let dims = (lum.shape()[0], lum.shape()[1]);
    let img = lum
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous plane"))?;
    let res = super::detach(py, img.len(), || {
        autocrop::settle_border_ramps(img, dims, roi, [borders.0, borders.1, borders.2, borders.3])
    });
    Ok((res[0], res[1], res[2], res[3]))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(top_edge_slope, m)?)?;
    m.add_function(wrap_pyfunction!(rect_from_edge_profile, m)?)?;
    m.add_function(wrap_pyfunction!(place_window_by_occupancy, m)?)?;
    m.add_function(wrap_pyfunction!(detect_sprocket_band, m)?)?;
    m.add_function(wrap_pyfunction!(picture_occupancy_profiles, m)?)?;
    m.add_function(wrap_pyfunction!(border_inside_occupancy, m)?)?;
    m.add_function(wrap_pyfunction!(settle_border_ramps, m)?)
}
