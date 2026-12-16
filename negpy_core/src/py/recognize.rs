use numpy::{PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::recognize;

/// What the recognition found: (picture, film_base, base_rgb, coverage, reason, film_strip).
type Outcome<'py> = (
    Option<(f64, f64, f64, f64)>,
    Option<(f64, f64, f64, f64)>,
    Option<(f64, f64, f64)>,
    f64,
    Option<String>,
    Option<(f64, f64, f64, f64)>,
);

/// The base mask of the film-base chain: (mask, base_rgb) on an HxWx3 float32 linear source.
type BaseMaskOutcome<'py> = (Bound<'py, numpy::PyArrayDyn<u8>>, Option<(f64, f64, f64)>);

/// `recognize_regions(pixels, picture)` of an HxWx3 float32 linear source: the film-base mask chain.
///
/// `picture` is the fallback picture box in pixels (`[x0, y0, x1, y1]`).
#[pyfunction]
fn recognize_regions(
    py: Python<'_>,
    img: PyReadonlyArrayDyn<'_, f32>,
    picture: Option<(f64, f64, f64, f64)>,
) -> PyResult<Outcome<'static>> {
    let shape = img.shape();
    if shape.len() != 3 || shape[2] != 3 {
        return Err(PyValueError::new_err("recognize needs an HxWx3 array"));
    }
    let (h, w) = (shape[0], shape[1]);
    let data = img
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    let box_pixels = picture.map(|(x0, y0, x1, y1)| [x0, y0, x1, y1]);
    Ok(super::detach(py, data.len(), || {
        let outcome = recognize::recognize(data, w, h, box_pixels);
        (
            outcome.picture.map(|r| (r[0], r[1], r[2], r[3])),
            outcome.film_base.map(|r| (r[0], r[1], r[2], r[3])),
            outcome.base_rgb.map(|c| (c[0], c[1], c[2])),
            outcome.coverage,
            outcome.reason,
            outcome.film_strip.map(|r| (r[0], r[1], r[2], r[3])),
        )
    }))
}

/// The base mask of the film-base chain: (mask, base_rgb) on an HxWx3 float32 linear source.
#[pyfunction]
fn base_mask<'py>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, f32>,
) -> PyResult<BaseMaskOutcome<'py>> {
    let shape = img.shape();
    if shape.len() != 3 || shape[2] != 3 {
        return Err(PyValueError::new_err("base_mask needs an HxWx3 array"));
    }
    let (h, w) = (shape[0], shape[1]);
    let data = img
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    let (mask, rgb): (Vec<u8>, Option<(f64, f64, f64)>) = super::detach(py, data.len(), || {
        let Some(planes) = recognize::PixelPlanes::extract(data, w, h) else {
            return (Vec::new(), None);
        };
        let Some(colour) = recognize::pick_base_colour_public(
            data,
            &planes,
            recognize::BaseColourOptions::default(),
            w,
            h,
        ) else {
            return (Vec::new(), None);
        };
        let Some(mask) =
            recognize::base_mask(&planes, colour, recognize::BaseMaskOptions::default())
        else {
            return (Vec::new(), Some((colour[0], colour[1], colour[2])));
        };
        (mask.mask, Some((colour[0], colour[1], colour[2])))
    });
    let array = numpy::PyArray1::from_vec(py, mask).reshape(vec![h, w])?;
    Ok((array, rgb))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(recognize_regions, m)?)?;
    m.add_function(wrap_pyfunction!(base_mask, m)?)
}
