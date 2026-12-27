use std::cell::RefCell;

use numpy::{PyReadonlyArray1, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::chart::{self, Blend, Cells, Picture, Place, Point};

thread_local! {
    /// The cells of the last chart size: a drag draws the same few sizes over and over.
    static CELLS: RefCell<Cells> = RefCell::default();
}

type Clip = (usize, usize, usize, usize);

/// Farther out than this, in pixels, Qt cuts a shape up first, and following an edge there takes too long.
const FAR: f64 = 30_000.0;

/// Whether the shape was drawn. One with a point too far out or nowhere, or cut off outside the picture, is left to
/// Qt: an error would end the app, which draws this in the middle of a paint.
fn draw(
    mut px: PyReadwriteArray2<'_, u32>,
    clip: Clip,
    place: Place,
    xs: &PyReadonlyArray1<'_, f64>,
    ys: &PyReadonlyArray1<'_, f64>,
    shape: impl FnOnce(&mut Cells, &mut Picture, &[Point]),
) -> PyResult<bool> {
    let [h, w] = px.shape()[..] else {
        return Err(PyValueError::new_err("needs a 2D picture"));
    };
    let (x0, y0, x1, y1) = clip;
    if x0 > x1 || y0 > y1 || x1 > w || y1 > h || xs.len() != ys.len() {
        return Ok(false);
    }
    let points: Vec<Point> = xs
        .as_array()
        .iter()
        .copied()
        .zip(ys.as_array().iter().copied())
        .collect();
    let Place { scale, offset } = place;
    let near = |v: f64| v.abs() < FAR; // not so for NaN either
    let fits = |p: &Point| near(p.0 * scale.0 + offset.0) && near(p.1 * scale.1 + offset.1);
    if !points.iter().all(fits) {
        return Ok(false);
    }
    let px = px
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("needs a contiguous picture"))?;
    let mut picture = Picture {
        px,
        stride: w,
        clip,
    };
    CELLS.with_borrow_mut(|cells| shape(cells, &mut picture, &points));
    Ok(true)
}

fn blend(plus: bool) -> Blend {
    if plus { Blend::Plus } else { Blend::Over }
}

/// Fill the polygon through (xs, ys), placed by `scale` and `offset`, into a premultiplied ARGB picture.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn chart_fill(
    px: PyReadwriteArray2<'_, u32>,
    clip: Clip,
    scale: Point,
    offset: Point,
    xs: PyReadonlyArray1<'_, f64>,
    ys: PyReadonlyArray1<'_, f64>,
    color: u32,
    plus: bool,
) -> PyResult<bool> {
    let place = Place { scale, offset };
    draw(px, clip, place, &xs, &ys, |cells, picture, points| {
        chart::fill(
            cells,
            picture,
            place,
            points.iter().copied(),
            color,
            blend(plus),
        )
    })
}

/// Stroke the line through (xs, ys), `width` wide before `scale`, into a premultiplied ARGB picture. `dashes` are
/// the lengths of dashes and gaps in turn, empty for a solid line.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn chart_stroke(
    px: PyReadwriteArray2<'_, u32>,
    clip: Clip,
    scale: Point,
    offset: Point,
    xs: PyReadonlyArray1<'_, f64>,
    ys: PyReadonlyArray1<'_, f64>,
    width: f64,
    dashes: Vec<f64>,
    color: u32,
    plus: bool,
) -> PyResult<bool> {
    if !dashes.len().is_multiple_of(2) || dashes.iter().any(|d| !d.is_finite() || *d <= 0.0) {
        return Err(PyValueError::new_err("needs pairs of dash and gap lengths"));
    }
    let place = Place { scale, offset };
    draw(px, clip, place, &xs, &ys, |cells, picture, points| {
        chart::stroke(
            cells,
            picture,
            place,
            points,
            width,
            &dashes,
            color,
            blend(plus),
        )
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(chart_fill, m)?)?;
    m.add_function(wrap_pyfunction!(chart_stroke, m)?)
}
