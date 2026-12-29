use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::thin::{self, Lift};

/// `thin.lift_source` of an HxWx3 linear image with (base, luma weights, (gain, knee, chroma,
/// saturation, dense saturation)). `noise` keeps the gain off the base grain.
#[pyfunction]
fn thin_lift(
    py: Python<'_>,
    x: PyReadonlyArrayDyn<'_, f32>,
    base: [f64; 3],
    luma: [f64; 3],
    shape: (f64, f64, f64, f64, f64),
    noise: f64,
    mut out: PyReadwriteArrayDyn<'_, f32>,
) -> PyResult<()> {
    if x.shape().len() != 3 || x.shape()[2] != 3 || out.shape() != x.shape() {
        return Err(PyValueError::new_err(
            "needs an HxWx3 image and a matching out",
        ));
    }
    let (gain, knee, chroma, saturation, dense_saturation) = shape;
    if !(knee > 0.0 && noise > 0.0) {
        return Err(PyValueError::new_err("needs a positive knee and noise"));
    }
    let src = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs contiguous arrays"))?;
    let dst = out
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("needs a contiguous out"))?;
    let p = Lift {
        base,
        luma,
        gain,
        knee,
        chroma,
        saturation,
        dense_saturation,
        noise,
    };
    super::detach(py, dst.len(), || thin::lift(src, dst, p));
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(thin_lift, m)?)
}
