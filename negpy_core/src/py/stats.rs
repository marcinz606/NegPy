use numpy::{PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

use crate::stats;

/// `np.percentile(values, q)` for each q, bit for bit, on a contiguous 1-D float32 array.
#[pyfunction]
fn percentiles(
    py: Python<'_>,
    values: PyReadonlyArray1<'_, f32>,
    qs: Vec<f64>,
) -> PyResult<Vec<f32>> {
    if qs.iter().any(|q| !(0.0..=100.0).contains(q)) {
        return Err(PyValueError::new_err(
            "Percentiles must be in the range [0, 100]",
        ));
    }
    let values = values
        .as_slice()
        .map_err(|_| PyValueError::new_err("percentiles needs a contiguous array"))?;
    super::detach(py, values.len(), || stats::percentiles(values, &qs))
        .ok_or_else(|| PyIndexError::new_err("percentiles of an empty array"))
}

/// `np.sort(grid.reshape(-1, 3), axis=0)` of a contiguous float32 array.
#[pyfunction]
fn sort_channels<'py>(
    py: Python<'py>,
    grid: numpy::PyReadonlyArrayDyn<'py, f32>,
) -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
    let data = grid
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    if !data.len().is_multiple_of(3) {
        return Err(PyValueError::new_err("needs three channels"));
    }
    let out = numpy::PyArray2::<f32>::zeros(py, [data.len() / 3, 3], false);
    {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        super::detach(py, data.len(), || crate::stats::sort_channels(data, dst));
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sort_channels, m)?)?;
    m.add_function(wrap_pyfunction!(percentiles, m)?)
}
