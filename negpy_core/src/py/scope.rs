use numpy::{IntoPyArray, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::scope;

fn counts<'a>(counts: &'a PyReadonlyArray1<'_, f64>) -> PyResult<&'a [f64]> {
    let c = counts
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs contiguous counts"))?;
    if c.len() != scope::SCOPE_BINS {
        return Err(PyValueError::new_err("needs one count per bin"));
    }
    Ok(c)
}

/// Where the vectorscope's flat float64 (hue, chroma) counts land on a `size` x `size` picture.
#[pyclass(frozen)]
struct ScopeMap(scope::ScopeMap);

#[pymethods]
impl ScopeMap {
    #[new]
    fn new(py: Python<'_>, size: usize, log: bool) -> PyResult<Self> {
        if !(8..=4096).contains(&size) {
            return Err(PyValueError::new_err("needs a size from 8 to 4096"));
        }
        Ok(Self(super::detach(py, size * size, || {
            scope::ScopeMap::new(size, log)
        })))
    }

    /// (size, size) float32 photo pixels per display pixel.
    fn density<'py>(
        &self,
        py: Python<'py>,
        flat: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (c, n) = (counts(&flat)?, self.0.size());
        super::detach(py, n * n, || self.0.density(c))
            .into_pyarray(py)
            .reshape([n, n])
    }

    /// (size, size, 4) premultiplied uint8 pixels, colored from `faint` to `dense` by density.
    fn image<'py>(
        &self,
        py: Python<'py>,
        flat: PyReadonlyArray1<'py, f64>,
        faint: PyReadonlyArray3<'py, u8>,
        dense: PyReadonlyArray3<'py, u8>,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let (c, n) = (counts(&flat)?, self.0.size());
        let bad = |_| PyValueError::new_err("needs contiguous colors");
        let (f, d) = (
            faint.as_slice().map_err(bad)?,
            dense.as_slice().map_err(bad)?,
        );
        if f.len() != n * n * 3 || d.len() != n * n * 3 {
            return Err(PyValueError::new_err("needs one color per pixel"));
        }
        super::detach(py, n * n, || self.0.image(c, f, d))
            .into_pyarray(py)
            .reshape([n, n, 4])
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ScopeMap>()
}
