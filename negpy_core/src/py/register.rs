use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{register, sift};

fn gray<'a>(img: &'a PyReadonlyArray2<'_, u8>) -> PyResult<(&'a [u8], usize, usize)> {
    let (h, w) = (img.shape()[0], img.shape()[1]);
    let data = img
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous uint8 image"))?;
    Ok((data, h, w))
}

/// `register_pair(ref_proxy, mov_proxy, min_inliers)`: (2x3 matrix as 6 floats, inliers), or
/// None when the pair has no usable overlap.
#[pyfunction]
fn register_pair(
    py: Python<'_>,
    ref_proxy: PyReadonlyArray2<'_, u8>,
    mov_proxy: PyReadonlyArray2<'_, u8>,
    min_inliers: usize,
) -> PyResult<Option<([f64; 6], usize)>> {
    let (r, m) = (gray(&ref_proxy)?, gray(&mov_proxy)?);
    Ok(super::detach(py, r.0.len() + m.0.len(), || {
        register::register_pair(r, m, min_inliers)
    }))
}

type PointPair<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>);

/// `register_pair`'s ratio-test matches: (moving points, reference points) as Nx2 float32
/// arrays, or None when either proxy has under two features.
#[pyfunction]
fn match_points<'py>(
    py: Python<'py>,
    ref_proxy: PyReadonlyArray2<'py, u8>,
    mov_proxy: PyReadonlyArray2<'py, u8>,
) -> PyResult<Option<PointPair<'py>>> {
    let (r, m) = (gray(&ref_proxy)?, gray(&mov_proxy)?);
    let found = super::detach(py, r.0.len() + m.0.len(), || register::match_points(r, m));
    let Some((mov_pts, ref_pts)) = found else {
        return Ok(None);
    };
    let to_array = |pts: Vec<[f32; 2]>| {
        let n = pts.len();
        PyArray1::from_vec(py, pts.into_iter().flatten().collect::<Vec<f32>>()).reshape([n, 2])
    };
    Ok(Some((to_array(mov_pts)?, to_array(ref_pts)?)))
}

/// `register_pair`'s fit of matched points over a `(w, h)` moving proxy: (2x3 matrix as 6
/// floats, RANSAC inliers), or None under `min_inliers`.
#[pyfunction]
fn fit_pair(
    py: Python<'_>,
    mov_pts: PyReadonlyArray2<'_, f32>,
    ref_pts: PyReadonlyArray2<'_, f32>,
    size: (usize, usize),
    min_inliers: usize,
) -> PyResult<Option<([f64; 6], usize)>> {
    let points = |a: &PyReadonlyArray2<'_, f32>| -> PyResult<Vec<[f32; 2]>> {
        if a.shape()[1] != 2 {
            return Err(PyValueError::new_err("fit_pair needs Nx2 point arrays"));
        }
        let flat = a
            .as_slice()
            .map_err(|_| PyValueError::new_err("fit_pair needs contiguous arrays"))?;
        Ok(flat.as_chunks::<2>().0.to_vec())
    };
    let (mv, rf) = (points(&mov_pts)?, points(&ref_pts)?);
    if mv.len() != rf.len() {
        return Err(PyValueError::new_err("fit_pair needs equal point counts"));
    }
    Ok(super::detach(py, mv.len(), || {
        register::fit_pair(&mv, &rf, size, min_inliers)
    }))
}

type Detected<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<u8>>);

/// `cv2.SIFT_create(nfeatures).detectAndCompute(gray, None)`: an Nx2 float32 array of keypoint
/// positions and the Nx128 uint8 descriptors.
#[pyfunction]
fn sift_detect<'py>(
    py: Python<'py>,
    img: PyReadonlyArray2<'py, u8>,
    nfeatures: usize,
) -> PyResult<Detected<'py>> {
    let (data, h, w) = gray(&img)?;
    let (kp, desc) = super::detach(py, data.len(), || {
        sift::detect_and_compute(data, h, w, nfeatures)
    });
    let pts: Vec<Vec<f32>> = kp.iter().map(|k| vec![k.x, k.y]).collect();
    let desc: Vec<Vec<u8>> = desc.iter().map(|d| d.to_vec()).collect();
    let err = |e: numpy::FromVecError| PyValueError::new_err(e.to_string());
    let pts = if pts.is_empty() {
        PyArray2::zeros(py, [0, 2], false)
    } else {
        PyArray2::from_vec2(py, &pts).map_err(err)?
    };
    let desc = if desc.is_empty() {
        PyArray2::zeros(py, [0, sift::DESCR_LEN], false)
    } else {
        PyArray2::from_vec2(py, &desc).map_err(err)?
    };
    Ok((pts, desc))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(register_pair, m)?)?;
    m.add_function(wrap_pyfunction!(match_points, m)?)?;
    m.add_function(wrap_pyfunction!(fit_pair, m)?)?;
    m.add_function(wrap_pyfunction!(sift_detect, m)?)
}
