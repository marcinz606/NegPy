use numpy::{PyArray3, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::ahd::{self, mosaic};

type Mat3 = [[f32; 3]; 3];
type Pattern = [[u8; 2]; 2];

/// LibRaw's camera to sRGB matrix for a camera's XYZ matrix, and the daylight multipliers it
/// computes with it: (3x3 rows, 3 multipliers).
#[pyfunction]
fn libraw_rgb_cam(cam_xyz: Mat3) -> (Mat3, [f32; 3]) {
    ahd::setup::rgb_cam(&cam_xyz)
}

fn check(height: usize, width: usize, pattern: Pattern) -> PyResult<()> {
    if height.min(width) < ahd::MIN_SIDE {
        return Err(PyValueError::new_err("the image is too small"));
    }
    if ahd::cell_filters(pattern).is_none() {
        return Err(PyValueError::new_err(
            "pattern is not a standard Bayer cell",
        ));
    }
    Ok(())
}

/// Demosaics what `mosaic` returns, or None if it returns None.
fn demosaiced<'py>(
    py: Python<'py>,
    (height, width): (usize, usize),
    pattern: Pattern,
    rgb_cam: Mat3,
    mosaic: impl FnOnce() -> Option<Vec<u16>> + Send,
) -> PyResult<Option<Bound<'py, PyArray3<u16>>>> {
    let out = PyArray3::<u16>::zeros(py, [height, width, 3], false);
    let done = {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        super::detach(py, dst.len(), || {
            let mosaic = mosaic()?;
            let (dst, _) = dst.as_chunks_mut::<3>();
            ahd::demosaic(&mosaic, width, pattern, &rgb_cam, dst);
            Some(())
        })
    };
    Ok(done.map(|()| out))
}

/// The visible part of a sensor readout, checked.
fn visible<'a>(
    sensor: &'a PyReadonlyArray2<'_, u16>,
    (top, left): (usize, usize),
    (height, width): (usize, usize),
) -> PyResult<(&'a [u16], mosaic::Window)> {
    let &[rows, stride] = sensor.shape() else {
        return Err(PyValueError::new_err("sensor needs 2 dimensions"));
    };
    let fits =
        |at: usize, n: usize, limit: usize| at.checked_add(n).is_some_and(|end| end <= limit);
    if !fits(top, height, rows) || !fits(left, width, stride) {
        return Err(PyValueError::new_err(
            "the visible area is outside the sensor",
        ));
    }
    let window = mosaic::Window {
        stride,
        top,
        left,
        height,
        width,
    };
    let sensor = sensor
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    Ok((sensor, window))
}

/// LibRaw's AHD decode of the `size` = (height, width) visible pixels at `origin` = (top, left)
/// of a uint16 sensor readout, as a height x width x 3 uint16 array. `pattern` is the 2x2
/// pattern of colour indices (0 R, 1 G, 2 B, 3 second G), `black` and `multipliers` the black
/// level and white balance of each index, `maximum` the white level above black and `rgb_cam`
/// LibRaw's camera matrix. None if no pixel is above black.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn ahd_from_sensor<'py>(
    py: Python<'py>,
    sensor: PyReadonlyArray2<'py, u16>,
    origin: (usize, usize),
    size: (usize, usize),
    pattern: Pattern,
    black: [u16; 4],
    multipliers: [f32; 4],
    maximum: u32,
    rgb_cam: Mat3,
) -> PyResult<Option<Bound<'py, PyArray3<u16>>>> {
    check(size.0, size.1, pattern)?;
    let (sensor, window) = visible(&sensor, origin, size)?;
    let gains = mosaic::gains(multipliers, maximum);
    demosaiced(py, size, pattern, rgb_cam, move || {
        mosaic::from_sensor(sensor, window, pattern, black, gains)
    })
}

/// LibRaw's `half_size` decode, one pixel per 2x2 cell, as a ceil(height / 2) x ceil(width / 2)
/// x 3 uint16 array. The arguments are as in `ahd_from_sensor`. None if no pixel is above black.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn half_from_sensor<'py>(
    py: Python<'py>,
    sensor: PyReadonlyArray2<'py, u16>,
    origin: (usize, usize),
    size: (usize, usize),
    pattern: Pattern,
    black: [u16; 4],
    multipliers: [f32; 4],
    maximum: u32,
) -> PyResult<Option<Bound<'py, PyArray3<u16>>>> {
    check(size.0, size.1, pattern)?;
    let (sensor, window) = visible(&sensor, origin, size)?;
    let gains = mosaic::gains(multipliers, maximum);
    let shape = [size.0.div_ceil(2), size.1.div_ceil(2), 3];
    let out = PyArray3::<u16>::zeros(py, shape, false);
    let done = {
        let mut rw = out.readwrite();
        let (dst, _) = rw.as_slice_mut()?.as_chunks_mut::<3>();
        super::detach(py, size.0 * size.1, || {
            mosaic::half_size(sensor, window, pattern, black, gains, dst)
        })
    };
    Ok(done.then_some(out))
}

/// LibRaw's AHD demosaic of a mosaic given as 2x2 cells after black level and white balance
/// (uint16, ceil(height / 2) x ceil(width / 2) x 4 colour indices), as a height x width x 3
/// uint16 array. `pattern` and `rgb_cam` are as in `ahd_from_sensor`.
#[pyfunction]
fn ahd_from_cells<'py>(
    py: Python<'py>,
    cells: PyReadonlyArray3<'py, u16>,
    size: (usize, usize),
    pattern: Pattern,
    rgb_cam: Mat3,
) -> PyResult<Option<Bound<'py, PyArray3<u16>>>> {
    check(size.0, size.1, pattern)?;
    if cells.shape() != [size.0.div_ceil(2), size.1.div_ceil(2), 4] {
        return Err(PyValueError::new_err("cells do not match the size"));
    }
    let cells = cells
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    demosaiced(py, size, pattern, rgb_cam, move || {
        let (cells, _) = cells.as_chunks::<4>();
        Some(mosaic::from_cells(cells, size.1, size.0, pattern))
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("AHD_HAS_SIMD", ahd::HAS_SIMD)?;
    m.add_function(wrap_pyfunction!(libraw_rgb_cam, m)?)?;
    m.add_function(wrap_pyfunction!(ahd_from_sensor, m)?)?;
    m.add_function(wrap_pyfunction!(half_from_sensor, m)?)?;
    m.add_function(wrap_pyfunction!(ahd_from_cells, m)?)
}
