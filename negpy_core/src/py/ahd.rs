use numpy::{PyArray3, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::ahd::{self, mosaic};
use crate::markesteijn;

type Mat3 = [[f32; 3]; 3];
type Pattern = [[u8; 2]; 2];

/// Allocates an uninitialized `H x W x 3` NumPy array through NumPy's allocator so cached
/// blocks are reused without a single-threaded `memset` while holding the GIL.
fn empty3<'py, T: numpy::Element>(
    py: Python<'py>,
    shape: [usize; 3],
    dtype: &str,
) -> PyResult<Bound<'py, PyArray3<T>>> {
    Ok(py
        .import("numpy")?
        .getattr("empty")?
        .call1((shape, dtype))?
        .cast_into::<PyArray3<T>>()?)
}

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

#[allow(clippy::too_many_arguments)]
fn sensor_ahd<'py, T>(
    py: Python<'py>,
    dtype: &str,
    sensor: PyReadonlyArray2<'py, u16>,
    origin: (usize, usize),
    size: (usize, usize),
    pattern: Pattern,
    black: [u16; 4],
    multipliers: [f32; 4],
    maximum: u32,
    rgb_cam: Option<Mat3>,
    reject_zero: bool,
) -> PyResult<Option<Bound<'py, PyArray3<T>>>>
where
    T: numpy::Element + Send,
    [T; 3]: ahd::Sample,
{
    check(size.0, size.1, pattern)?;
    let (sensor, window) = visible(&sensor, origin, size)?;
    let gains = mosaic::gains(multipliers, maximum);
    let out = empty3::<T>(py, [size.0, size.1, 3], dtype)?;
    let done = {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        let n = dst.len();
        super::detach(py, n, move || {
            let (dst, _) = dst.as_chunks_mut::<3>();
            ahd::demosaic_sensor(
                sensor,
                window,
                pattern,
                black,
                gains,
                reject_zero,
                rgb_cam.as_ref(),
                dst,
            )
        })
    };
    Ok(done.then_some(out))
}

/// LibRaw's AHD decode of the `size` = (height, width) visible pixels at `origin` = (top, left)
/// of a uint16 sensor readout, as a height x width x 3 uint16 array. `pattern` is the 2x2
/// pattern of colour indices (0 R, 1 G, 2 B, 3 second G), `black` and `multipliers` the black
/// level and white balance of each index, `maximum` the white level above black and `rgb_cam`
/// LibRaw's camera matrix, or None for NegPy's own demosaic (`ahd::log_code`). None if no pixel is above black, or if `reject_zero` is set and a
/// visible pixel is 0.
#[pyfunction]
#[pyo3(signature = (sensor, origin, size, pattern, black, multipliers, maximum, rgb_cam, reject_zero=false))]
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
    rgb_cam: Option<Mat3>,
    reject_zero: bool,
) -> PyResult<Option<Bound<'py, PyArray3<u16>>>> {
    sensor_ahd(
        py,
        "uint16",
        sensor,
        origin,
        size,
        pattern,
        black,
        multipliers,
        maximum,
        rgb_cam,
        reject_zero,
    )
}

/// `ahd_from_sensor` scaled directly to unit float32 (`uint16_to_float32` arithmetic) without
/// allocating the intermediate uint16 image.
#[pyfunction]
#[pyo3(signature = (sensor, origin, size, pattern, black, multipliers, maximum, rgb_cam, reject_zero=false))]
#[allow(clippy::too_many_arguments)]
fn ahd_from_sensor_f32<'py>(
    py: Python<'py>,
    sensor: PyReadonlyArray2<'py, u16>,
    origin: (usize, usize),
    size: (usize, usize),
    pattern: Pattern,
    black: [u16; 4],
    multipliers: [f32; 4],
    maximum: u32,
    rgb_cam: Option<Mat3>,
    reject_zero: bool,
) -> PyResult<Option<Bound<'py, PyArray3<f32>>>> {
    sensor_ahd(
        py,
        "float32",
        sensor,
        origin,
        size,
        pattern,
        black,
        multipliers,
        maximum,
        rgb_cam,
        reject_zero,
    )
}

#[allow(clippy::too_many_arguments)]
fn sensor_half<'py, T>(
    py: Python<'py>,
    dtype: &str,
    sensor: PyReadonlyArray2<'py, u16>,
    origin: (usize, usize),
    size: (usize, usize),
    pattern: Pattern,
    black: [u16; 4],
    multipliers: [f32; 4],
    maximum: u32,
    reject_zero: bool,
) -> PyResult<Option<Bound<'py, PyArray3<T>>>>
where
    T: numpy::Element + Send,
    [T; 3]: ahd::Sample,
{
    check(size.0, size.1, pattern)?;
    let (sensor, window) = visible(&sensor, origin, size)?;
    let gains = mosaic::gains(multipliers, maximum);
    let shape = [size.0.div_ceil(2), size.1.div_ceil(2), 3];
    let out = empty3::<T>(py, shape, dtype)?;
    let done = {
        let mut rw = out.readwrite();
        let (dst, _) = rw.as_slice_mut()?.as_chunks_mut::<3>();
        super::detach(py, size.0 * size.1, || {
            mosaic::half_size_checked(sensor, window, pattern, black, gains, reject_zero, dst)
        })
    };
    Ok(done.then_some(out))
}

/// LibRaw's `half_size` decode, one pixel per 2x2 cell, as a ceil(height / 2) x ceil(width / 2)
/// x 3 uint16 array. The arguments are as in `ahd_from_sensor`. None if no pixel is above black.
#[pyfunction]
#[pyo3(signature = (sensor, origin, size, pattern, black, multipliers, maximum, reject_zero=false))]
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
    reject_zero: bool,
) -> PyResult<Option<Bound<'py, PyArray3<u16>>>> {
    sensor_half(
        py,
        "uint16",
        sensor,
        origin,
        size,
        pattern,
        black,
        multipliers,
        maximum,
        reject_zero,
    )
}

/// `half_from_sensor` scaled directly to unit float32 (`uint16_to_float32` arithmetic).
#[pyfunction]
#[pyo3(signature = (sensor, origin, size, pattern, black, multipliers, maximum, reject_zero=false))]
#[allow(clippy::too_many_arguments)]
fn half_from_sensor_f32<'py>(
    py: Python<'py>,
    sensor: PyReadonlyArray2<'py, u16>,
    origin: (usize, usize),
    size: (usize, usize),
    pattern: Pattern,
    black: [u16; 4],
    multipliers: [f32; 4],
    maximum: u32,
    reject_zero: bool,
) -> PyResult<Option<Bound<'py, PyArray3<f32>>>> {
    sensor_half(
        py,
        "float32",
        sensor,
        origin,
        size,
        pattern,
        black,
        multipliers,
        maximum,
        reject_zero,
    )
}

fn cells_ahd<'py, T>(
    py: Python<'py>,
    dtype: &str,
    cells: PyReadonlyArray3<'py, u16>,
    size: (usize, usize),
    pattern: Pattern,
    rgb_cam: Option<Mat3>,
) -> PyResult<Option<Bound<'py, PyArray3<T>>>>
where
    T: numpy::Element + Send,
    [T; 3]: ahd::Sample,
{
    check(size.0, size.1, pattern)?;
    if cells.shape() != [size.0.div_ceil(2), size.1.div_ceil(2), 4] {
        return Err(PyValueError::new_err("cells do not match the size"));
    }
    let cells = cells
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    let out = empty3::<T>(py, [size.0, size.1, 3], dtype)?;
    {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        let n = dst.len();
        super::detach(py, n, move || {
            let (cells, _) = cells.as_chunks::<4>();
            let (dst, _) = dst.as_chunks_mut::<3>();
            ahd::demosaic_cells(cells, size.1, size.0, pattern, rgb_cam.as_ref(), dst);
        });
    }
    Ok(Some(out))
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
    rgb_cam: Option<Mat3>,
) -> PyResult<Option<Bound<'py, PyArray3<u16>>>> {
    cells_ahd(py, "uint16", cells, size, pattern, rgb_cam)
}

fn mosaic_negpy<'py, T>(
    py: Python<'py>,
    dtype: &str,
    mosaic: PyReadonlyArray2<'py, u16>,
    pattern: Pattern,
) -> PyResult<Bound<'py, PyArray3<T>>>
where
    T: numpy::Element + Send,
    [T; 3]: ahd::Sample,
{
    let &[height, width] = mosaic.shape() else {
        return Err(PyValueError::new_err("mosaic needs 2 dimensions"));
    };
    check(height, width, pattern)?;
    let mosaic = mosaic
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    let out = empty3::<T>(py, [height, width, 3], dtype)?;
    {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        let n = dst.len();
        super::detach(py, n, move || {
            let (dst, _) = dst.as_chunks_mut::<3>();
            ahd::demosaic(mosaic, width, pattern, None, dst);
        });
    }
    Ok(out)
}

/// NegPy's demosaic of an HxW uint16 mosaic after black level and white balance, as an HxWx3
/// uint16 array. `pattern` is as in `ahd_from_sensor`.
#[pyfunction]
fn negpy_from_mosaic<'py>(
    py: Python<'py>,
    mosaic: PyReadonlyArray2<'py, u16>,
    pattern: Pattern,
) -> PyResult<Bound<'py, PyArray3<u16>>> {
    mosaic_negpy(py, "uint16", mosaic, pattern)
}

/// `negpy_from_mosaic` as unit float32, decoded from the log code without rounding to uint16.
#[pyfunction]
fn negpy_from_mosaic_f32<'py>(
    py: Python<'py>,
    mosaic: PyReadonlyArray2<'py, u16>,
    pattern: Pattern,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    mosaic_negpy(py, "float32", mosaic, pattern)
}

/// True for the 6x6 X-Trans cell `negpy_xtrans` takes, as colour indices (0 R, 1 G, 2 B).
#[pyfunction]
fn is_xtrans(pattern: markesteijn::Pattern) -> bool {
    markesteijn::is_xtrans(pattern)
}

fn xtrans<'py, T>(
    py: Python<'py>,
    dtype: &str,
    source: markesteijn::Source,
    (height, width): (usize, usize),
    pattern: markesteijn::Pattern,
    rgb_cam: Option<Mat3>,
) -> PyResult<Bound<'py, PyArray3<T>>>
where
    T: numpy::Element + Send,
    [T; 3]: ahd::Sample,
{
    if height.min(width) < markesteijn::MIN_SIDE {
        return Err(PyValueError::new_err("the image is too small"));
    }
    if !markesteijn::is_xtrans(pattern) {
        return Err(PyValueError::new_err("pattern is not an X-Trans cell"));
    }
    let out = empty3::<T>(py, [height, width, 3], dtype)?;
    {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        let n = dst.len();
        super::detach(py, n, move || {
            let (dst, _) = dst.as_chunks_mut::<3>();
            markesteijn::demosaic(source, width, pattern, rgb_cam.as_ref(), dst);
        });
    }
    Ok(out)
}

fn xtrans_linear<'py, T>(
    py: Python<'py>,
    dtype: &str,
    linear: PyReadonlyArray3<'py, u16>,
    pattern: markesteijn::Pattern,
    rgb_cam: Option<Mat3>,
) -> PyResult<Bound<'py, PyArray3<T>>>
where
    T: numpy::Element + Send,
    [T; 3]: ahd::Sample,
{
    let &[height, width, 3] = linear.shape() else {
        return Err(PyValueError::new_err("linear needs 3 channels"));
    };
    let linear = linear
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    let source = markesteijn::Source::Linear(linear.as_chunks::<3>().0);
    xtrans(py, dtype, source, (height, width), pattern, rgb_cam)
}

#[allow(clippy::too_many_arguments)]
fn xtrans_sensor<'py, T>(
    py: Python<'py>,
    dtype: &str,
    sensor: PyReadonlyArray2<'py, u16>,
    origin: (usize, usize),
    size: (usize, usize),
    pattern: markesteijn::Pattern,
    black: [u16; 4],
    multipliers: [f32; 4],
    maximum: u32,
) -> PyResult<Bound<'py, PyArray3<T>>>
where
    T: numpy::Element + Send,
    [T; 3]: ahd::Sample,
{
    let (sensor, window) = visible(&sensor, origin, size)?;
    let source = markesteijn::Source::Sensor {
        sensor,
        window,
        black,
        multipliers,
        maximum,
    };
    xtrans(py, dtype, source, size, pattern, None)
}

/// NegPy's X-Trans demosaic of an HxWx3 uint16 image after black level and white balance, of
/// which each photosite's own channel is read, as an HxWx3 uint16 array. `pattern` is the 6x6
/// cell of colour indices (0 R, 1 G, 2 B) from the first photosite. With LibRaw's camera matrix
/// `rgb_cam` it is LibRaw's 3-pass Markesteijn instead: its reference in the tests.
#[pyfunction]
#[pyo3(signature = (linear, pattern, rgb_cam=None))]
fn negpy_xtrans<'py>(
    py: Python<'py>,
    linear: PyReadonlyArray3<'py, u16>,
    pattern: markesteijn::Pattern,
    rgb_cam: Option<Mat3>,
) -> PyResult<Bound<'py, PyArray3<u16>>> {
    xtrans_linear(py, "uint16", linear, pattern, rgb_cam)
}

/// `negpy_xtrans` as unit float32, decoded from the log code without rounding to uint16.
#[pyfunction]
fn negpy_xtrans_f32<'py>(
    py: Python<'py>,
    linear: PyReadonlyArray3<'py, u16>,
    pattern: markesteijn::Pattern,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    xtrans_linear(py, "float32", linear, pattern, None)
}

/// `negpy_xtrans` from the sensor values: the visible `size` at `origin`, with the levels of
/// `ahd_from_sensor`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn negpy_xtrans_from_sensor<'py>(
    py: Python<'py>,
    sensor: PyReadonlyArray2<'py, u16>,
    origin: (usize, usize),
    size: (usize, usize),
    pattern: markesteijn::Pattern,
    black: [u16; 4],
    multipliers: [f32; 4],
    maximum: u32,
) -> PyResult<Bound<'py, PyArray3<u16>>> {
    xtrans_sensor(
        py,
        "uint16",
        sensor,
        origin,
        size,
        pattern,
        black,
        multipliers,
        maximum,
    )
}

/// `negpy_xtrans_from_sensor` as unit float32, as `negpy_xtrans_f32`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn negpy_xtrans_from_sensor_f32<'py>(
    py: Python<'py>,
    sensor: PyReadonlyArray2<'py, u16>,
    origin: (usize, usize),
    size: (usize, usize),
    pattern: markesteijn::Pattern,
    black: [u16; 4],
    multipliers: [f32; 4],
    maximum: u32,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    xtrans_sensor(
        py,
        "float32",
        sensor,
        origin,
        size,
        pattern,
        black,
        multipliers,
        maximum,
    )
}

/// `ahd_from_cells` scaled directly to unit float32 (`uint16_to_float32` arithmetic).
#[pyfunction]
fn ahd_from_cells_f32<'py>(
    py: Python<'py>,
    cells: PyReadonlyArray3<'py, u16>,
    size: (usize, usize),
    pattern: Pattern,
    rgb_cam: Option<Mat3>,
) -> PyResult<Option<Bound<'py, PyArray3<f32>>>> {
    cells_ahd(py, "float32", cells, size, pattern, rgb_cam)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("AHD_HAS_SIMD", ahd::has_simd())?;
    m.add_function(wrap_pyfunction!(libraw_rgb_cam, m)?)?;
    m.add_function(wrap_pyfunction!(ahd_from_sensor, m)?)?;
    m.add_function(wrap_pyfunction!(ahd_from_sensor_f32, m)?)?;
    m.add_function(wrap_pyfunction!(half_from_sensor, m)?)?;
    m.add_function(wrap_pyfunction!(half_from_sensor_f32, m)?)?;
    m.add_function(wrap_pyfunction!(ahd_from_cells, m)?)?;
    m.add_function(wrap_pyfunction!(ahd_from_cells_f32, m)?)?;
    m.add_function(wrap_pyfunction!(negpy_from_mosaic, m)?)?;
    m.add_function(wrap_pyfunction!(negpy_from_mosaic_f32, m)?)?;
    m.add("XTRANS_MIN_SIDE", markesteijn::MIN_SIDE)?;
    m.add_function(wrap_pyfunction!(is_xtrans, m)?)?;
    m.add_function(wrap_pyfunction!(negpy_xtrans, m)?)?;
    m.add_function(wrap_pyfunction!(negpy_xtrans_from_sensor, m)?)?;
    m.add_function(wrap_pyfunction!(negpy_xtrans_from_sensor_f32, m)?)?;
    m.add_function(wrap_pyfunction!(negpy_xtrans_f32, m)?)
}
