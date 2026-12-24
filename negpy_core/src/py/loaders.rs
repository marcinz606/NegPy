use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::loaders;

/// `normalize_linear` of a float32 image whose last axis holds the channels.
#[pyfunction]
fn normalize_linear<'py>(
    py: Python<'py>,
    lin: PyReadonlyArrayDyn<'py, f32>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let shape = lin.shape().to_vec();
    let c = match shape.last() {
        Some(&c) if c > 0 && shape.len() >= 2 => c,
        _ => {
            return Err(PyValueError::new_err(
                "normalize_linear needs an ...xC array",
            ));
        }
    };
    let data = lin
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    let out = PyArrayDyn::<f32>::zeros(py, shape, false);
    {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        super::detach(py, dst.len(), || loaders::normalize_linear(data, c, dst));
    }
    Ok(out)
}

type RgbIr<'py> = (Bound<'py, PyArray3<f32>>, Bound<'py, PyArray2<f32>>);

fn split<'py, T: numpy::Element + Copy + Into<f32> + Sync>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, T>,
    scale: f32,
) -> PyResult<RgbIr<'py>> {
    let [h, w, 4] = img.shape()[..] else {
        return Err(PyValueError::new_err("split_rgb_ir needs an HxWx4 array"));
    };
    let src = img
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    let rgb = PyArray3::<f32>::zeros(py, [h, w, 3], false);
    let ir = PyArray2::<f32>::zeros(py, [h, w], false);
    {
        let (mut r, mut i) = (rgb.readwrite(), ir.readwrite());
        let (r, i) = (r.as_slice_mut()?, i.as_slice_mut()?);
        super::detach(py, src.len(), || loaders::split_rgb_ir(src, scale, r, i));
    }
    Ok((rgb, ir))
}

/// The RGB pixels and the fourth-channel plane of an HxWx4 uint8, uint16 or float32 image,
/// scaled to 0..1 by the integer type's maximum and clipped.
#[pyfunction]
fn split_rgb_ir<'py>(py: Python<'py>, img: &Bound<'py, PyAny>) -> PyResult<RgbIr<'py>> {
    if let Ok(a) = img.extract::<PyReadonlyArrayDyn<u16>>() {
        return split(py, a, (1.0f64 / 65535.0) as f32);
    }
    if let Ok(a) = img.extract::<PyReadonlyArrayDyn<u8>>() {
        return split(py, a, (1.0f64 / 255.0) as f32);
    }
    split(py, img.extract::<PyReadonlyArrayDyn<f32>>()?, 1.0)
}

fn levels<'py, T: numpy::Element + Copy + Into<f64> + Sync>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, T>,
    black: [f64; 3],
    denom: [f64; 3],
    lut: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let [h, w, 3] = img.shape()[..] else {
        return Err(PyValueError::new_err("levels_to_unit needs an HxWx3 array"));
    };
    if lut.as_ref().is_some_and(|t| t.is_empty()) {
        return Err(PyValueError::new_err("needs a non-empty table"));
    }
    let src = img
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    let out = PyArray3::<f32>::zeros(py, [h, w, 3], false);
    {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        super::detach(py, dst.len(), || {
            loaders::levels_to_unit(src, lut.as_deref(), black, denom, dst)
        });
    }
    Ok(out)
}

/// `np.clip((lut[v] - black) / denom, 0, 1)` in float64 of an HxWx3 uint8, uint16, float32
/// or float64 image, as float32; `denom` is per channel and nonzero.
#[pyfunction]
#[pyo3(signature = (img, black, denom, lut=None))]
fn levels_to_unit<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    black: [f64; 3],
    denom: [f64; 3],
    lut: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    if let Ok(a) = img.extract::<PyReadonlyArrayDyn<u16>>() {
        return levels(py, a, black, denom, lut);
    }
    if let Ok(a) = img.extract::<PyReadonlyArrayDyn<u8>>() {
        return levels(py, a, black, denom, lut);
    }
    if let Ok(a) = img.extract::<PyReadonlyArrayDyn<f32>>() {
        return levels(py, a, black, denom, lut);
    }
    levels(
        py,
        img.extract::<PyReadonlyArrayDyn<f64>>()?,
        black,
        denom,
        lut,
    )
}

fn tile<'py, T: numpy::Element + Copy + Into<f64> + Sync>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, T>,
    black: [f32; 3],
    denom: [f32; 3],
    lut: Option<PyReadonlyArray1<'py, f32>>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let [h, w, cn] = img.shape()[..] else {
        return Err(PyValueError::new_err("tile_levels needs an HxWxC array"));
    };
    if cn < 3 {
        return Err(PyValueError::new_err("needs three channels"));
    }
    let not_contiguous = |_| PyValueError::new_err("needs contiguous arrays");
    let src = img.as_slice().map_err(not_contiguous)?;
    let lut = lut
        .as_ref()
        .map(|t| t.as_slice())
        .transpose()
        .map_err(not_contiguous)?;
    if lut.is_some_and(|t| t.is_empty()) {
        return Err(PyValueError::new_err("needs a non-empty table"));
    }
    let out = PyArray3::<f32>::zeros(py, [h, w, 3], false);
    {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        super::detach(py, dst.len(), || {
            loaders::tile_levels(src, cn, lut, black, denom, dst)
        });
    }
    Ok(out)
}

/// `np.clip((lut[v] - black) / denom, 0, 1)` in float32 of the first three channels of an
/// HxWxC uint8, uint16 or uint32 tile; `denom` is per channel and nonzero.
#[pyfunction]
#[pyo3(signature = (img, black, denom, lut=None))]
fn tile_levels<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    black: [f32; 3],
    denom: [f32; 3],
    lut: Option<PyReadonlyArray1<'py, f32>>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    if let Ok(a) = img.extract::<PyReadonlyArrayDyn<u16>>() {
        return tile(py, a, black, denom, lut);
    }
    if let Ok(a) = img.extract::<PyReadonlyArrayDyn<u8>>() {
        return tile(py, a, black, denom, lut);
    }
    tile(
        py,
        img.extract::<PyReadonlyArrayDyn<u32>>()?,
        black,
        denom,
        lut,
    )
}

fn curve_rows<'a>(curves: &'a PyReadonlyArray2<'_, f32>) -> PyResult<(&'a [f32], usize)> {
    let [3, n] = curves.shape()[..] else {
        return Err(PyValueError::new_err("needs 3 x N curves"));
    };
    let rows = curves
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs contiguous curves"))?;
    Ok((rows, n))
}

fn decode_int<'py, T: numpy::Element + Copy + Into<usize> + Sync>(
    py: Python<'py>,
    img: PyReadonlyArrayDyn<'py, T>,
    curves: &PyReadonlyArray2<'py, f32>,
    top: usize,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let (rows, n) = curve_rows(curves)?;
    let [h, w, c] = img.shape()[..] else {
        return Err(PyValueError::new_err("decode_curves needs an HxWxC array"));
    };
    if c < 3 || n <= top {
        return Err(PyValueError::new_err(
            "needs 3 channels and a curve entry per sample value",
        ));
    }
    let src = img
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    let out = PyArray3::<f32>::zeros(py, [h, w, 3], false);
    {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        super::detach(py, dst.len(), || {
            loaders::decode_curves_int(src, c, rows, n, dst)
        });
    }
    Ok(out)
}

/// The first three channels of an HxWxC image through three tone curves (3 x N float32):
/// a lookup for uint8 or uint16 samples, `np.interp` over `grid` for float32 ones.
#[pyfunction]
#[pyo3(signature = (img, curves, grid=None))]
fn decode_curves<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    curves: PyReadonlyArray2<'py, f32>,
    grid: Option<PyReadonlyArray1<'py, f32>>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    if let Ok(a) = img.extract::<PyReadonlyArrayDyn<u16>>() {
        return decode_int(py, a, &curves, u16::MAX as usize);
    }
    if let Ok(a) = img.extract::<PyReadonlyArrayDyn<u8>>() {
        return decode_int(py, a, &curves, u8::MAX as usize);
    }
    let img = img.extract::<PyReadonlyArrayDyn<f32>>()?;
    let (rows, n) = curve_rows(&curves)?;
    let grid = grid.ok_or_else(|| PyValueError::new_err("float samples need a grid"))?;
    let grid = grid
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous grid"))?;
    let [h, w, c] = img.shape()[..] else {
        return Err(PyValueError::new_err("decode_curves needs an HxWxC array"));
    };
    if c < 3 || n < 2 || grid.len() != n {
        return Err(PyValueError::new_err(
            "needs 3 channels and a grid of the curves' length",
        ));
    }
    let src = img
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    let out = PyArray3::<f32>::zeros(py, [h, w, 3], false);
    {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        super::detach(py, dst.len(), || {
            loaders::decode_curves_f32(src, c, grid, rows, dst)
        });
    }
    Ok(out)
}

/// `_into_gamut` of an (..., 3) float32 image that is not all in 0..1, given its luminance
/// `y = rgb @ w` (one float32 per pixel).
#[pyfunction]
fn into_gamut<'py>(
    py: Python<'py>,
    rgb: PyReadonlyArrayDyn<'py, f32>,
    y: PyReadonlyArrayDyn<'py, f32>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let (src, y) = match (rgb.as_slice(), y.as_slice()) {
        (Ok(s), Ok(y)) => (s, y),
        _ => return Err(PyValueError::new_err("needs contiguous arrays")),
    };
    if rgb.shape().last() != Some(&3) || y.len() * 3 != src.len() {
        return Err(PyValueError::new_err(
            "needs an (..., 3) image and a luminance per pixel",
        ));
    }
    let out = PyArrayDyn::<f32>::zeros(py, rgb.shape(), false);
    {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        super::detach(py, dst.len(), || loaders::into_gamut(src, y, dst));
    }
    Ok(out)
}

/// An SGI LogLuv32 RLE strip of `npixels` pixels in scanlines of `width` as uint32 pixels.
#[pyfunction]
fn decode_sgilog32<'py>(
    py: Python<'py>,
    strip: &[u8],
    npixels: usize,
    width: usize,
) -> PyResult<Bound<'py, PyArray1<u32>>> {
    if width == 0 {
        return Err(PyValueError::new_err("needs a scanline width above 0"));
    }
    let out = PyArray1::<u32>::zeros(py, npixels, false);
    {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        super::detach(py, npixels, || loaders::decode_sgilog32(strip, width, dst));
    }
    Ok(out)
}

/// LogLuv uint32 pixels (any shape) to linear RGB float32 (..., 3) through per-code tables and
/// a 3x3 matrix; see `loaders::logluv_to_rgb`.
#[pyfunction]
fn logluv_to_rgb<'py>(
    py: Python<'py>,
    packed: PyReadonlyArrayDyn<'py, u32>,
    y: PyReadonlyArray1<'py, f64>,
    shift: u32,
    x: PyReadonlyArray1<'py, f64>,
    z: PyReadonlyArray1<'py, f64>,
    m: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let (Ok(src), Ok(y), Ok(x), Ok(z), Ok(m)) = (
        packed.as_slice(),
        y.as_slice(),
        x.as_slice(),
        z.as_slice(),
        m.as_slice(),
    ) else {
        return Err(PyValueError::new_err("needs contiguous arrays"));
    };
    let Ok(m) = <[f64; 9]>::try_from(m) else {
        return Err(PyValueError::new_err("needs a 3x3 matrix"));
    };
    if !y.len().is_power_of_two() || !x.len().is_power_of_two() || x.len() != z.len() || shift > 31
    {
        return Err(PyValueError::new_err(
            "needs power-of-two tables and a shift below 32",
        ));
    }
    let mut shape = packed.shape().to_vec();
    shape.push(3);
    let out = PyArrayDyn::<f32>::zeros(py, shape, false);
    {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        super::detach(py, dst.len(), || {
            loaders::logluv_to_rgb(src, y, shift, x, z, m, dst)
        });
    }
    Ok(out)
}

/// `xtrans_third` of an HxW uint16 mosaic whose first photosite is at (0, 0) of the 6x6 uint8
/// `pattern`: an (H // 3)x(W // 3)x3 uint16 image.
#[pyfunction]
fn xtrans_third<'py>(
    py: Python<'py>,
    mosaic: PyReadonlyArray2<'py, u16>,
    pattern: PyReadonlyArray2<'py, u8>,
    black: [f32; 3],
    ceiling: [f32; 3],
    scale: [f32; 3],
) -> PyResult<Bound<'py, PyArray3<u16>>> {
    let [h, w] = mosaic.shape()[..] else {
        unreachable!()
    };
    if h < 3 || w < 3 {
        return Err(PyValueError::new_err("xtrans_third needs a 3x3 block"));
    }
    if pattern.shape() != [6, 6] {
        return Err(PyValueError::new_err("the X-Trans pattern is 6x6"));
    }
    let cfa: [[u8; 6]; 6] =
        std::array::from_fn(|y| std::array::from_fn(|x| *pattern.get([y, x]).unwrap_or(&3)));
    let whole = |top: usize, left: usize| {
        (0..3u8).all(|k| (0..9).any(|i| cfa[top + i / 3][left + i % 3] == k))
    };
    if cfa.iter().flatten().any(|&k| k > 2)
        || ![(0, 0), (0, 3), (3, 0), (3, 3)]
            .iter()
            .all(|&(y, x)| whole(y, x))
    {
        return Err(PyValueError::new_err(
            "each 3x3 block of the pattern needs red, green and blue",
        ));
    }
    if ceiling.iter().any(|c| c.is_nan() || *c < 0.0) {
        return Err(PyValueError::new_err("a ceiling is below zero"));
    }
    let src = mosaic
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    let levels = loaders::BinLevels {
        black,
        ceiling,
        scale,
    };
    let out = PyArray3::<u16>::zeros(py, [h / 3, w / 3, 3], false);
    {
        let mut rw = out.readwrite();
        let dst = rw.as_slice_mut()?;
        super::detach(py, src.len(), || {
            loaders::xtrans_third(src, w, &cfa, levels, dst)
        });
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(xtrans_third, m)?)?;
    m.add_function(wrap_pyfunction!(split_rgb_ir, m)?)?;
    m.add_function(wrap_pyfunction!(levels_to_unit, m)?)?;
    m.add_function(wrap_pyfunction!(tile_levels, m)?)?;
    m.add_function(wrap_pyfunction!(decode_curves, m)?)?;
    m.add_function(wrap_pyfunction!(into_gamut, m)?)?;
    m.add_function(wrap_pyfunction!(decode_sgilog32, m)?)?;
    m.add_function(wrap_pyfunction!(logluv_to_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_linear, m)?)
}
