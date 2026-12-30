use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::warp::{self, Border, Image, Interp, Maps};

fn image<'a>(src: &'a PyReadonlyArrayDyn<'_, f32>) -> PyResult<Image<'a>> {
    let (h, w, cn) = match src.shape() {
        [h, w] => (*h, *w, 1),
        [h, w, c] => (*h, *w, *c),
        _ => return Err(PyValueError::new_err("needs an HxW or HxWxC image")),
    };
    if h == 0 || w == 0 || cn == 0 {
        return Err(PyValueError::new_err("needs a non-empty image"));
    }
    let data = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous image"))?;
    Ok(Image {
        data,
        first: 0,
        h,
        w,
        cn,
    })
}

/// A new float32 output of `dh` x `dw` with the source's channel layout, filled by `f`.
fn output<'py>(
    py: Python<'py>,
    src: &PyReadonlyArrayDyn<'py, f32>,
    (dw, dh): (usize, usize),
    f: impl FnOnce(&mut [f32]) + Send,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let mut dims = vec![dh, dw];
    dims.extend_from_slice(&src.shape()[2..]);
    let out = PyArrayDyn::<f32>::zeros(py, dims, false);
    {
        let mut rw = out.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        super::detach(py, dst.len(), || f(dst));
    }
    Ok(out)
}

fn matrix<const N: usize>(m: &PyReadonlyArray2<'_, f64>, rows: usize) -> PyResult<[f64; N]> {
    let a = m.as_array();
    if a.shape() != [rows, 3] {
        return Err(PyValueError::new_err(format!("needs a {rows}x3 matrix")));
    }
    Ok(std::array::from_fn(|i| a[[i / 3, i % 3]]))
}

/// The interpolation ("nearest", "linear", "cubic") and border ("replicate", "constant").
fn mode(interpolation: &str, border: &str, nearest: bool) -> PyResult<(Interp, Border)> {
    let interp = match interpolation {
        "nearest" if nearest => Interp::Nearest,
        "linear" => Interp::Linear,
        "cubic" => Interp::Cubic,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown interpolation {interpolation:?}"
            )));
        }
    };
    let border = match border {
        "replicate" => Border::Replicate,
        "constant" => Border::Constant,
        _ => return Err(PyValueError::new_err(format!("unknown border {border:?}"))),
    };
    Ok((interp, border))
}

/// `cv2.remap(src, map_x, map_y, interpolation, borderMode)` of a float32 image; a constant
/// border reads zero.
#[pyfunction]
#[pyo3(signature = (src, map_x, map_y, interpolation="linear", border="replicate"))]
fn remap<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, f32>,
    map_x: PyReadonlyArray2<'py, f32>,
    map_y: PyReadonlyArray2<'py, f32>,
    interpolation: &str,
    border: &str,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let img = image(&src)?;
    let mode = mode(interpolation, border, true)?;
    if map_x.shape() != map_y.shape() {
        return Err(PyValueError::new_err("the maps differ in size"));
    }
    let (dh, dw) = (map_x.shape()[0], map_x.shape()[1]);
    let not_contiguous = |_| PyValueError::new_err("needs contiguous maps");
    let mx = map_x.as_slice().map_err(not_contiguous)?;
    let my = map_y.as_slice().map_err(not_contiguous)?;
    output(py, &src, (dw, dh), |dst| {
        warp::remap(&img, mode, (mx, my), dw, dst)
    })
}

/// Samples a lens correction a block of rows at a time, in memory kept from block to block.
#[pyclass]
#[derive(Default)]
struct LensSampler {
    /// The uint16 rows a block reads, in float32.
    float: Vec<f32>,
    out: Option<Py<PyArray3<f32>>>,
}

#[pymethods]
impl LensSampler {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// `np.maximum(remap(src, ..., "cubic"), 0)` of an HxWx3 image, uint16 (over 65535) or
    /// float32. `maps` holds one (map_x, map_y) for the three channels, or one for each. The next
    /// call overwrites the array this one returns.
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        src: &Bound<'py, PyAny>,
        maps: Vec<(PyReadonlyArray2<'py, f32>, PyReadonlyArray2<'py, f32>)>,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let not_contiguous = |_| PyValueError::new_err("needs contiguous arrays");
        let Some((first, _)) = maps.first() else {
            return Err(PyValueError::new_err("needs a map"));
        };
        let (dh, dw) = (first.shape()[0], first.shape()[1]);
        let mut planes = Vec::with_capacity(maps.len());
        for (mx, my) in &maps {
            if mx.shape() != [dh, dw] || my.shape() != [dh, dw] {
                return Err(PyValueError::new_err("the maps differ in size"));
            }
            planes.push((
                mx.as_slice().map_err(not_contiguous)?,
                my.as_slice().map_err(not_contiguous)?,
            ));
        }
        let maps = match planes[..] {
            [one] => Maps::One(one),
            [r, g, b] => Maps::Each([r, g, b]),
            _ => return Err(PyValueError::new_err("needs one map or three")),
        };
        let dims = |shape: &[usize]| match *shape {
            [h, w, 3] if h > 0 && w > 0 => Ok((h, w)),
            _ => Err(PyValueError::new_err("needs an HxWx3 image")),
        };
        let fresh = || PyArray3::<f32>::zeros(py, [dh, dw, 3], false);
        if dh == 0 || dw == 0 {
            return Ok(fresh());
        }
        let float_src = src.extract::<PyReadonlyArray3<f32>>();
        // An array that is this call's source cannot be written.
        let out = match self.out.take().map(|out| out.into_bound(py)) {
            Some(out) if out.shape() == [dh, dw, 3] && out.try_readwrite().is_ok() => out,
            _ => fresh(),
        };
        {
            let mut rw = out.try_readwrite()?;
            let dst = rw.as_slice_mut()?;
            if let Ok(src) = float_src {
                let (h, w) = dims(src.shape())?;
                let img = Image {
                    data: src.as_slice().map_err(not_contiguous)?,
                    first: 0,
                    h,
                    w,
                    cn: 3,
                };
                super::detach(py, dst.len(), || warp::remap_lens(&img, &maps, dw, dst));
            } else {
                let src = src.extract::<PyReadonlyArray3<u16>>()?;
                let (h, w) = dims(src.shape())?;
                let data = src.as_slice().map_err(not_contiguous)?;
                let float = &mut self.float;
                super::detach(py, dst.len(), || {
                    let my: Vec<&[f32]> = planes.iter().map(|m| m.1).collect();
                    let rows = warp::cubic_rows(&my, h);
                    let data = &data[rows.start * w * 3..rows.end * w * 3];
                    if float.len() < data.len() {
                        float.resize(data.len(), 0.0);
                    }
                    let float = &mut float[..data.len()];
                    crate::convert::uint16_to_float32(data, float);
                    let img = Image {
                        data: float,
                        first: rows.start,
                        h,
                        w,
                        cn: 3,
                    };
                    warp::remap_lens(&img, &maps, dw, dst);
                });
            }
        }
        self.out = Some(out.clone().unbind());
        Ok(out)
    }
}

/// A bilinear warp with replicated edges to the image's own size, or to `shrink_to` (w, h) by `resize_area`.
fn warp_or_shrink<'py>(
    py: Python<'py>,
    src: &PyReadonlyArrayDyn<'py, f32>,
    shrink_to: Option<(usize, usize)>,
    coords: impl warp::Coords + Send,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let img = image(src)?;
    let size = (img.w, img.h);
    let Some((dw, dh)) = shrink_to else {
        return output(py, src, size, |dst| {
            warp::warp_linear(&img, size.0, dst, coords)
        });
    };
    let out = super::detach(py, img.data.len(), || {
        warp::warp_area(&img, size, (dw, dh), coords)
    })
    .ok_or_else(|| PyValueError::new_err("cannot shrink to this size"))?;
    let mut dims = vec![dh, dw];
    dims.extend_from_slice(&src.shape()[2..]);
    let arr = numpy::ndarray::ArrayD::from_shape_vec(dims, out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// `apply_radial_distortion` of a float32 image: the remap with the scale-to-fill `s`, the
/// center and 1 / halfdiag^2, each rounded to float32.
#[pyfunction]
#[pyo3(signature = (src, center, s, k1, inv_hd2, shrink_to=None))]
fn remap_radial<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, f32>,
    center: (f32, f32),
    s: f32,
    k1: f32,
    inv_hd2: f32,
    shrink_to: Option<(usize, usize)>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let coords = warp::radial_rows(center, s, k1, inv_hd2);
    warp_or_shrink(py, &src, shrink_to, coords)
}

/// The part `rect` (x1, y1, x2, y2) of the frame that a bicubic resample straightens in one step, with
/// replicated edges, held to the range of the pixels around each point. `plane` maps an output pixel index to
/// homogeneous pixels from the center; there the lens moves d to d (gain + bow |d|^2), and `turn` is Fine
/// Rotation's cosine and sine. `out`, a contiguous array of the part's shape, is filled and returned: a new one
/// costs as much as the resample.
#[pyfunction]
#[pyo3(signature = (src, plane, lens, turn, rect, out=None))]
fn straighten<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, f32>,
    plane: PyReadonlyArray2<'py, f64>,
    lens: (f64, f64),
    turn: (f64, f64),
    rect: (usize, usize, usize, usize),
    out: Option<Bound<'py, PyArrayDyn<f32>>>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let img = image(&src)?;
    let (x1, y1, x2, y2) = rect;
    if img.cn > 4 || x2 <= x1 || y2 <= y1 {
        return Err(PyValueError::new_err(
            "needs up to four channels and a part with pixels",
        ));
    }
    let map = warp::Straighten {
        plane: matrix::<9>(&plane, 3)?,
        gain: lens.0,
        bow: lens.1,
        cos: turn.0,
        sin: turn.1,
    };
    let size = (x2 - x1, y2 - y1);
    let Some(out) = out else {
        return output(py, &src, size, |dst| {
            warp::straighten(&img, &map, (x1, y1), size.0, dst)
        });
    };
    let mut dims = vec![size.1, size.0];
    dims.extend_from_slice(&src.shape()[2..]);
    if out.shape() != dims {
        return Err(PyValueError::new_err("out differs from the part in shape"));
    }
    {
        let mut rw = out.try_readwrite()?;
        let dst = rw
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("needs a contiguous out"))?;
        super::detach(py, dst.len(), || {
            warp::straighten(&img, &map, (x1, y1), size.0, dst)
        });
    }
    Ok(out)
}

/// `cv2.warpAffine(src, m, dsize, interpolation, borderMode)` of a float32 image, bilinear or
/// bicubic; a constant border reads zero.
#[pyfunction]
#[pyo3(signature = (src, m, dsize, inverse_map=false, interpolation="linear", border="replicate"))]
fn warp_affine<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, f32>,
    m: PyReadonlyArray2<'py, f64>,
    dsize: (usize, usize),
    inverse_map: bool,
    interpolation: &str,
    border: &str,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let img = image(&src)?;
    let mode = mode(interpolation, border, false)?;
    let m = matrix::<6>(&m, 2)?;
    output(py, &src, dsize, |dst| {
        warp::warp_affine(&img, mode, m, inverse_map, dsize.0, dst)
    })
}

/// `resize_area` to `dsize` of the bilinear `warp_affine` or, for a 3x3 `m`, `warp_perspective` to the image's
/// own size with replicated edges, without the warped frame in memory.
#[pyfunction]
fn warp_area<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, f32>,
    m: PyReadonlyArray2<'py, f64>,
    dsize: (usize, usize),
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let img = image(&src)?;
    if m.shape()[0] == 2 {
        let coords = warp::affine_rows(matrix::<6>(&m, 2)?, false, img.w);
        return warp_or_shrink(py, &src, Some(dsize), coords);
    }
    let coords = warp::perspective_rows(matrix::<9>(&m, 3)?, false, (img.w, img.h));
    warp_or_shrink(py, &src, Some(dsize), coords)
}

/// `warp_affine` of a part after its radial lens straightening, in one resample: `m` maps the
/// straightened part to the output, and k1 is normalized to the part's half-diagonal.
#[pyfunction]
#[pyo3(signature = (src, m, dsize, k1, interpolation="cubic", border="constant"))]
fn warp_affine_radial<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, f32>,
    m: PyReadonlyArray2<'py, f64>,
    dsize: (usize, usize),
    k1: f64,
    interpolation: &str,
    border: &str,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let img = image(&src)?;
    let mode = mode(interpolation, border, false)?;
    let m = matrix::<6>(&m, 2)?;
    let lens = warp::Radial::for_size(img.w, img.h, k1);
    output(py, &src, dsize, |dst| {
        warp::warp_affine_radial(&img, mode, m, lens, dsize.0, dst)
    })
}

/// `cv2.warpPerspective(src, m, dsize, interpolation, borderMode)` of a float32 image, bilinear
/// or bicubic; a constant border reads zero.
#[pyfunction]
#[pyo3(signature = (src, m, dsize, inverse_map=false, interpolation="linear", border="replicate"))]
fn warp_perspective<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, f32>,
    m: PyReadonlyArray2<'py, f64>,
    dsize: (usize, usize),
    inverse_map: bool,
    interpolation: &str,
    border: &str,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let img = image(&src)?;
    let mode = mode(interpolation, border, false)?;
    let m = matrix::<9>(&m, 3)?;
    output(py, &src, dsize, |dst| {
        warp::warp_perspective(&img, mode, m, inverse_map, dsize, dst)
    })
}

/// `cv2.getRotationMatrix2D(center, angle, scale)` as a 2x3 float64 array.
#[pyfunction]
fn rotation_matrix<'py>(
    py: Python<'py>,
    center: (f32, f32),
    angle: f64,
    scale: f64,
) -> Bound<'py, PyArray2<f64>> {
    let m = warp::rotation_matrix(center, angle, scale);
    PyArray2::from_vec2(py, &[m[..3].to_vec(), m[3..].to_vec()]).expect("two rows of three")
}

/// `create_uv_grid`'s fine-rotated (h, w, 2) float32 grid from the 2x3 inverse rotation `m`.
#[pyfunction]
fn affine_uv_grid<'py>(
    py: Python<'py>,
    h: usize,
    w: usize,
    m: PyReadonlyArray2<'py, f64>,
    o: [f64; 2],
    du: [f64; 2],
    dv: [f64; 2],
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let m = matrix::<6>(&m, 2)?;
    let out = PyArrayDyn::<f32>::zeros(py, vec![h, w, 2], false);
    {
        let mut rw = out.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        super::detach(py, dst.len(), || warp::affine_uv_grid(m, o, du, dv, w, dst));
    }
    Ok(out)
}

/// `cv2.getPerspectiveTransform(src, dst)` for two 4x2 float32 point arrays, as 3x3 float64.
#[pyfunction]
fn perspective_transform<'py>(
    py: Python<'py>,
    src: PyReadonlyArray2<'py, f32>,
    dst: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let quad = |p: &PyReadonlyArray2<'_, f32>| -> PyResult<[[f32; 2]; 4]> {
        let a = p.as_array();
        if a.shape() != [4, 2] {
            return Err(PyValueError::new_err("needs 4x2 points"));
        }
        Ok(std::array::from_fn(|i| [a[[i, 0]], a[[i, 1]]]))
    };
    let m = warp::perspective_transform(&quad(&src)?, &quad(&dst)?)
        .ok_or_else(|| PyValueError::new_err("the points do not define a perspective transform"))?;
    Ok(
        PyArray2::from_vec2(py, &[m[..3].to_vec(), m[3..6].to_vec(), m[6..].to_vec()])
            .expect("3x3"),
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rotation_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(affine_uv_grid, m)?)?;
    m.add_function(wrap_pyfunction!(perspective_transform, m)?)?;
    m.add_class::<LensSampler>()?;
    m.add_function(wrap_pyfunction!(remap, m)?)?;
    m.add_function(wrap_pyfunction!(remap_radial, m)?)?;
    m.add_function(wrap_pyfunction!(straighten, m)?)?;
    m.add_function(wrap_pyfunction!(warp_area, m)?)?;
    m.add_function(wrap_pyfunction!(warp_affine, m)?)?;
    m.add_function(wrap_pyfunction!(warp_affine_radial, m)?)?;
    m.add_function(wrap_pyfunction!(warp_perspective, m)?)
}
