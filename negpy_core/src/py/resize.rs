use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::resize;

/// `cv2.resize(src, dsize, interpolation=cv2.INTER_AREA)` of a contiguous float32 image.
#[pyfunction]
fn resize_area<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, f32>,
    dsize: (usize, usize),
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let shape = src.shape().to_vec();
    let (h, w, cn) = match shape.as_slice() {
        [h, w] => (*h, *w, 1),
        [h, w, c] => (*h, *w, *c),
        _ => {
            return Err(PyValueError::new_err(
                "resize_area needs a 2-D or 3-D array",
            ));
        }
    };
    let data = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("resize_area needs a contiguous array"))?;
    let (dw, dh) = dsize;
    let out = super::detach(py, data.len(), || {
        resize::resize_area(data, h, w, cn, dh, dw)
    })
    .ok_or_else(|| {
        PyValueError::new_err("resize_area does not cover a 2x2 two-channel downscale")
    })?;
    let dims: Vec<usize> = if shape.len() == 2 {
        vec![dh, dw]
    } else {
        vec![dh, dw, cn]
    };
    let arr = numpy::ndarray::ArrayD::from_shape_vec(dims, out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// `cv2.resize(src, dsize, interpolation=cv2.INTER_LINEAR)` of a contiguous float32 image, as
/// OpenCV computes it without IPP.
#[pyfunction]
fn resize_linear<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, f32>,
    dsize: (usize, usize),
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let shape = src.shape().to_vec();
    let (h, w, cn) = match shape.as_slice() {
        [h, w] => (*h, *w, 1),
        [h, w, c] => (*h, *w, *c),
        _ => {
            return Err(PyValueError::new_err(
                "resize_linear needs a 2-D or 3-D array",
            ));
        }
    };
    let data = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("resize_linear needs a contiguous array"))?;
    let (dw, dh) = dsize;
    let mut dims = vec![dh, dw];
    dims.extend_from_slice(&shape[2..]);
    // NumPy's allocator asks for huge pages, so the output faults in far fewer pages.
    let out = PyArrayDyn::<f32>::zeros(py, dims, false);
    {
        let mut rw = out.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        super::detach(py, dst.len(), || {
            resize::resize_linear(data, (h, w, cn), (dh, dw), false, dst)
        })
        .ok_or_else(|| {
            PyValueError::new_err(
                "resize_linear needs a non-empty size and covers no 2x2 two-channel halving",
            )
        })?;
    }
    Ok(out)
}

/// `img *= resize_linear(gain, img's size)` in place, for contiguous float32 HxWxC arrays of
/// the same channel count.
#[pyfunction]
fn multiply_resized(
    py: Python<'_>,
    mut img: numpy::PyReadwriteArrayDyn<'_, f32>,
    gain: PyReadonlyArrayDyn<'_, f32>,
) -> PyResult<()> {
    let dims = |shape: &[usize]| match shape {
        [h, w] => Ok((*h, *w, 1)),
        [h, w, c] => Ok((*h, *w, *c)),
        _ => Err(PyValueError::new_err(
            "multiply_resized needs 2-D or 3-D arrays",
        )),
    };
    let (h, w, cn) = dims(img.shape())?;
    let (gh, gw, gc) = dims(gain.shape())?;
    if gc != cn {
        return Err(PyValueError::new_err(
            "multiply_resized needs equal channel counts",
        ));
    }
    let g = gain
        .as_slice()
        .map_err(|_| PyValueError::new_err("multiply_resized needs contiguous arrays"))?;
    let data = img
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("multiply_resized needs contiguous arrays"))?;
    let n = data.len();
    super::detach(py, n, || {
        resize::multiply_resized(data, (h, w, cn), g, (gh, gw))
    })
    .ok_or_else(|| PyValueError::new_err("multiply_resized needs non-empty arrays"))
}

/// `cv2.resize(src, dsize, interpolation=cv2.INTER_NEAREST)` of a contiguous uint8 image.
#[pyfunction]
fn resize_nearest<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, u8>,
    dsize: (usize, usize),
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let shape = src.shape().to_vec();
    let (h, w, cn) = match shape.as_slice() {
        [h, w] => (*h, *w, 1),
        [h, w, c] => (*h, *w, *c),
        _ => {
            return Err(PyValueError::new_err(
                "resize_nearest needs a 2-D or 3-D array",
            ));
        }
    };
    let (dw, dh) = dsize;
    if h == 0 || w == 0 || cn == 0 || dh == 0 || dw == 0 {
        return Err(PyValueError::new_err(
            "resize_nearest needs a non-empty size",
        ));
    }
    let data = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("resize_nearest needs a contiguous array"))?;
    let mut dims = vec![dh, dw];
    dims.extend_from_slice(&shape[2..]);
    let out = PyArrayDyn::<u8>::zeros(py, dims, false);
    {
        let mut rw = out.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        super::detach(py, dst.len(), || {
            resize::resize_nearest(data, (h, w, cn), (dh, dw), dst)
        });
    }
    Ok(out)
}

/// `expand_mask_plane(plane, (h, w), roi)` times `scale` for a float32 plane and a clamped,
/// non-empty roi (y1, y2, x1, x2).
#[pyfunction]
fn expand_plane<'py>(
    py: Python<'py>,
    plane: PyReadonlyArrayDyn<'py, f32>,
    out_shape: (usize, usize),
    roi: (usize, usize, usize, usize),
    scale: f32,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let [ph, pw] = plane.shape()[..] else {
        return Err(PyValueError::new_err("expand_plane needs a 2-D plane"));
    };
    let src = plane
        .as_slice()
        .map_err(|_| PyValueError::new_err("expand_plane needs a contiguous plane"))?;
    let (h, w) = out_shape;
    let out = PyArrayDyn::<f32>::zeros(py, vec![h, w], false);
    {
        let mut rw = out.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        super::detach(py, dst.len(), || {
            resize::expand_plane(src, (ph, pw), (h, w), roi, scale, dst)
        })
        .ok_or_else(|| {
            PyValueError::new_err("expand_plane needs a non-empty roi inside the output")
        })?;
    }
    Ok(out)
}

/// `cv2.resize(src, dsize, interpolation=cv2.INTER_CUBIC)` (`lanczos=False`) or
/// `cv2.INTER_LANCZOS4` of a contiguous float32 image.
#[pyfunction]
#[pyo3(signature = (src, dsize, lanczos=false))]
fn resize_kernel<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, f32>,
    dsize: (usize, usize),
    lanczos: bool,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let shape = src.shape().to_vec();
    let (h, w, cn) = match shape.as_slice() {
        [h, w] => (*h, *w, 1),
        [h, w, c] => (*h, *w, *c),
        _ => {
            return Err(PyValueError::new_err(
                "resize_kernel needs a 2-D or 3-D array",
            ));
        }
    };
    let data = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("resize_kernel needs a contiguous array"))?;
    let (dw, dh) = dsize;
    let mut dims = vec![dh, dw];
    dims.extend_from_slice(&shape[2..]);
    let kernel = if lanczos {
        resize::Kernel::Lanczos4
    } else {
        resize::Kernel::Cubic
    };
    let out = PyArrayDyn::<f32>::zeros(py, dims, false);
    {
        let mut rw = out.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        super::detach(py, dst.len(), || {
            resize::resize_kernel(data, (h, w, cn), (dh, dw), kernel, dst)
        })
        .ok_or_else(|| PyValueError::new_err("resize_kernel needs a non-empty image and size"))?;
    }
    Ok(out)
}

/// `cv2.resize(src, dsize, interpolation=...)` of a contiguous uint8 image: `cubic` False is
/// INTER_AREA, True INTER_CUBIC as OpenCV computes it without IPP.
#[pyfunction]
#[pyo3(signature = (src, dsize, cubic=false))]
fn resize_u8<'py>(
    py: Python<'py>,
    src: PyReadonlyArrayDyn<'py, u8>,
    dsize: (usize, usize),
    cubic: bool,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let shape = src.shape().to_vec();
    let (h, w, cn) = match shape.as_slice() {
        [h, w] => (*h, *w, 1),
        [h, w, c] => (*h, *w, *c),
        _ => return Err(PyValueError::new_err("resize_u8 needs a 2-D or 3-D array")),
    };
    let data = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("resize_u8 needs a contiguous array"))?;
    let (dw, dh) = dsize;
    let mut dims = vec![dh, dw];
    dims.extend_from_slice(&shape[2..]);
    let out = PyArrayDyn::<u8>::zeros(py, dims, false);
    {
        let mut rw = out.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        super::detach(py, dst.len(), || {
            if cubic {
                resize::resize_cubic_u8(data, (h, w, cn), (dh, dw), dst)
            } else {
                resize::resize_area_u8(data, (h, w, cn), (dh, dw), dst)
            }
        })
        .ok_or_else(|| PyValueError::new_err("resize_u8 needs a non-empty image and size"))?;
    }
    Ok(out)
}

type RowResize<T> = fn(&[T], (usize, usize, usize), usize, &mut [T]) -> Option<()>;

/// `cv2.resize(src, (w, dh), interpolation=cv2.INTER_LINEAR)` of a contiguous uint8 or uint16
/// image whose width stays, as OpenCV computes it without IPP.
#[pyfunction]
fn resize_rows_linear<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    dh: usize,
) -> PyResult<Bound<'py, PyAny>> {
    fn run<'py, T: numpy::Element + Copy + Send + Sync + Default>(
        py: Python<'py>,
        src: &Bound<'py, PyAny>,
        dh: usize,
        f: RowResize<T>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let a: PyReadonlyArrayDyn<'py, T> = src.extract()?;
        let shape = a.shape().to_vec();
        let (h, w, cn) = match shape.as_slice() {
            [h, w] => (*h, *w, 1),
            [h, w, c] => (*h, *w, *c),
            _ => {
                return Err(PyValueError::new_err(
                    "resize_rows_linear needs a 2-D or 3-D array",
                ));
            }
        };
        let data = a
            .as_slice()
            .map_err(|_| PyValueError::new_err("resize_rows_linear needs a contiguous array"))?;
        let mut dims = shape.clone();
        dims[0] = dh;
        let out = PyArrayDyn::<T>::zeros(py, dims, false);
        {
            let mut rw = out.readwrite();
            let dst = rw
                .as_slice_mut()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            super::detach(py, dst.len(), || f(data, (h, w, cn), dh, dst)).ok_or_else(|| {
                PyValueError::new_err("resize_rows_linear needs a non-empty image and size")
            })?;
        }
        Ok(out.into_any())
    }
    if src.extract::<PyReadonlyArrayDyn<u8>>().is_ok() {
        run::<u8>(py, src, dh, resize::resize_rows_linear_u8)
    } else if src.extract::<PyReadonlyArrayDyn<u16>>().is_ok() {
        run::<u16>(py, src, dh, resize::resize_rows_linear_u16)
    } else {
        Err(pyo3::exceptions::PyTypeError::new_err(
            "resize_rows_linear needs uint8 or uint16",
        ))
    }
}

/// `area_rows_into(src, dst, top, source_top, scale_y, full_h)`: the vertical INTER_AREA rows
/// `top..top + len(dst)` of `_erode_resize_bounded`, from a block's horizontally resized rows.
#[pyfunction]
fn area_rows_into(
    py: Python<'_>,
    src: PyReadonlyArrayDyn<'_, f32>,
    mut dst: numpy::PyReadwriteArrayDyn<'_, f32>,
    top: usize,
    source_top: usize,
    scale_y: f64,
    full_h: usize,
) -> PyResult<()> {
    let len: usize = src.shape()[1..].iter().product();
    if src.ndim() < 2 || dst.shape()[1..].iter().product::<usize>() != len || len == 0 {
        return Err(PyValueError::new_err(
            "needs src and dst rows of one length",
        ));
    }
    let rows = src.shape()[0];
    let n = dst.shape()[0];
    let first_needed = (top as f64 * scale_y).floor() as usize;
    let last_needed =
        (((top + n).saturating_sub(1) as f64 * scale_y + scale_y).ceil() as usize).min(full_h);
    if n > 0 && (first_needed < source_top || last_needed > source_top + rows) {
        return Err(PyValueError::new_err("rows outside the block"));
    }
    let s = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous src"))?;
    let d = dst
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("needs a contiguous dst"))?;
    super::detach(py, d.len(), || {
        resize::area_rows(s, len, source_top, top, scale_y, full_h, d)
    });
    Ok(())
}

type Plane<'py> = Bound<'py, numpy::PyArray3<f32>>;

/// The preview and the min-pooled detection plane of an HxWx3 image, from its rows in order.
/// `size` and `dsize` are the (width, height) of the image and of the planes: `resize_area` of
/// the image in float32, and of that eroded by a `k` x `k` ellipse, whose rows take
/// `area_rows_into`'s weights with `blocks`.
#[pyclass]
struct PreviewPlanes {
    plan: crate::preview_planes::Plan,
    area: Py<numpy::PyArray3<f32>>,
    low: Py<numpy::PyArray3<f32>>,
    width: usize,
    height: usize,
    /// Output rows done, and the image rows the next ones still read.
    done: usize,
    first: usize,
    tail: Vec<f32>,
}

#[pymethods]
impl PreviewPlanes {
    /// Fails where an axis grows.
    #[new]
    fn new(
        py: Python<'_>,
        size: (usize, usize),
        dsize: (usize, usize),
        k: usize,
        blocks: bool,
    ) -> PyResult<Self> {
        if k.is_multiple_of(2) {
            return Err(PyValueError::new_err("needs an odd k"));
        }
        let ((w, h), (dw, dh)) = (size, dsize);
        let plan = crate::preview_planes::Plan::new((h, w), (dh, dw), k, blocks)
            .ok_or_else(|| PyValueError::new_err("the planes are larger than the image"))?;
        let [area, low] =
            [(); 2].map(|_| numpy::PyArray3::<f32>::zeros(py, [dh, dw, 3], false).unbind());
        Ok(Self {
            plan,
            area,
            low,
            width: w,
            height: h,
            done: 0,
            first: 0,
            tail: Vec::new(),
        })
    }

    /// Takes the next rows of the image: uint16, over 65535, or float32 without NaN. uint16 rows
    /// must be the whole image.
    fn add(&mut self, py: Python<'_>, rows: &Bound<'_, PyAny>) -> PyResult<()> {
        let not_contiguous = |_| PyValueError::new_err("needs contiguous rows");
        let (len, out_len) = (self.width * 3, self.plan.out.1 * 3);
        let start = self.first + self.tail.len() / len;
        let whole = rows.extract::<numpy::PyReadonlyArray3<u16>>();
        let blocks = rows.extract::<numpy::PyReadonlyArray3<f32>>();
        let (mut area, mut low) = (
            self.area.bind(py).try_readwrite()?,
            self.low.bind(py).try_readwrite()?,
        );
        let (area, low) = (area.as_slice_mut()?, low.as_slice_mut()?);
        if let Ok(rows) = whole {
            if rows.shape() != [self.height, self.width, 3] || start > 0 {
                return Err(PyValueError::new_err("uint16 rows must be the whole image"));
            }
            let src = rows.as_slice().map_err(not_contiguous)?;
            super::detach(py, src.len(), || {
                self.plan.rows([src, &[]], 0, 0, area, low)
            });
            (self.done, self.first) = (self.plan.out.0, self.height);
            return Ok(());
        }
        let rows = blocks?;
        let n = rows.shape()[0];
        if rows.shape() != [n, self.width, 3] || start + n > self.height {
            return Err(PyValueError::new_err("rows do not fit the image"));
        }
        let src = rows.as_slice().map_err(not_contiguous)?;
        // Output rows that read nothing past these.
        let end = start + n;
        let done = self.done;
        let ready = (done..self.plan.out.0)
            .take_while(|&dy| self.plan.reads(dy).end <= end)
            .count();
        let span = done * out_len..(done + ready) * out_len;
        let (area, low) = (&mut area[span.clone()], &mut low[span]);
        let (plan, first) = (&self.plan, self.first);
        let tail = &self.tail[..];
        super::detach(py, src.len(), || {
            plan.rows([tail, src], first, done, area, low)
        });
        self.done += ready;
        let keep = if self.done < self.plan.out.0 {
            self.plan.reads(self.done).start.clamp(first, end)
        } else {
            end
        };
        // Blocks shorter than what an output row reads leave the tail part of the last one.
        if keep < start {
            self.tail.drain(..(keep - first) * len);
            self.tail.extend_from_slice(src);
        } else {
            self.tail.clear();
            self.tail.extend_from_slice(&src[(keep - start) * len..]);
        }
        self.first = keep;
        Ok(())
    }

    /// The two planes, once the whole image has been added.
    fn finish<'py>(&self, py: Python<'py>) -> PyResult<[Plane<'py>; 2]> {
        if self.done < self.plan.out.0 {
            return Err(PyValueError::new_err("rows missing"));
        }
        Ok([self.area.bind(py).clone(), self.low.bind(py).clone()])
    }
}

fn box_into<T: numpy::Element + Copy + Into<u32>>(
    py: Python<'_>,
    src: &PyReadonlyArrayDyn<'_, T>,
    dst: &mut numpy::PyReadwriteArray3<'_, u8>,
    lut: Option<(&[u8], usize)>,
) -> PyResult<()> {
    let (h, w, cn) = match src.shape()[..] {
        [h, w] => (h, w, 1),
        [h, w, c] if c >= 1 => (h, w, c),
        _ => {
            return Err(PyValueError::new_err(
                "box_into needs an HxW or HxWxC source",
            ));
        }
    };
    let s = src
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous source"))?;
    let (oh, ow, oc) = dst.as_array().dim();
    if oc != 3 || h == 0 || w == 0 {
        return Err(PyValueError::new_err("box_into needs an HxWx3 destination"));
    }
    let mut buf = vec![0u8; oh * ow * 3];
    super::detach(py, 0, || {
        resize::box_into_u8(s, h, w, cn, lut, &mut buf, oh, ow, ow * 3)
    });
    for (mut row, packed) in dst
        .as_array_mut()
        .outer_iter_mut()
        .zip(buf.chunks_exact(ow * 3))
    {
        for (mut px, p) in row.outer_iter_mut().zip(packed.as_chunks::<3>().0) {
            for c in 0..3 {
                px[c] = p[c];
            }
        }
    }
    Ok(())
}

/// `box_into(src, dst, lut=None)`: a uint8 or uint16 image area-averaged into the uint8 HxWx3
/// view `dst`, uint16 samples read through `lut` (k x 65536 uint8, one row per channel or one).
#[pyfunction]
#[pyo3(signature = (src, dst, lut=None))]
fn box_into_u8(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    mut dst: numpy::PyReadwriteArray3<'_, u8>,
    lut: Option<numpy::PyReadonlyArray2<'_, u8>>,
) -> PyResult<()> {
    let table = match &lut {
        Some(t) => {
            let k = t.shape()[0];
            if t.shape()[1] != 65536 || k == 0 {
                return Err(PyValueError::new_err("the LUT must be k x 65536"));
            }
            Some((
                t.as_slice()
                    .map_err(|_| PyValueError::new_err("needs a contiguous LUT"))?,
                k,
            ))
        }
        None => None,
    };
    if let Ok(a) = src.extract::<PyReadonlyArrayDyn<u16>>() {
        if table.is_none() {
            return Err(PyValueError::new_err("a uint16 source needs a LUT"));
        }
        return box_into(py, &a, &mut dst, table);
    }
    let a = src.extract::<PyReadonlyArrayDyn<u8>>()?;
    box_into(py, &a, &mut dst, None)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(box_into_u8, m)?)?;
    m.add_function(wrap_pyfunction!(area_rows_into, m)?)?;
    m.add_class::<PreviewPlanes>()?;
    m.add_function(wrap_pyfunction!(resize_rows_linear, m)?)?;
    m.add_function(wrap_pyfunction!(resize_u8, m)?)?;
    m.add_function(wrap_pyfunction!(resize_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(expand_plane, m)?)?;
    m.add_function(wrap_pyfunction!(resize_nearest, m)?)?;
    m.add_function(wrap_pyfunction!(multiply_resized, m)?)?;
    m.add_function(wrap_pyfunction!(resize_area, m)?)?;
    m.add_function(wrap_pyfunction!(resize_linear, m)?)
}
