use std::path::PathBuf;

use numpy::{PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::ai::runtime::Model;
use crate::ai::{contour, face, orientation, segment};

/// The instance contours of one image, as Python lists.
struct Instance {
    class_index: usize,
    class_name: String,
    confidence: f64,
    bounds: [f64; 4],
    outer: Vec<[f64; 2]>,
    holes: Vec<Vec<[f64; 2]>>,
    coverage: f64,
}

fn empty<'py, T: numpy::Element>(
    py: Python<'py>,
    shape: &[usize],
    dtype: &str,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    Ok(py
        .import("numpy")?
        .getattr("empty")?
        .call1((shape.to_vec(), dtype))?
        .cast_into::<PyArrayDyn<T>>()?)
}

fn points_of<'py>(py: Python<'py>, points: &[[f64; 2]]) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let mut flat = Vec::with_capacity(points.len() * 2);
    for point in points {
        flat.push(point[0]);
        flat.push(point[1]);
    }
    let array = empty::<f64>(py, &[points.len(), 2], "float64")?;
    {
        let mut rw = array.readwrite();
        let dst = rw
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        dst.copy_from_slice(&flat);
    }
    Ok(array)
}

/// The instances of one image, each with its class, its box and its contours.
#[pyfunction]
#[pyo3(signature = (image, model_path, library_path, confidence_threshold=0.30, mask_threshold=0.5, contour_tolerance=1.0))]
fn segment_instances(
    py: Python<'_>,
    image: PyReadonlyArrayDyn<'_, f32>,
    model_path: PathBuf,
    library_path: PathBuf,
    confidence_threshold: f64,
    mask_threshold: f32,
    contour_tolerance: f64,
) -> PyResult<Py<PyAny>> {
    if image.ndim() != 3 || image.shape()[2] != 3 {
        return Err(PyValueError::new_err("needs an HxWx3 array"));
    }
    let data = image
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    let height = image.shape()[0];
    let width = image.shape()[1];
    if height < 32 || width < 32 {
        return Err(PyValueError::new_err("the image is too small"));
    }
    let options = segment::Options {
        confidence_threshold,
        ..segment::Options::default()
    };
    let boxed = segment::letterbox(data, width, height, options.input_size)
        .ok_or_else(|| PyValueError::new_err("cannot letterbox the image"))?;
    let outputs = super::detach(py, data.len(), || {
        let mut model = Model::load(&library_path, &model_path, 4).map_err(|error| error.reason)?;
        model
            .run(vec![1, 3, options.input_size, options.input_size], &boxed)
            .map_err(|error| error.reason)
    });
    let outputs = outputs.map_err(PyRuntimeError::new_err)?;
    let (detection, detection_shape, prototype, prototype_shape) = match outputs.as_slice() {
        [(detection_shape, detection), (prototype_shape, prototype)] => (
            detection.as_slice(),
            detection_shape.as_slice(),
            prototype.as_slice(),
            prototype_shape.as_slice(),
        ),
        _ => {
            return Err(PyRuntimeError::new_err(
                "the model must have a detection output and a prototype output",
            ));
        }
    };
    let instances = super::detach(py, data.len(), || {
        segment::segment(
            detection,
            detection_shape,
            prototype,
            prototype_shape,
            width,
            height,
            &options,
        )
    });
    let built: Vec<Instance> = instances
        .into_iter()
        .map(|instance| {
            let contours = super::detach(py, instance.mask.values.len(), || {
                contour::extract(&instance.mask, mask_threshold, contour_tolerance)
            });
            let outer = contours
                .first()
                .map(|contour| contour.outer.clone())
                .unwrap_or_default();
            let holes = contours
                .first()
                .map(|contour| contour.holes.clone())
                .unwrap_or_default();
            Instance {
                class_index: instance.class_index,
                class_name: instance.class_name,
                confidence: instance.confidence,
                bounds: instance.bounds,
                outer,
                holes,
                coverage: instance.mask.coverage(mask_threshold),
            }
        })
        .collect();
    let result = py.import("builtins")?.getattr("list")?.call0()?;
    for instance in built {
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("class_index", instance.class_index)?;
        dict.set_item("class_name", instance.class_name)?;
        dict.set_item("confidence", instance.confidence)?;
        dict.set_item("bounds", instance.bounds)?;
        dict.set_item("coverage", instance.coverage)?;
        dict.set_item("frame_size", (width, height))?;
        dict.set_item("outer", points_of(py, &instance.outer)?)?;
        let hole_list = py.import("builtins")?.getattr("list")?.call0()?;
        for hole in &instance.holes {
            hole_list.call_method1("append", (points_of(py, hole)?,))?;
        }
        dict.set_item("holes", hole_list)?;
        result.call_method1("append", (dict,))?;
    }
    Ok(result.unbind())
}

/// The faces of one image, each with its box, its keypoints and the facing they imply.
#[pyfunction]
#[pyo3(signature = (image, model_path, library_path, confidence_threshold=0.30))]
fn detect_faces(
    py: Python<'_>,
    image: PyReadonlyArrayDyn<'_, f32>,
    model_path: PathBuf,
    library_path: PathBuf,
    confidence_threshold: f64,
) -> PyResult<Py<PyAny>> {
    if image.ndim() != 3 || image.shape()[2] != 3 {
        return Err(PyValueError::new_err("needs an HxWx3 array"));
    }
    let data = image
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    let height = image.shape()[0];
    let width = image.shape()[1];
    if height < 32 || width < 32 {
        return Err(PyValueError::new_err("the image is too small"));
    }
    let input_size = segment::Options::default().input_size;
    let boxed = segment::letterbox(data, width, height, input_size)
        .ok_or_else(|| PyValueError::new_err("cannot letterbox the image"))?;
    let outputs = super::detach(py, data.len(), || {
        let mut model = Model::load(&library_path, &model_path, 4).map_err(|error| error.reason)?;
        model
            .run(vec![1, 3, input_size, input_size], &boxed)
            .map_err(|error| error.reason)
    });
    let outputs = outputs.map_err(PyRuntimeError::new_err)?;
    let Some((shape, values)) = outputs.first() else {
        return Err(PyRuntimeError::new_err("the face model has no output"));
    };
    let Some(geometry) = segment::layout(width as f64, height as f64, input_size as f64) else {
        return Err(PyValueError::new_err("cannot lay the image out"));
    };
    let faces = super::detach(py, data.len(), || {
        face::detect(values, shape, &geometry, confidence_threshold)
    });
    let result = py.import("builtins")?.getattr("list")?.call0()?;
    for found in faces {
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("confidence", found.confidence)?;
        dict.set_item("bounds", found.bounds)?;
        dict.set_item("frame_size", (width, height))?;
        dict.set_item("facing", facing_name(found.facing))?;
        let points = py.import("builtins")?.getattr("list")?.call0()?;
        for point in &found.keypoints {
            let item = pyo3::types::PyDict::new(py);
            item.set_item("index", point.index)?;
            item.set_item("x", point.x)?;
            item.set_item("y", point.y)?;
            item.set_item("confidence", point.confidence)?;
            points.call_method1("append", (item,))?;
        }
        dict.set_item("keypoints", points)?;
        result.call_method1("append", (dict,))?;
    }
    Ok(result.unbind())
}

/// The stable name of a facing, as Python reads it.
fn facing_name(facing: face::Facing) -> &'static str {
    match facing {
        face::Facing::Front => "front",
        face::Facing::ProfileLeft => "profile_left",
        face::Facing::ProfileRight => "profile_right",
        face::Facing::Unknown => "unknown",
    }
}

/// The input edge the orientation model reads.
const ORIENTATION_INPUT_SIZE: usize = 224;

/// How far a frame leans off upright, as the orientation model sees it.
///
/// The image is a HxWx3 float32 array in 0…255 (the model's own scale: its
/// letterbox divides by 255 and normalizes).
#[pyfunction]
fn detect_orientation(
    py: Python<'_>,
    image: PyReadonlyArrayDyn<'_, f32>,
    model_path: PathBuf,
    library_path: PathBuf,
) -> PyResult<Py<PyAny>> {
    if image.ndim() != 3 || image.shape()[2] != 3 {
        return Err(PyValueError::new_err("needs an HxWx3 array"));
    }
    let data = image
        .as_slice()
        .map_err(|_| PyValueError::new_err("needs a contiguous array"))?;
    let height = image.shape()[0];
    let width = image.shape()[1];
    if height < 32 || width < 32 {
        return Err(PyValueError::new_err("the image is too small"));
    }
    let boxed = orientation::letterbox_tensor(data, width, height, ORIENTATION_INPUT_SIZE)
        .ok_or_else(|| PyValueError::new_err("cannot letterbox the image"))?;
    let outputs = super::detach(py, data.len(), || {
        // ⚠️ **CPU only**: the model's attention has unbounded dimensions, so CoreML
        // spends seconds failing to compile it on every load, while the CPU runs the
        // same graph in milliseconds.
        let mut model =
            Model::load_on_cpu(&library_path, &model_path, 4).map_err(|error| error.reason)?;
        model
            .run(
                vec![1, 3, ORIENTATION_INPUT_SIZE, ORIENTATION_INPUT_SIZE],
                &boxed,
            )
            .map_err(|error| error.reason)
    });
    let outputs = outputs.map_err(PyRuntimeError::new_err)?;
    let Some((_, values)) = outputs.first() else {
        return Err(PyRuntimeError::new_err(
            "the orientation model has no output",
        ));
    };
    let probabilities: Vec<f64> = values.iter().map(|value| *value as f64).collect();
    let decoded = orientation::decode(&probabilities)
        .ok_or_else(|| PyRuntimeError::new_err("the orientation model gave no 360 bins"))?;
    // The correction is how far the picture leans off upright; the quarter turns are
    // that correction snapped to the four whole turns the geometry can apply.
    let correction = orientation::correction_clockwise(decoded.content_angle_clockwise);
    let quarter_turns = orientation::snapped_quarter_turns(correction);
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("content_angle", decoded.content_angle_clockwise)?;
    dict.set_item("confidence", decoded.confidence)?;
    dict.set_item("correction_clockwise", correction)?;
    dict.set_item("quarter_turns", quarter_turns)?;
    Ok(dict.unbind().into_any())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(segment_instances, m)?)?;
    m.add_function(wrap_pyfunction!(detect_faces, m)?)?;
    m.add_function(wrap_pyfunction!(detect_orientation, m)?)
}
