//! The ONNX session, loaded from a runtime library the app already ships.
//!
//! The runtime library is the one the Python `onnxruntime` wheel carries, so the app
//! ships one copy of it. `ort` loads it by path at run time instead of linking it, so
//! the build compiles no C or C++ (`deny.toml` bans `cc` and `bindgen`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use ort::session::Session;
use ort::value::TensorRef;

/// One model output: its shape and its values.
pub type Tensor = (Vec<i64>, Vec<f32>);

/// A failed model load or inference.
#[derive(Debug, Clone, PartialEq)]
pub struct AiError {
    /// What went wrong, in a sentence the panel can show.
    pub reason: String,
}

impl AiError {
    fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

/// The hardware acceleration the session runs on: CoreML on Apple devices, which uses the
/// GPU and the neural engine. An operator CoreML cannot run falls back to the CPU on its
/// own, so an unsupported model still loads.
#[cfg(all(feature = "coreml", target_os = "macos"))]
fn with_hardware_acceleration(
    builder: ort::session::builder::SessionBuilder,
    _path: &Path,
) -> Result<ort::session::builder::SessionBuilder, ort::Error> {
    use ort::ep::coreml::{ComputeUnits, ModelFormat};
    let provider = ort::ep::CoreML::default()
        .with_model_format(ModelFormat::MLProgram)
        .with_compute_units(ComputeUnits::All)
        .with_model_cache_dir(coreml_cache_dir())
        .build();
    // A provider that cannot be attached leaves the builder in the error, so the session
    // still loads on the CPU.
    builder
        .with_execution_providers([provider])
        .or_else(|error| Ok(error.recover()))
}

/// Every other platform runs on the CPU.
#[cfg(not(all(feature = "coreml", target_os = "macos")))]
fn with_hardware_acceleration(
    builder: ort::session::builder::SessionBuilder,
    _path: &Path,
) -> Result<ort::session::builder::SessionBuilder, ort::Error> {
    Ok(builder)
}

/// The directory the compiled CoreML models are cached in.
///
/// CoreML compiles the model when the session is built, and that compilation costs far more
/// than the inference it then runs. The cache has to outlive the process, or every launch
/// pays for the compile again. The shell names a directory it keeps; the temporary directory
/// is the fallback for a shell that names none.
#[cfg(all(feature = "coreml", target_os = "macos"))]
fn coreml_cache_dir() -> String {
    std::env::var("NEGPY_COREML_CACHE_DIR").unwrap_or_else(|_| {
        std::env::temp_dir()
            .join("negpy-coreml")
            .to_string_lossy()
            .into_owned()
    })
}

/// The ONNX Runtime environment. The library loads once per process.
static ENVIRONMENT: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();

/// The runtime environment for a library file.
pub fn environment(library_path: &Path) -> Result<&'static ort::environment::Environment, AiError> {
    let slot = ENVIRONMENT.get_or_init(|| {
        ort::init_from(library_path)
            .map_err(|error| error.to_string())?
            .build()
            .map_err(|error| error.to_string())
    });
    match slot {
        Ok(environment) => Ok(environment),
        Err(reason) => Err(AiError::new(reason.clone())),
    }
}

/// The sessions already built, by model file. Building one compiles the graph, which costs
/// far more than the inference it then runs, so a frame analyzed once per quarter turn
/// would pay for the same build five times.
// Inference takes the session mutably, so a shared session sits behind its own lock.
static SESSIONS: OnceLock<Mutex<BTreeMap<PathBuf, Arc<Mutex<Session>>>>> = OnceLock::new();

/// A loaded model.
pub struct Model {
    session: Arc<Mutex<Session>>,
    input_name: String,
}

impl Model {
    /// Loads a model file, or takes the session already built for it.
    pub fn load(library_path: &Path, model_path: &Path, threads: usize) -> Result<Self, AiError> {
        Self::load_with(library_path, model_path, threads, true)
    }

    /// Loads a model file on the CPU only, or takes the session already built for it.
    ///
    /// Some models are better off without the accelerator: a transformer whose
    /// attention has unbounded dimensions makes CoreML spend seconds failing to
    /// compile it, over and over, while the CPU runs the same graph in
    /// milliseconds. The orientation model is one of those.
    pub fn load_on_cpu(
        library_path: &Path,
        model_path: &Path,
        threads: usize,
    ) -> Result<Self, AiError> {
        Self::load_with(library_path, model_path, threads, false)
    }

    /// Loads a model file, choosing the execution provider.
    fn load_with(
        library_path: &Path,
        model_path: &Path,
        threads: usize,
        accelerated: bool,
    ) -> Result<Self, AiError> {
        let environment = environment(library_path)?;
        let cache = SESSIONS.get_or_init(|| Mutex::new(BTreeMap::new()));
        let key = model_path.to_path_buf();
        {
            let sessions = cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(session) = sessions.get(&key) {
                return Self::finish(Arc::clone(session));
            }
        }
        let built = Session::builder(environment)
            .map_err(|error| AiError::new(format!("cannot build the session: {error}")))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|error| AiError::new(format!("cannot set the graph level: {error}")))?
            .with_intra_threads(threads)
            .map_err(|error| AiError::new(format!("cannot set the thread count: {error}")))?;
        let session = if accelerated {
            with_hardware_acceleration(built, model_path).map_err(|error| {
                AiError::new(format!("cannot set the execution provider: {error}"))
            })?
        } else {
            built
        }
        .commit_from_file(model_path)
        .map_err(|error| AiError::new(format!("cannot load {}: {error}", model_path.display())))?;
        let mut sessions = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // A second caller may have built the same file while this one waited for the lock.
        let session = Arc::clone(sessions.entry(key).or_insert(Arc::new(Mutex::new(session))));
        Self::finish(session)
    }

    /// The model's input name, read once when the session is built.
    fn finish(session: Arc<Mutex<Session>>) -> Result<Self, AiError> {
        let input_name = {
            let locked = session
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            locked
                .inputs()
                .first()
                .map(|input| input.name().to_string())
                .ok_or_else(|| AiError::new("the model has no input"))?
        };
        Ok(Self {
            session,
            input_name,
        })
    }

    /// Runs the model on one NCHW float32 image.
    ///
    /// The outputs come back in the model's own order.
    pub fn run(&mut self, shape: Vec<usize>, data: &[f32]) -> Result<Vec<Tensor>, AiError> {
        let tensor = TensorRef::from_array_view((shape, data))
            .map_err(|error| AiError::new(format!("cannot build the input tensor: {error}")))?;
        let mut session = self
            .session
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let outputs = session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|error| AiError::new(format!("inference failed: {error}")))?;
        let mut collected = Vec::new();
        for (_, value) in outputs.iter() {
            let (shape, values) = value
                .try_extract_tensor::<f32>()
                .map_err(|error| AiError::new(format!("cannot read an output: {error}")))?;
            collected.push((shape.to_vec(), values.to_vec()));
        }
        Ok(collected)
    }
}
