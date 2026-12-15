"""Where the AI models live and how the runtime library is found.

The segmentation weights ship with the app (`negpy/models`). The ONNX Runtime
library is the one the `onnxruntime` wheel carries, so the app ships one copy of
it and the Rust core loads it by path.
"""

from __future__ import annotations

import os
from typing import Optional

from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.paths import get_resource_path

# The instance segmentation model, exported from Ultralytics YOLO11.
SEGMENT_MODEL_NAME = "yolo11s-seg.onnx"

# The face detection model, exported from the community yolov8n-face weights.
FACE_MODEL_NAME = "yolov8n-face.onnx"

# The orientation model: how far a frame leans off upright. From the RightWayUp
# weights (Apache-2.0), the `fast` tier at 224 pixels.
ORIENTATION_MODEL_NAME = "fast-s224-fp32.onnx"

# The ONNX Runtime library file names, without the version the wheel puts in them.
LIBRARY_PREFIXES = ("libonnxruntime", "onnxruntime")

# The directory the compiled CoreML models are cached in, under the app's cache directory.
COREML_CACHE_NAME = "coreml"


def coreml_cache_dir() -> str:
    """The directory the compiled CoreML models are cached in.

    CoreML compiles the model when the session is built, and that compilation costs far more
    than the inference it then runs. The cache lives in the app's cache directory, which the
    app keeps across restarts, so the compile happens once.
    """
    return os.path.join(APP_CONFIG.cache_dir, COREML_CACHE_NAME)


def set_coreml_cache_dir() -> None:
    """Tells the Rust core where to cache the compiled CoreML models.

    The core reads the directory from the environment, so this has to run before the first
    session is built.
    """
    directory = coreml_cache_dir()
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError:
        # The core falls back to the temporary directory, which is slower to rebuild.
        return
    os.environ["NEGPY_COREML_CACHE_DIR"] = directory


def segment_model_path() -> str:
    """The path of the instance segmentation model."""
    return get_resource_path(os.path.join("negpy", "models", SEGMENT_MODEL_NAME))


def segment_model_ready() -> bool:
    """The segmentation model is on disk."""
    return os.path.isfile(segment_model_path())


def face_model_path() -> str:
    """The path of the face detection model."""
    return get_resource_path(os.path.join("negpy", "models", FACE_MODEL_NAME))


def face_model_ready() -> bool:
    """The face detection model is on disk."""
    return os.path.isfile(face_model_path())


def orientation_model_path() -> str:
    """The path of the orientation model."""
    return get_resource_path(os.path.join("negpy", "models", ORIENTATION_MODEL_NAME))


def orientation_model_ready() -> bool:
    """The orientation model is on disk."""
    return os.path.isfile(orientation_model_path())


def runtime_library_path() -> Optional[str]:
    """The ONNX Runtime library of the installed `onnxruntime` wheel.

    `None` when the wheel is not installed, so the caller can say so instead of
    failing with a missing file.
    """
    try:
        import onnxruntime
    except ImportError:
        return None
    package_dir = os.path.dirname(os.path.abspath(onnxruntime.__file__))
    # The wheel keeps the library in capi/; a Windows wheel keeps it in the root.
    for directory in (os.path.join(package_dir, "capi"), package_dir):
        if not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory)):
            # The Python binding also starts with onnxruntime; it is not the runtime.
            if "pybind11" in name:
                continue
            if not name.startswith(LIBRARY_PREFIXES):
                continue
            if not name.endswith((".so", ".dylib", ".dll")):
                continue
            return os.path.join(directory, name)
    return None
