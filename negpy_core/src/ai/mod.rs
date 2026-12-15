//! AI screen understanding: instance segmentation and the contours it yields.
//!
//! The pipeline is the one NegPy uses everywhere else: a pure function per step, the
//! numerics in this crate, and the configuration in Python.
//!
//! * [`mask`] holds the soft mask and the pixel-space geometry it is projected into.
//! * [`segment`] runs YOLO11 instance segmentation: letterbox, decode, prototype
//!   composition, projection back to the source image.
//! * [`face`] runs YOLOv8n face detection: boxes, five facial keypoints and the facing
//!   they imply.
//! * [`orientation`] runs the RightWayUp model: how far a frame leans off upright.
//! * [`contour`] turns a soft mask into closed polygons (an outer ring plus its holes).
//! * [`runtime`] owns the ONNX session.

pub mod contour;
pub mod face;
pub mod mask;
pub mod orientation;
pub mod runtime;
pub mod segment;
