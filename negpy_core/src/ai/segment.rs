//! YOLO11 instance segmentation: letterbox, decode, prototype masks, projection back.
//!
//! The model sees a square 640x640 image, so a frame of another shape is scaled to fit
//! and padded with grey (114). Every box comes back in model pixels; the mask comes
//! back in the model's 160x160 prototype grid and is projected onto the source image.

use crate::ai::mask::Mask;

/// The grey the padded border gets (the YOLOX and Ultralytics convention).
pub const PADDING_VALUE: f32 = 114.0 / 255.0;

/// The COCO classes the model predicts.
pub const CLASS_NAMES: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

/// The geometry of one letterbox.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layout {
    /// The scale from source pixels to letterbox pixels.
    pub scale: f64,
    /// The left edge of the picture inside the letterbox, in letterbox pixels.
    pub offset_x: f64,
    /// The top edge of the picture inside the letterbox, in letterbox pixels.
    pub offset_y: f64,
    /// The side of the letterbox, in pixels.
    pub input_size: f64,
    /// The source width, in pixels.
    pub image_width: f64,
    /// The source height, in pixels.
    pub image_height: f64,
}

/// The geometry of one letterbox.
pub fn layout(image_width: f64, image_height: f64, input_size: f64) -> Option<Layout> {
    if !(image_width > 0.0 && image_height > 0.0 && input_size > 0.0) {
        return None;
    }
    let scale = (input_size / image_width).min(input_size / image_height);
    Some(Layout {
        scale,
        offset_x: (input_size - image_width * scale) / 2.0,
        offset_y: (input_size - image_height * scale) / 2.0,
        input_size,
        image_width,
        image_height,
    })
}

/// One detected object.
#[derive(Debug, Clone)]
pub struct Instance {
    /// The class index into [`CLASS_NAMES`].
    pub class_index: usize,
    /// The class name.
    pub class_name: String,
    /// How sure the model is, 0 to 1.
    pub confidence: f64,
    /// The box in source pixels: `(left, top, width, height)`.
    pub bounds: [f64; 4],
    /// The instance mask, in source pixels.
    pub mask: Mask,
}

/// What to segment and how strictly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// The side of the model's square input.
    pub input_size: usize,
    /// The lowest confidence a detection may have.
    pub confidence_threshold: f64,
    /// The IoU above which two boxes of the same class count as one.
    pub nms_threshold: f64,
    /// The most detections kept.
    pub maximum_results: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            input_size: 640,
            confidence_threshold: 0.30,
            nms_threshold: 0.45,
            maximum_results: 100,
        }
    }
}

/// The source image resized into the model's square input.
///
/// The values are 0 to 1, in NCHW order.
pub fn letterbox(
    image: &[f32],
    image_width: usize,
    image_height: usize,
    input_size: usize,
) -> Option<Vec<f32>> {
    let geometry = layout(image_width as f64, image_height as f64, input_size as f64)?;
    let scaled_width = (image_width as f64 * geometry.scale).round() as usize;
    let scaled_height = (image_height as f64 * geometry.scale).round() as usize;
    let scaled_width = scaled_width.min(input_size);
    let scaled_height = scaled_height.min(input_size);
    let offset_x = (input_size - scaled_width) / 2;
    let offset_y = (input_size - scaled_height) / 2;
    let plane = input_size * input_size;
    // The tensor is NCHW, so the three planes are written one after another.
    let mut output = vec![PADDING_VALUE; plane * 3];
    for row in 0..scaled_height {
        let source_y = (row as f64 / geometry.scale).floor() as usize;
        let source_y = source_y.min(image_height.saturating_sub(1));
        for column in 0..scaled_width {
            let source_x = (column as f64 / geometry.scale).floor() as usize;
            let source_x = source_x.min(image_width.saturating_sub(1));
            let source = (source_y * image_width + source_x) * 3;
            let target = (row + offset_y) * input_size + column + offset_x;
            output[target] = image[source];
            output[plane + target] = image[source + 1];
            output[2 * plane + target] = image[source + 2];
        }
    }
    Some(output)
}

/// A decoded box, in model pixels.
#[derive(Debug, Clone, Copy)]
struct Box {
    source_index: usize,
    class_index: usize,
    confidence: f64,
    left: f64,
    top: f64,
    right: f64,
    bottom: f64,
}

impl Box {
    fn area(&self) -> f64 {
        (self.right - self.left).max(0.0) * (self.bottom - self.top).max(0.0)
    }
}

/// The detections of one model output.
fn decode(detection: &[f32], shape: &[i64], options: &Options) -> Vec<Box> {
    if shape.len() != 3 {
        return Vec::new();
    }
    let attributes = shape[1] as usize;
    let anchors = shape[2] as usize;
    let class_count = CLASS_NAMES.len();
    if attributes < 4 + class_count || anchors == 0 {
        return Vec::new();
    }
    let mut candidates = Vec::new();
    for index in 0..anchors {
        let mut best_class = 0usize;
        let mut best_score = 0.0f32;
        for class_index in 0..class_count {
            let score = detection[(4 + class_index) * anchors + index];
            if score > best_score {
                best_score = score;
                best_class = class_index;
            }
        }
        if (best_score as f64) < options.confidence_threshold {
            continue;
        }
        let center_x = detection[index] as f64;
        let center_y = detection[anchors + index] as f64;
        let width = detection[2 * anchors + index] as f64;
        let height = detection[3 * anchors + index] as f64;
        if width <= 0.0 || height <= 0.0 {
            continue;
        }
        candidates.push(Box {
            source_index: index,
            class_index: best_class,
            confidence: best_score as f64,
            left: center_x - width / 2.0,
            top: center_y - height / 2.0,
            right: center_x + width / 2.0,
            bottom: center_y + height / 2.0,
        });
    }
    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    nms(candidates, options.nms_threshold, options.maximum_results)
}

/// The non-maximum suppression: one box per object.
fn nms(mut candidates: Vec<Box>, threshold: f64, maximum: usize) -> Vec<Box> {
    let mut kept: Vec<Box> = Vec::new();
    for candidate in candidates.drain(..) {
        if kept.len() >= maximum {
            break;
        }
        let overlaps = kept.iter().any(|existing| {
            existing.class_index == candidate.class_index && iou(existing, &candidate) > threshold
        });
        if !overlaps {
            kept.push(candidate);
        }
    }
    kept
}

fn iou(a: &Box, b: &Box) -> f64 {
    let width = (a.right.min(b.right) - a.left.max(b.left)).max(0.0);
    let height = (a.bottom.min(b.bottom) - a.top.max(b.top)).max(0.0);
    let intersection = width * height;
    let union = a.area() + b.area() - intersection;
    if union <= 0.0 {
        0.0
    } else {
        intersection / union
    }
}

/// The instance mask of one detection, composed from the prototype masks.
fn compose_prototype(
    detection: &[f32],
    anchors: usize,
    prototype: &[f32],
    prototype_shape: &[i64],
    box_: &Box,
    class_count: usize,
    input_size: usize,
) -> Option<Mask> {
    if prototype_shape.len() != 4 {
        return None;
    }
    let coefficients = prototype_shape[1] as usize;
    let height = prototype_shape[2] as usize;
    let width = prototype_shape[3] as usize;
    if coefficients == 0 || width == 0 || height == 0 {
        return None;
    }
    let left = box_.left / input_size as f64 * width as f64;
    let right = box_.right / input_size as f64 * width as f64;
    let top = box_.top / input_size as f64 * height as f64;
    let bottom = box_.bottom / input_size as f64 * height as f64;
    let mut mask = Mask::zeros(width, height);
    for row in 0..height {
        for column in 0..width {
            let inside = column as f64 + 0.5 >= left
                && column as f64 + 0.5 < right
                && row as f64 + 0.5 >= top
                && row as f64 + 0.5 < bottom;
            if !inside {
                continue;
            }
            let mut value = 0.0f32;
            for coefficient in 0..coefficients {
                let offset = (4 + class_count + coefficient) * anchors + box_.source_index;
                value += detection.get(offset).copied().unwrap_or(0.0)
                    * prototype[coefficient * height * width + row * width + column];
            }
            mask.values[row * width + column] = 1.0 / (1.0 + (-value).exp());
        }
    }
    Some(mask)
}

/// The prototype mask projected onto the source image.
fn project_to_image(
    prototype: &Mask,
    geometry: &Layout,
    input_size: usize,
    width: usize,
    height: usize,
) -> Mask {
    let mut output = Mask::zeros(width, height);
    for row in 0..height {
        for column in 0..width {
            let letterbox_x = (column as f64 + 0.5) * geometry.scale + geometry.offset_x;
            let letterbox_y = (row as f64 + 0.5) * geometry.scale + geometry.offset_y;
            let prototype_x = letterbox_x / input_size as f64 * prototype.width as f64 - 0.5;
            let prototype_y = letterbox_y / input_size as f64 * prototype.height as f64 - 0.5;
            output.values[row * width + column] = prototype.sample(prototype_x, prototype_y);
        }
    }
    output
}

/// The instances of one image.
///
/// `image` is the source picture in RGB, row-major, 0 to 1.
pub fn segment(
    detection: &[f32],
    detection_shape: &[i64],
    prototype: &[f32],
    prototype_shape: &[i64],
    image_width: usize,
    image_height: usize,
    options: &Options,
) -> Vec<Instance> {
    let Some(geometry) = layout(
        image_width as f64,
        image_height as f64,
        options.input_size as f64,
    ) else {
        return Vec::new();
    };
    if detection_shape.len() != 3 {
        return Vec::new();
    }
    let anchors = detection_shape[2] as usize;
    let class_count = CLASS_NAMES.len();
    let boxes = decode(detection, detection_shape, options);
    let mut instances = Vec::new();
    for box_ in boxes {
        let Some(prototype_mask) = compose_prototype(
            detection,
            anchors,
            prototype,
            prototype_shape,
            &box_,
            class_count,
            options.input_size,
        ) else {
            continue;
        };
        let mask = project_to_image(
            &prototype_mask,
            &geometry,
            options.input_size,
            image_width,
            image_height,
        );
        // Model pixels to source pixels.
        let left = (box_.left - geometry.offset_x) / geometry.scale;
        let top = (box_.top - geometry.offset_y) / geometry.scale;
        let right = (box_.right - geometry.offset_x) / geometry.scale;
        let bottom = (box_.bottom - geometry.offset_y) / geometry.scale;
        instances.push(Instance {
            class_index: box_.class_index,
            class_name: CLASS_NAMES[box_.class_index].to_string(),
            confidence: box_.confidence,
            bounds: [left, top, (right - left).max(0.0), (bottom - top).max(0.0)],
            mask,
        });
    }
    instances
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 信箱几何等比缩放并居中() {
        let geometry = layout(800.0, 400.0, 640.0).expect("layout");
        assert!((geometry.scale - 0.8).abs() < 1e-9);
        assert!((geometry.offset_y - 160.0).abs() < 1e-9);
        assert!(geometry.offset_x.abs() < 1e-9);
    }

    #[test]
    fn 信箱输出是nchw且边缘是灰边() {
        let image = vec![1.0f32; 4 * 2 * 3];
        let boxed = letterbox(&image, 4, 2, 8).expect("letterbox");
        assert_eq!(boxed.len(), 3 * 8 * 8);
        // The middle row of the first plane is picture, the top row is padding.
        assert!((boxed[8 * 8 + 3] - PADDING_VALUE).abs() < 1e-6);
        assert!((boxed[8 * 4 + 3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn 解码读的是cxcywh() {
        let anchors = 2usize;
        let class_count = CLASS_NAMES.len();
        let attributes = 4 + class_count;
        let mut detection = vec![0.0f32; attributes * anchors];
        detection[0] = 100.0; // cx
        detection[anchors] = 200.0; // cy
        detection[2 * anchors] = 40.0; // width
        detection[3 * anchors] = 20.0; // height
        detection[4 * anchors] = 0.9; // class 0 score
        let shape = vec![1i64, attributes as i64, anchors as i64];
        let boxes = decode(&detection, &shape, &Options::default());
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].class_index, 0);
        assert!((boxes[0].left - 80.0).abs() < 1e-6);
        assert!((boxes[0].top - 190.0).abs() < 1e-6);
        assert!((boxes[0].right - 120.0).abs() < 1e-6);
        assert!((boxes[0].bottom - 210.0).abs() < 1e-6);
    }

    #[test]
    fn 置信度不够的框被丢掉() {
        let anchors = 1usize;
        let class_count = CLASS_NAMES.len();
        let attributes = 4 + class_count;
        let mut detection = vec![0.0f32; attributes * anchors];
        detection[2 * anchors] = 10.0;
        detection[3 * anchors] = 10.0;
        detection[4 * anchors] = 0.1;
        let shape = vec![1i64, attributes as i64, anchors as i64];
        assert!(decode(&detection, &shape, &Options::default()).is_empty());
    }

    #[test]
    fn 重叠的同类框只留一个() {
        let anchors = 2usize;
        let class_count = CLASS_NAMES.len();
        let attributes = 4 + class_count;
        let mut detection = vec![0.0f32; attributes * anchors];
        for (index, score) in [(0usize, 0.9f32), (1usize, 0.8f32)] {
            detection[index] = 100.0;
            detection[anchors + index] = 100.0;
            detection[2 * anchors + index] = 40.0;
            detection[3 * anchors + index] = 40.0;
            detection[4 * anchors + index] = score;
        }
        let shape = vec![1i64, attributes as i64, anchors as i64];
        let boxes = decode(&detection, &shape, &Options::default());
        assert_eq!(boxes.len(), 1, "同一个物体只留一个框");
        assert!((boxes[0].confidence - 0.9).abs() < 1e-6, "留置信度高的那个");
    }
}
