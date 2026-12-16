//! YOLOv8n face detection: boxes, five facial keypoints and the facing they imply.
//!
//! The model is a pose head: its output is `[1, 20, anchors]` = 4 box values + 1 class
//! score + 5 keypoints x 3 values. A model with fewer than 20 channels carries no
//! keypoints, so the facing could not be read and the decode refuses it.
//!
//! The keypoint order is this model's own and differs from the COCO one:
//! 0 = left eye, 1 = right eye, 2 = nose, 3 = left mouth corner, 4 = right mouth corner.

use crate::ai::segment::Layout;

/// The channels one anchor carries: 4 box + 1 class + 5 keypoints x 3.
pub const ATTRIBUTES: usize = 20;

/// The lowest confidence a face detection may have.
pub const CONFIDENCE_THRESHOLD: f64 = 0.30;

/// The lowest confidence a keypoint may have to count as visible.
pub const KEYPOINT_THRESHOLD: f64 = 0.35;

/// How many keypoints the model predicts.
pub const KEYPOINT_COUNT: usize = 5;

/// The index of the nose, and of each eye, in this model's keypoint order.
const NOSE_INDEX: usize = 2;
const LEFT_EYE_INDEX: usize = 0;
const RIGHT_EYE_INDEX: usize = 1;

/// The IoU above which two boxes count as the same face.
const NMS_THRESHOLD: f64 = 0.45;

/// The most faces kept.
const MAXIMUM_RESULTS: usize = 100;

/// The way a face points, as far as the keypoints say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Facing {
    /// Both eyes and the nose are visible, and the nose sits between the eyes.
    Front,
    /// The nose sits left of the eyes' centre: the face points to the picture's left.
    ProfileLeft,
    /// The nose sits right of the eyes' centre: the face points to the picture's right.
    ProfileRight,
    /// The keypoints do not tell: no nose, or only one eye.
    Unknown,
}

/// One keypoint in source pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keypoint {
    /// Which keypoint, in this model's order.
    pub index: usize,
    /// The x coordinate in source pixels.
    pub x: f64,
    /// The y coordinate in source pixels.
    pub y: f64,
    /// How sure the model is, 0 to 1.
    pub confidence: f64,
}

/// One face: its box, its keypoints and the facing they imply.
#[derive(Debug, Clone, PartialEq)]
pub struct Face {
    /// How sure the model is, 0 to 1.
    pub confidence: f64,
    /// The box in source pixels: `(left, top, width, height)`.
    pub bounds: [f64; 4],
    /// The keypoints in source pixels.
    pub keypoints: Vec<Keypoint>,
    /// The facing the keypoints imply.
    pub facing: Facing,
}

/// A decoded box, in model pixels.
#[derive(Debug, Clone, Copy)]
struct Box {
    source_index: usize,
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

/// The detections of one model output, best first, one box per face.
fn decode(detection: &[f32], shape: &[i64], threshold: f64) -> Vec<Box> {
    if shape.len() != 3 {
        return Vec::new();
    }
    let attributes = shape[1] as usize;
    let anchors = shape[2] as usize;
    // A face model without its keypoint channels cannot yield a facing, so it is not
    // this model.
    if attributes < ATTRIBUTES || anchors == 0 || detection.len() < attributes * anchors {
        return Vec::new();
    }
    let mut candidates = Vec::new();
    for index in 0..anchors {
        let confidence = detection[4 * anchors + index] as f64;
        if confidence < threshold {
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
            confidence,
            left: center_x - width / 2.0,
            top: center_y - height / 2.0,
            right: center_x + width / 2.0,
            bottom: center_y + height / 2.0,
        });
    }
    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<Box> = Vec::new();
    for candidate in candidates {
        if kept.len() >= MAXIMUM_RESULTS {
            break;
        }
        if !kept
            .iter()
            .any(|existing| iou(existing, &candidate) > NMS_THRESHOLD)
        {
            kept.push(candidate);
        }
    }
    kept
}

/// The facing the visible keypoints imply.
///
/// The nose is what separates a face from the back of a head, so a face whose nose is
/// not visible is left unknown rather than guessed. With one eye alone the same holds.
pub fn facing_of(keypoints: &[Keypoint]) -> Facing {
    let point = |index: usize| {
        keypoints
            .iter()
            .find(|point| point.index == index && point.confidence >= KEYPOINT_THRESHOLD)
    };
    let Some(nose) = point(NOSE_INDEX) else {
        return Facing::Unknown;
    };
    let (Some(left), Some(right)) = (point(LEFT_EYE_INDEX), point(RIGHT_EYE_INDEX)) else {
        return Facing::Unknown;
    };
    // The distance between the eyes is the scale of the face, so the nose's offset from
    // their centre is measured in eye distances.
    let span = (right.x - left.x).abs().max(0.01);
    let centre = (left.x + right.x) / 2.0;
    let offset = (nose.x - centre) / span;
    if offset.abs() < 0.5 {
        Facing::Front
    } else if offset < 0.0 {
        Facing::ProfileLeft
    } else {
        Facing::ProfileRight
    }
}

/// The faces of one image.
///
/// `detection` is the model's output and `geometry` the letterbox it was made in, so the
/// boxes and keypoints come back in the picture's own pixels.
pub fn detect(
    detection: &[f32],
    detection_shape: &[i64],
    geometry: &Layout,
    threshold: f64,
) -> Vec<Face> {
    let boxes = decode(detection, detection_shape, threshold);
    let anchors = if detection_shape.len() == 3 {
        detection_shape[2] as usize
    } else {
        return Vec::new();
    };
    let mut faces = Vec::with_capacity(boxes.len());
    for box_ in boxes {
        let left = (box_.left - geometry.offset_x) / geometry.scale;
        let top = (box_.top - geometry.offset_y) / geometry.scale;
        let right = (box_.right - geometry.offset_x) / geometry.scale;
        let bottom = (box_.bottom - geometry.offset_y) / geometry.scale;
        // The keypoints and the box come from the same anchor, so they belong together.
        let mut keypoints = Vec::with_capacity(KEYPOINT_COUNT);
        for index in 0..KEYPOINT_COUNT {
            let model_x = detection[(5 + index * 3) * anchors + box_.source_index] as f64;
            let model_y = detection[(6 + index * 3) * anchors + box_.source_index] as f64;
            let confidence = detection[(7 + index * 3) * anchors + box_.source_index] as f64;
            keypoints.push(Keypoint {
                index,
                x: (model_x - geometry.offset_x) / geometry.scale,
                y: (model_y - geometry.offset_y) / geometry.scale,
                confidence,
            });
        }
        faces.push(Face {
            confidence: box_.confidence,
            bounds: [left, top, (right - left).max(0.0), (bottom - top).max(0.0)],
            facing: facing_of(&keypoints),
            keypoints,
        });
    }
    faces
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keypoint(index: usize, x: f64, y: f64, confidence: f64) -> Keypoint {
        Keypoint {
            index,
            x,
            y,
            confidence,
        }
    }

    /// One anchor's worth of output, with the box and keypoints placed in model pixels.
    fn one_anchor(
        confidence: f32,
        center_x: f32,
        center_y: f32,
        width: f32,
        height: f32,
        points: &[(f32, f32, f32); KEYPOINT_COUNT],
    ) -> (Vec<f32>, Vec<i64>) {
        let anchors = 1usize;
        let mut detection = vec![0.0f32; ATTRIBUTES * anchors];
        detection[0] = center_x;
        detection[anchors] = center_y;
        detection[2 * anchors] = width;
        detection[3 * anchors] = height;
        detection[4 * anchors] = confidence;
        for (index, (x, y, point_confidence)) in points.iter().enumerate() {
            detection[(5 + index * 3) * anchors] = *x;
            detection[(6 + index * 3) * anchors] = *y;
            detection[(7 + index * 3) * anchors] = *point_confidence;
        }
        (detection, vec![1i64, ATTRIBUTES as i64, anchors as i64])
    }

    #[test]
    fn 解码读的是cxcywh并换算回源图像素() {
        // A 640x640 letterbox of a 640x640 picture: scale 1, no padding.
        let geometry = crate::ai::segment::layout(640.0, 640.0, 640.0).expect("layout");
        let (detection, shape) = one_anchor(
            0.8,
            100.0,
            200.0,
            40.0,
            20.0,
            &[
                (95.0, 195.0, 0.9),
                (105.0, 195.0, 0.9),
                (100.0, 200.0, 0.9),
                (96.0, 205.0, 0.9),
                (104.0, 205.0, 0.9),
            ],
        );
        let faces = detect(&detection, &shape, &geometry, CONFIDENCE_THRESHOLD);
        assert_eq!(faces.len(), 1);
        assert!((faces[0].confidence - 0.8).abs() < 1e-6);
        assert!((faces[0].bounds[0] - 80.0).abs() < 1e-6);
        assert!((faces[0].bounds[1] - 190.0).abs() < 1e-6);
        assert!((faces[0].bounds[2] - 40.0).abs() < 1e-6);
        assert!((faces[0].bounds[3] - 20.0).abs() < 1e-6);
        assert_eq!(faces[0].keypoints.len(), KEYPOINT_COUNT);
    }

    #[test]
    fn 关键点少于二十通道的输出被拒绝() {
        // 4 box + 1 class is a plain detector: it carries no keypoints, so no facing.
        let anchors = 1usize;
        let mut detection = vec![0.0f32; 5 * anchors];
        detection[0] = 100.0;
        detection[anchors] = 200.0;
        detection[2 * anchors] = 40.0;
        detection[3 * anchors] = 20.0;
        detection[4 * anchors] = 0.9;
        let shape = vec![1i64, 5, anchors as i64];
        assert!(decode(&detection, &shape, CONFIDENCE_THRESHOLD).is_empty());
    }

    #[test]
    fn 置信度不够的脸被丢掉() {
        let (detection, shape) = one_anchor(
            0.1,
            100.0,
            200.0,
            40.0,
            20.0,
            &[(0.0, 0.0, 0.0); KEYPOINT_COUNT],
        );
        assert!(decode(&detection, &shape, CONFIDENCE_THRESHOLD).is_empty());
    }

    #[test]
    fn 鼻子在双眼中间是正面() {
        let points = vec![
            keypoint(LEFT_EYE_INDEX, 95.0, 195.0, 0.9),
            keypoint(RIGHT_EYE_INDEX, 105.0, 195.0, 0.9),
            keypoint(NOSE_INDEX, 100.0, 200.0, 0.9),
        ];
        assert_eq!(facing_of(&points), Facing::Front);
    }

    #[test]
    fn 鼻子偏向一侧是侧脸() {
        // The nose a whole eye distance left of the eyes' centre: the face points left.
        let points = vec![
            keypoint(LEFT_EYE_INDEX, 100.0, 195.0, 0.9),
            keypoint(RIGHT_EYE_INDEX, 110.0, 195.0, 0.9),
            keypoint(NOSE_INDEX, 95.0, 200.0, 0.9),
        ];
        assert_eq!(facing_of(&points), Facing::ProfileLeft);

        let mirrored = vec![
            keypoint(LEFT_EYE_INDEX, 100.0, 195.0, 0.9),
            keypoint(RIGHT_EYE_INDEX, 110.0, 195.0, 0.9),
            keypoint(NOSE_INDEX, 115.0, 200.0, 0.9),
        ];
        assert_eq!(facing_of(&mirrored), Facing::ProfileRight);
    }

    #[test]
    fn 鼻子不可见时不猜朝向() {
        // Without the nose a face cannot be told from the back of a head.
        let points = vec![
            keypoint(LEFT_EYE_INDEX, 95.0, 195.0, 0.9),
            keypoint(RIGHT_EYE_INDEX, 105.0, 195.0, 0.9),
            keypoint(NOSE_INDEX, 100.0, 200.0, 0.1),
        ];
        assert_eq!(facing_of(&points), Facing::Unknown);
    }

    #[test]
    fn 只有一只眼时不猜朝向() {
        let points = vec![
            keypoint(LEFT_EYE_INDEX, 95.0, 195.0, 0.9),
            keypoint(RIGHT_EYE_INDEX, 105.0, 195.0, 0.1),
            keypoint(NOSE_INDEX, 100.0, 200.0, 0.9),
        ];
        assert_eq!(facing_of(&points), Facing::Unknown);
    }
}
