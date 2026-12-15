# AI models

The ONNX weights the app loads for picture understanding.

## yolo11s-seg.onnx

Instance segmentation, from the [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) family.
Exported to ONNX by `tools/ai_models/prepare.py` in the FilmGrade2 repository
(input 640x640, opset 17, no NMS, batch 1).

Licensed under [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE), which is compatible
with NegPy's GPL-3.0. The exported file keeps the Ultralytics metadata, so the terms travel with it.

The model predicts the 80 COCO classes and an instance mask per detection.
NegPy uses it to find the subjects in a frame and to draw their outlines.

## yolov8n-face.onnx

Face detection, from the community [yolo-face](https://github.com/YapaLab/yolo-face) weights
(`yolov8n-face.pt`), exported to ONNX by `tools/ai_models/prepare.py` in the FilmGrade2
repository (input 640x640, opset 17, no NMS, batch 1).

Licensed under [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE), which is compatible
with NegPy's GPL-3.0. The exported file keeps the Ultralytics metadata, so the terms travel with it.

The model is a pose head: its output is `[1, 20, 8400]`, which is 4 box values, 1 class score and
5 facial keypoints (left eye, right eye, nose, left mouth corner, right mouth corner) with their
confidence. NegPy uses the keypoints to tell which way a face points.

## fast-s224-fp32.onnx

Orientation, from the [RightWayUp](https://huggingface.co/ortusai/rightwayup) weights
(the `fast` tier, input 224x224, one image).

Licensed under [Apache-2.0](https://huggingface.co/ortusai/rightwayup), which is compatible
with NegPy's GPL-3.0.

The model was trained for rotation, so it answers how far a picture leans off upright
instead of guessing from object confidences: its output is `[1, 360]`, one probability per
degree of rotation. NegPy uses it to turn a frame upright.

⚠️ **The preprocessing is a contract.** The letterbox fills the padding with
RGB(124,116,104) and normalizes with the ImageNet mean and standard deviation, exactly as
the model's `tiers.json` says. A different fill colour makes the model output a flat
distribution, which looks like a broken model.
