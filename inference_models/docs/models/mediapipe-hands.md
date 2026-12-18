# MediaPipe Hands - Hand Landmarks

MediaPipe Hands finds hands and returns 21 landmarks per hand (wrist, and four joints for each finger), plus handedness. This is Google's hand landmarker, with its two models converted to ONNX and the steps between them re-implemented in `inference-models`, so it runs without the `mediapipe` library. The ONNX models have been tested with the CPU execution provider and with CUDA on an NVIDIA T4.

## Overview

The pipeline has two stages, each a registered model of its own:

- **Palm detector** (`mediapipe-palm-detector`) - finds palms and seven palm key points that orient the hand.
- **Hand landmarks** (`mediapipe-hand-landmarks`) - predicts the 21 landmarks, a hand presence score and handedness from a rotated crop of one hand.
- **MediaPipe Hands** (`mediapipe-hands`) - the composite that runs both, the way MediaPipe does.

The composite can take any object detection model in place of the palm detector (the `handDetector` dependency). MediaPipe's palm detector rarely fires on gloved hands; a detector trained on your own gloved hands, followed by the same landmark model, often works where it does not.

!!! info "License & Attribution"
    **License**: Apache 2.0<br>**Source**: [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) (`hand_landmarker.task`, float16, version 1)

!!! note "Handedness"
    Classes are `left_hand` and `right_hand`, for the person in a normal camera view. MediaPipe itself labels hands as if the image were a mirrored selfie view; pass `image_is_mirrored=True` for that convention.

## Palm crop orientation

The initial crop aligns the wrist and the base of the middle finger vertically,
with the fingers pointing up. We use the 90° target (π/2 radians) from
[the legacy MediaPipe Hands graph](https://github.com/google-ai-edge/mediapipe/blob/v0.10.35/mediapipe/modules/hand_landmark/palm_detection_detection_to_roi.pbtxt#L14-L28).
[MediaPipe Tasks v0.10.35](https://github.com/google-ai-edge/mediapipe/blob/v0.10.35/mediapipe/tasks/cc/vision/hand_detector/hand_detector_graph.cc#L125-L132)
passes 90 to a [field measured in radians](https://github.com/google-ai-edge/mediapipe/blob/v0.10.35/mediapipe/calculators/util/detections_to_rects_calculator.proto#L26-L33).
That rotates the crop an extra 26.62° and changes the direction of the centre shift.
We keep the Tasks CPU sampler, which uses a bilinear perspective warp and
replicates edge pixels outside the image.

We chose the upright crop for better 2D landmark accuracy. Both settings matched
719 of the same hands at box IoU ≥ 0.50 on the COCO-WholeBody validation set.
On those hands, `PCK@0.10` rose from 69.30% to 71.05%. This metric counts the
fraction of labelled landmarks within 10% of the annotated hand box's longer
side. The difference in hand recall was inconclusive.

## Supported Backends

| Backend | Extras Required |
|---------|----------------|
| `onnx` | `onnx-cpu`, `onnx-cu118`, `onnx-cu12`, `onnx-jp6-cu126` |

## Output

One keypoint instance per hand, in image pixels:

- `xy` - 21 landmarks (`wrist`, `thumb_cmc` ... `pinky_tip`, MediaPipe's order).
- `confidence` - the hand's score on every landmark; the model predicts no per-landmark visibility.
- `detection_confidence` - palm (or detector) score times hand presence.
- `key_points_metadata` - per hand: `handedness_confidence`, `hand_presence`, `landmarks_z` (relative depth, in the same pixel scale as `x`), `world_landmarks` (21 x 3, metres, origin at the hand's centre), `hand_rect` (the rotated region the landmarks were predicted from) and `next_hand_rect` (the region those landmarks give for the next video frame). Regions are `[center_x, center_y, width, height, rotation]` in unrounded pixels, rotation in radians.

The detections returned alongside are boxes around the landmarks. The palm detector's own detections carry each palm's hand region as `hand_rect`.

### Relative depth

`landmarks_z` gives depth relative to the wrist. Smaller values are closer to
the camera. We apply [MediaPipe's depth normalization](https://github.com/google-ai-edge/mediapipe/blob/v0.10.35/mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarks_detector_graph.cc#L66-L114)
and keep the same pixel scale as `x`. For a crop of width `w` in the input
image, each value is `raw_z * w / (224 * 0.4)`. Divide by the full image width
to get MediaPipe's normalized image depth. The model predicts
`world_landmarks` separately in metres.

### Duplicate hands

After filtering by hand presence, the composite and the Workflow block compare
each hand with those already kept in the same image. They discard the later
prediction only when both of [MediaPipe's conditions](https://github.com/google-ai-edge/mediapipe/blob/v0.10.35/mediapipe/tasks/cc/vision/hand_landmarker/calculators/hand_landmarks_deduplication_calculator.cc#L105-L245) hold.

- The tight boxes around the 21 landmarks have IoU greater than 0.2.
- At least 10 corresponding landmarks are less than 20% of the larger palm
  size apart in unrounded image pixels. Palm size is the longest side of the
  triangle joining the wrist and the base knuckles of the index and little fingers.

Only the retained hands supply regions for the next video frame. The standalone
`mediapipe-hand-landmarks` stage keeps predictions separate for each input crop.

## Video

MediaPipe does not run the palm detector on every video frame. The landmarks found on one frame give the hand regions for the next, and the detector only runs while fewer hands are tracked than asked for. `inference_models.models.mediapipe_hands.tracking` holds those rules (`needs_detection`, `merge_tracked_and_detected`, `deduplicate_hands`); the caller keeps each video's regions. The `roboflow_core/mediapipe_hand_landmarks@v1` Workflow block does this for you.

## Inference Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `confidence` | `0.5` | Minimum palm (or hand detector) score |
| `max_num_hands` | `2` | Most hands returned per image |
| `hand_presence_threshold` | `0.5` | Minimum hand presence from the landmark model |
| `image_is_mirrored` | `False` | Report MediaPipe's mirrored handedness labels |

## Usage Example

```python
import cv2
from inference_models import AutoModel

model = AutoModel.from_pretrained("mediapipe-hands/full", api_key="your_roboflow_api_key")
image = cv2.imread("path/to/image.jpg")

key_points, detections = model(image, max_num_hands=4)
hands = key_points[0].to_supervision()
```

## Evaluate tracking on a video file

From the repository root, use a development installation with the Workflows
package, PyAV and the ONNX Runtime provider for your device. Point `--packages`
at the converter output containing `mediapipe-palm-detector/` and
`mediapipe-hand-landmarks/`.

```bash
USE_INFERENCE_MODELS=True ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES=True \
  PYTHONPATH=. python examples/mediapipe_hands_video.py \
  input.mp4 tracked.mp4 --packages /path/to/converted/packages
```

The runner processes decoded frames in order through the Workflow block’s frame
pipeline, carrying one tracking session through the file. The silent H.264
video shows the 21 landmarks, predicted handedness, hand presence, frame number
and timestamp. The adjacent `tracked.jsonl` contains those measurements per
frame, including frames with zero hands. `prior_regions` counts the hand regions
carried into that frame.

For a reproducible single-hand trial, use the [TensorFlow.js ASL hand test clip](https://github.com/tensorflow/tfjs-models/blob/5082426025ff90167f3bb9ff52c222d82bb1225e/hand-pose-detection/test_data/asl_hand.25fps.mp4)
and add `--max-num-hands 1`. Once one hand is tracked, the palm detector can
skip subsequent frames until tracking loses the hand. Both confidence thresholds
use their model defaults of 0.50.

To compare two revisions, render the same input with the same options to
`before.mp4` and `after.mp4`. Stack the videos for synchronized playback:

```bash
ffmpeg -i before.mp4 -i after.mp4 -filter_complex hstack=inputs=2 \
  -an -c:v libx264 -pix_fmt yuv420p -movflags +faststart comparison.mp4
```

## Converting the Weights

`development/converters/convert_mediapipe_hands_tflite_to_onnx.py` converts the pinned `hand_landmarker.task` into the three model packages. It needs `tensorflow`, `tf2onnx` and `onnx`, which `inference-models` does not depend on at runtime.
