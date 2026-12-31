# ViTPose - Keypoint Detection

ViTPose (and ViTPose++) is a Vision Transformer-based top-down human pose estimation model. It predicts 17 COCO human body keypoints from person bounding boxes and is known for high pose accuracy in crowded and occluded scenes.

## Overview

`ViTPoseHF` implements a two-stage keypoint detection pipeline:

- **Stage 1 (Person Detection)** — Runs an `inference_models` object detector (`rfdetr-large` by default, auto-negotiated via `AutoModel`) to localize people in each frame, dynamically resolving the `"person"` class index from the detector's `class_names`.
- **Stage 2 (Pose Estimation)** — Runs Hugging Face `VitPoseForPoseEstimation` + `VitPoseImageProcessor` on detected person crops to predict 17 COCO keypoints.
- **ViTPose++ MoE Support** — Automatically detects Mixture-of-Experts checkpoints (`backbone_config.num_experts > 1`) and routes inference with `dataset_index` (default `0` for COCO human pose).
- **Flexible Inputs** — Accepts optional per-call `boxes` overrides (skipping stage 1), a custom `detector_model` / `detector_model_id`, or `detector_model_id=None` for full-image single-person fallback.

## License

**Apache 2.0**

ViTPose is released under the Apache 2.0 license, allowing both commercial and non-commercial use.

Learn more: [Apache 2.0 License](https://github.com/roboflow/inference/blob/main/inference_models/inference_models/models/vitpose/LICENSE.txt)

## Supported Variants

Checkpoints are loaded from Hugging Face Hub (cached locally under `MODEL_CACHE_DIR/huggingface`, with no Roboflow API key required):

| Inference Model ID | Hugging Face Checkpoint | Architecture |
|--------------------|-------------------------|--------------|
| `vitpose` / `vitpose/base-simple` | `usyd-community/vitpose-base-simple` | ViTPose Base (simple decoder) |
| `vitpose/base` | `usyd-community/vitpose-base` | ViTPose Base |
| `vitpose/plus-small` | `usyd-community/vitpose-plus-small` | ViTPose++ Small (MoE) |
| `vitpose/plus-base` | `usyd-community/vitpose-plus-base` | ViTPose++ Base (MoE) |
| `vitpose/plus-large` | `usyd-community/vitpose-plus-large` | ViTPose++ Large (MoE) |
| `vitpose/plus-huge` | `usyd-community/vitpose-plus-huge` | ViTPose++ Huge (MoE) |

**COCO Keypoints (17)**: nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle

## Supported Backends

| Backend | Requirements |
|---------|--------------|
| `hugging-face` | `torch`, `transformers>=4.57.3` (`inference[transformers]`) |

## Usage Examples

### Using `ViTPoseHF` directly (`inference_models`)

```python
import cv2
import supervision as sv
from inference_models.models.vitpose import ViTPoseHF

model = ViTPoseHF.from_pretrained("usyd-community/vitpose-base-simple")
image = cv2.imread("path/to/image.jpg")

key_points_list, detections_list = model(image, confidence=0.4)
key_points = key_points_list[0].to_supervision()

vertex_annotator = sv.VertexAnnotator()
edge_annotator = sv.EdgeAnnotator(
    edges=[(a + 1, b + 1) for a, b in model.skeletons[0]]
)
annotated = edge_annotator.annotate(image.copy(), key_points)
annotated = vertex_annotator.annotate(annotated, key_points)
cv2.imwrite("annotated.jpg", annotated)
```

### Passing External Person Boxes (Skip Stage-1 Detection)

```python
# Supply xyxy person boxes per image (e.g. from an upstream SAHI or custom detector)
boxes = [[[100.0, 50.0, 300.0, 420.0]]]
key_points_list, detections_list = model(image, boxes=boxes)
```

### Using with `InferencePipeline` (`inference`)

```python
from inference import InferencePipeline


def on_prediction(predictions, video_frame):
    print(f"Detected {len(predictions['predictions'])} person(s)")


pipeline = InferencePipeline.init(
    model_id="vitpose/base-simple",  # or "vitpose/plus-base", etc.
    video_reference=0,
    on_prediction=on_prediction,
)
pipeline.start()
pipeline.join()
```

## Performance Notes

- Because ViTPose is a two-stage top-down model, inference latency scales with the number of detected people in the frame (stage-1 `rfdetr-large` + stage-2 per-person ViTPose crops).
- For higher throughput on latency-sensitive streams, pass a smaller stage-1 detector (for example `detector_model_id="rfdetr-nano"` or `"rfdetr-small"`) or run on CUDA.

## Output Format

Returns: `Tuple[List[KeyPoints], Optional[List[Detections]]]` (one element per image in batch).

- `model.class_names`: `["person"]`
- `model.key_points_classes`: 17 COCO keypoint names for class `0` (`person`)
- `model.skeletons`: 0-based `(start_idx, end_idx)` COCO skeleton edges (convert to 1-based when passing explicitly to `supervision>=0.29` `EdgeAnnotator`, or omit `edges` for built-in COCO auto-detection)

## Citation

```bibtex
@inproceedings{xu2022vitpose,
  title={ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation},
  author={Xu, Yufei and Zhang, Jing and Zhang, Qiming and Tao, Dacheng},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2022}
}

@article{xu2023vitpose++,
  title={ViTPose++: Vision Transformer for Generic Body Pose Estimation},
  author={Xu, Yufei and Zhang, Jing and Zhang, Qiming and Tao, Dacheng},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)},
  year={2023}
}
```
