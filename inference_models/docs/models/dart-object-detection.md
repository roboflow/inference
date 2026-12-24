# DART - Fixed-Class Zero-Shot Object Detection

DART (Detect Anything in Real Time) converts Meta's SAM3 into a fast, batched, fixed-class zero-shot object detector in pure PyTorch without requiring TensorRT or ONNX.

## Overview

Given a list of zero-shot class names at load time, `DARTHF` precomputes class text embeddings once and builds a stripped fixed-class detection graph:

- **Precomputed Class Embeddings** — Encodes all target class names once through the CLIP text encoder and precomputes the `Sam3DotProductScoring` text projections as frozen model buffers.
- **Stripped Detection Graph** — Drops the CLIP text encoder (by default when `classes` is supplied), `mask_decoder`, `geometry_encoder`, unused FPN upsampling levels (`4x`, `2x`, `0.5x`), and 5 unused auxiliary decoder scoring/box layers.
- **Batched Multi-Image × Multi-Class Forward Pass** — Runs the SAM3 ViT-H vision backbone once for the entire image batch `(B, 3, H, W)` and batches all `B * N` image-class pairs through the DETR encoder and decoder in a single forward pass (with optional `max_enc_dec_batch_size` chunking to bound peak VRAM).
- **Optional Speed Knobs** — Supports CUDA FP16/BF16 autocast, `torch.compile`, DART `shared_encoder=True` (1× DETR encoder per image + batched class decoders), and DART non-global ViT `skip_blocks` pruning.

## License

**SAM License**

DART wraps Meta's SAM3 weights (`facebook/sam3`), which are distributed under the SAM License.

Learn more: [SAM License](https://github.com/roboflow/inference/blob/main/inference_models/inference_models/models/dart/LICENSE.txt)

## Supported Variants

Checkpoints are loaded from Hugging Face Hub (cached locally under `MODEL_CACHE_DIR/huggingface`; requires accepting the SAM3 license on Hugging Face and setting `HUGGINGFACE_TOKEN` / `HF_TOKEN`):

| Inference Model ID | Hugging Face Checkpoint | Architecture |
|--------------------|-------------------------|--------------|
| `dart` / `dart/sam3` / `dart/sam3-base` | `facebook/sam3` | SAM3 ViT-H/14 + DETR encoder/decoder |

## Supported Backends

| Backend | Requirements |
|---------|--------------|
| `hugging-face` | `torch`, `transformers>=5.10.0` (`inference[transformers]`) |

## Usage Examples

### Using `get_model` (`inference`)

```python
import cv2
from inference.models.utils import get_model

# Returns a stripped fixed-class detector directly (text encoder already dropped)
model = get_model(
    "dart/sam3",
    classes=["person", "car", "bicycle", "dog"],
)

images = [cv2.imread("frame1.jpg"), cv2.imread("frame2.jpg")]
responses = model.infer(images, confidence=0.3)
```

### Using `DARTHF` directly (`inference_models`)

```python
import cv2
import supervision as sv
from inference_models.models.dart import DARTHF

model = DARTHF.from_pretrained(
    "facebook/sam3",
    classes=["person", "car", "bicycle", "dog"],
)
images = [cv2.imread("frame1.jpg"), cv2.imread("frame2.jpg")]

detections_list = model(images, confidence=0.3, iou_threshold=0.7)
sv_detections = detections_list[0].to_supervision()

annotator = sv.BoxAnnotator()
annotated = annotator.annotate(images[0].copy(), sv_detections)
cv2.imwrite("annotated.jpg", annotated)
```

### Reusing One Loaded Checkpoint Across Multiple Class Sets

```python
from inference.models.utils import get_model

base = get_model("dart/sam3", freeze_classes=False)
traffic_detector = base.export_fixed_class_detector(["car", "truck", "bicycle"])
warehouse_detector = base.export_fixed_class_detector(
    ["forklift", "pallet", "person"],
    release_source_text_encoder=True,
)
```

## Output Format

Returns: `List[Detections]` (one `Detections` object per image in batch) from `DARTHF`, or `List[ObjectDetectionInferenceResponse]` from `DART.infer(...)`.

- `model.class_names`: Ordered list of fixed class names matching `class_id` indices
- `model.is_fixed_class`: `True` when the text encoder has been dropped

## Performance Notes

- On an NVIDIA L4 GPU (1008px, FP16, `facebook/sam3`), `DARTHF` delivers **3.4x–4.0x** speedup over single-image per-class SAM3 for 4 classes and **5.6x–6.4x** for 8 classes (**1.5x–2.2x** over cached-vision SAM3), with mean IoU **0.992–0.998** (`P = 1.000`, `R = 0.969–1.000`) parity.
- For large batches or high class counts, set `max_enc_dec_batch_size` (e.g. `16`) to bound peak encoder/decoder VRAM.
- Set `shared_encoder=True` to run the DETR encoder once per image with a generic prompt (`"object"`) for additional speedup on many classes.

## Citation

```bibtex
@misc{turkcan2026detectrealtimesingleprompt,
  title={Detect Anything in Real Time: From Single-Prompt Segmentation to Multi-Class Detection},
  author={Mehmet Kerem Turkcan},
  year={2026},
  eprint={2603.11441},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2603.11441}
}
```
