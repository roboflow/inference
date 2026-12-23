# Models Overview

The `inference-models` library supports a wide range of computer vision models across multiple tasks and backends.

## Supported Tasks

- **Object Detection**: Detect and localize objects in images
- **Instance Segmentation**: Detect objects with pixel-level masks
- **Semantic Segmentation**: Classify every pixel in an image
- **Oriented Object Detection**: Detect rotated boxes, with the front of classes that have one
- **Keypoint Detection**: Detect objects with keypoints
- **Classification**: Classify entire images or image regions
- **Embeddings**: Generate vector representations for images and text
- **OCR & Document Parsing**: Extract text and structure from documents
- **Interactive Segmentation**: Interactive and automatic segmentation
- **Vision-Language Models**: Multi-modal understanding and generation
- **Action Recognition**: Identify actions and their frame ranges in videos
- **Depth Estimation**: Predict depth maps from images
- **Specialized**: Gaze detection, face detection, and more

## Model Catalog

**Legend:** ✅ Available | ❌ Not available | 🔑 Requires API key | 📤 Upload only

**Self-hosted commercial license:** Enterprise add-on means a commercial license for self-hosted deployment is available as an add-on, not included with Enterprise by default. Without that add-on, self-hosted deployment follows the model license, so an AGPL-3.0 model must be used under AGPL-3.0. Those same models include a commercial license for every user on [Roboflow Cloud products](https://docs.roboflow.com/deployment/roboflow-cloud/serverless-api). N/A means that license already allows commercial use. ❌ means Roboflow does not offer a commercial license for that model.

### Object Detection

| Model                                   | Backends | License    | Self-hosted commercial license | Pre-trained Weights | Trainable at RF |
|-----------------------------------------|--------|------------|-------------------------------|---------------------|----------------|
| [RF-DETR](rfdetr-object-detection.md)   | `torch`, `onnx`, `trt`, `coreml` | Apache 2.0 | N/A | ✅ | ✅ |
| [YOLOv5](yolov5-object-detection.md)    | `onnx` | AGPL-3.0   | Enterprise add-on | ❌ | 📤 |
| [YOLOv8](yolov8-object-detection.md)    | `onnx`, `torch-script`, `trt` | AGPL-3.0   | Enterprise add-on | ✅ | ✅ |
| [YOLOv9](yolov9-object-detection.md)    | `onnx`, `torch-script`, `trt` | GPL-3.0    | ❌ | ❌ | 📤 |
| [YOLOv10](yolov10-object-detection.md)  | `onnx`, `trt` | AGPL-3.0   | Enterprise add-on | ✅ | 📤 |
| [YOLOv11](yolov11-object-detection.md)  | `onnx`, `torch-script`, `trt` | AGPL-3.0   | Enterprise add-on | ✅ | ✅ |
| [YOLOv12](yolov12-object-detection.md)  | `onnx`, `torch-script`, `trt` | AGPL-3.0   | Enterprise add-on | ❌ | ✅ |
| [YOLO-NAS](yolonas-object-detection.md) | `onnx`, `trt` | Apache 2.0 | N/A | ✅ | ✅ |
| [Grounding DINO](grounding-dino.md)     | `torch` | Apache 2.0 | N/A | 🔑 | ❌ |
| [OWLv2](owlv2.md)                       | `hugging-face` | Apache 2.0 | N/A | 🔑 | ❌ |
| [Roboflow Instant](roboflow-instant-object-detection.md)           | `hugging-face` | Roboflow   | Enterprise add-on | ❌ | ✅ |

### Instance Segmentation

| Model | Backends | License | Self-hosted commercial license | Pre-trained Weights | Trainable at RF |
|-------|--------|---------|-------------------------------|---------------------|-----------------|
| [RF-DETR Seg](rfdetr-instance-segmentation.md) | `torch`, `coreml` | Apache 2.0 | N/A | ✅ | ✅ |
| [YOLOv5 Seg](yolov5-instance-segmentation.md) | `onnx` | AGPL-3.0 | Enterprise add-on | ❌ | ✅ |
| [YOLOv7 Seg](yolov7-instance-segmentation.md) | `onnx` | AGPL-3.0 | ❌ | ❌ | ✅ |
| [YOLOv8 Seg](yolov8-instance-segmentation.md) | `onnx`, `torch-script`, `trt` | AGPL-3.0 | Enterprise add-on | ✅ | ✅ |
| [YOLOv11 Seg](yolov11-instance-segmentation.md) | `onnx`, `torch-script`, `trt` | AGPL-3.0 | Enterprise add-on | ✅ | ✅ |
| [YOLACT](yolact-instance-segmentation.md) | `onnx` | MIT | N/A | ❌ | ✅ |

### Oriented Object Detection

| Model | Backends | License | Self-hosted commercial license | Pre-trained Weights | Trainable at RF |
|-------|--------|---------|-------------------------------|---------------------|-----------------|
| [RF-DETR Oriented](rfdetr-oriented-object-detection.md) | `onnx`, `trt` | Platform Model License 1.0 | N/A | ❌ | ✅ |

### Keypoint Detection

| Model | Backends | License | Self-hosted commercial license | Pre-trained Weights | Trainable at RF |
|-------|--------|---------|-------------------------------|---------------------|-----------------|
| [RF-DETR Keypoint](rfdetr-keypoint-detection.md) | `onnx`, `trt` | Apache 2.0 | N/A | ✅ | ✅ |
| [YOLOv8 Keypoint](yolov8-keypoint-detection.md) | `onnx`, `torch-script`, `trt` | AGPL-3.0 | Enterprise add-on | ✅ | ✅ |
| [YOLOv11 Keypoint](yolov11-keypoint-detection.md) | `onnx`, `torch-script`, `trt` | AGPL-3.0 | Enterprise add-on | ✅ | ✅ |
| [YOLO26 Keypoint](yolo26-keypoint-detection.md) | `onnx`, `torch-script`, `trt` | AGPL-3.0 | Enterprise add-on | ✅ | ✅ |
| [ViTPose Keypoint](vitpose-keypoint-detection.md) | `hugging-face` | Apache 2.0 | N/A | 🚧 registration pending (HF Hub supported) | ❌ |

### Classification

| Model | Backends | License | Self-hosted commercial license | Pre-trained Weights | Trainable at RF |
|-------|----------|---------|-------------------------------|---------------------|-----------------|
| [ResNet](resnet-classification.md) | `torch`, `onnx`, `trt` | Apache 2.0 | N/A | ✅ | ✅ |
| [ConvNeXt](convnext-classification.md) | `torch`, `onnx`, `trt` | Apache 2.0 | N/A | ❌ | ✅ |
| [ViT](vit-classification.md) | `torch` | Apache 2.0 | N/A | ✅ | ✅ |
| [DINOv3](dinov3-classification.md) | `torch` | Meta DINO | N/A | ❌ | ✅ |
| [YOLOv8 Cls](yolov8-classification.md) | `onnx`, `trt` | AGPL-3.0 | Enterprise add-on | ✅ | ✅ |
| [PatchCore](patchcore-anomaly-detection.md) | `torch` | Apache 2.0 | N/A | ❌ | ✅ |
| [FoundAD](foundad-anomaly-detection.md) | `torch` | MIT, Meta DINO | N/A | ❌ | ✅ |

### Embeddings

| Model | Backends | License | Self-hosted commercial license | Pre-trained Weights | Trainable at RF |
|-------|----------|---------|-------------------------------|---------------------|-----------------|
| [CLIP](clip.md) | `torch`, `onnx` | MIT | N/A | ✅ | ❌ |
| [Perception Encoder](perception-encoder.md) | `torch` | FAIR Noncommercial | ❌ | ✅ | ❌ |
| [DINOv2, DINOv3, SigLIP2](pretrained-image-embeddings.md) | `onnx` | Apache 2.0, Meta DINO | N/A | ✅ | ❌ |

### Semantic Segmentation

| Model | Backends | License | Self-hosted commercial license | Pre-trained Weights | Trainable at RF |
|-------|----------|---------|-------------------------------|---------------------|-----------------|
| [YOLO26 Sem](yolo26-semantic-segmentation.md) | `onnx`, `torch-script`, `trt` | AGPL-3.0 | Enterprise add-on | ✅ | ✅ |
| [DeepLabV3+](deeplabv3plus.md) | `torch`, `onnx`, `trt` | MIT | N/A | ❌ | ✅ |

### OCR & Document Parsing

| Model | Backends | License | Self-hosted commercial license | Pre-trained Weights | Trainable at RF |
|-------|----------|---------|-------------------------------|---------------------|-----------------|
| [DocTR](doctr.md) | `torch` | Apache 2.0 | N/A | 🔑 | ❌ |
| [EasyOCR](easyocr.md) | `torch` | Apache 2.0 | N/A | 🔑 | ❌ |
| [TrOCR](trocr.md) | `hugging-face` | MIT | N/A | 🔑 | ❌ |
| [GLM-OCR](glm-ocr.md) | `torch` | MIT | N/A | 🔑 | ❌ |
| [PP-OCRv6](pp-ocrv6.md) | `onnx` | Apache 2.0 | N/A | 🔑 | ❌ |
| [FastPlateOCR](fast-plate-ocr.md) | `onnx`, `trt` | MIT | N/A | 🔑 | ❌ |

### Interactive Segmentation

| Model | Backends | License | Self-hosted commercial license | Pre-trained Weights | Trainable at RF |
|-------|----------|---------|-------------------------------|---------------------|-----------------|
| [SAM](sam-interactive-segmentation.md) | `torch` | Apache 2.0 | N/A | 🔑 | ❌ |
| [SAM2](sam2-interactive-segmentation.md) | `torch` | Apache 2.0 | N/A | 🔑 | ❌ |
| [SAM2 RT](sam2-rt-video-tracking.md) | `torch` | Apache 2.0 | N/A | ✅ | ❌ |
| [SAM3 Video](sam3-video-concept-tracking.md) | `hugging-face` | SAM License | N/A | 🔑 | ❌ |

### Vision-Language Models

| Model | Backends | License | Self-hosted commercial license | Pre-trained Weights | Trainable at RF |
|-------|----------|---------|-------------------------------|---------------------|-----------------|
| [Florence-2](florence2.md) | `torch` | MIT | N/A                           | ✅ | ✅ |
| [Mage-VL](mage-vl.md) | `torch` | Apache 2.0 | N/A                           | 🚧 registration pending | ❌ |
| [PaliGemma](paligemma.md) | `torch` | Gemma License | N/A                           | ✅ | ✅ |
| [Qwen2.5-VL](qwen25vl.md) | `torch` | Apache 2.0 | N/A                           | ✅ | ✅ |
| [Qwen3-VL](qwen3vl.md) | `torch` | Apache 2.0 | N/A                           | ✅ | ✅ |
| [Qwen3.5](qwen35.md) | `torch` | Apache 2.0 | N/A                           | ✅ | ✅ |
| [Qwen3.8](qwen38.md) | `torch` | Apache 2.0 | N/A                           | ✅ | ✅ |
| [SmolVLM](smolvlm.md) | `torch` | Apache 2.0 | N/A                           | ✅ | ✅ |
| [Moondream2](moondream2.md) | `torch` | Apache 2.0 | N/A                           | ✅ | ❌ |
| [Cosmos 3 Edge](cosmos3.md) | `torch` | OpenMDW 1.1 | N/A                           | ✅ | ✅ |
| [Gemma 4](gemma4.md) | `hugging-face` | Gemma License | N/A                           | ✅ | ❌  |

### Action Recognition

| Model | Backends | License | Self-hosted commercial license | Pre-trained Weights | Trainable at RF |
|-------|----------|---------|-------------------------------|---------------------|-----------------|
| [V-JEPA 2.1](vjepa2-1-action-recognition.md) | `torch` | MIT | N/A | ❌ | ✅ |

V-JEPA loads your trained Roboflow package, not a public pretrained model ID.

### Depth Estimation

| Model | Backends | License | Self-hosted commercial license | Pre-trained Weights | Trainable at RF |
|-------|----------|---------|-------------------------------|---------------------|-----------------|
| [YOLO26 Depth](yolo26-depth-estimation.md) | `onnx`, `torch-script`, `trt` | AGPL-3.0 | Enterprise add-on | ✅ | ❌ |
| [Depth Anything V2](depth-anything-v2.md) | `torch` | Apache 2.0 | N/A | 🔑 | ❌ |
| [Depth Anything V3](depth-anything-v3.md) | `torch` | Apache 2.0 | N/A | 🔑 | ❌ |

### Specialized Models

| Model | Backends | License | Self-hosted commercial license | Pre-trained Weights | Trainable at RF |
|-------|----------|---------|-------------------------------|---------------------|-----------------|
| [L2CS](l2cs.md) | `torch` | MIT | N/A | ✅ | ❌ |



## Next Steps

- Browse individual model pages for detailed documentation
- See [Quick Overview](../getting-started/overview.md) for usage examples
- Check [Installation Guide](../getting-started/installation.md) for backend setup
