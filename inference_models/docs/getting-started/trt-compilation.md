# TensorRT Compilation

TensorRT (TRT) is NVIDIA's high-performance deep learning inference optimizer and runtime library. It dramatically accelerates model inference on NVIDIA GPUs through layer fusion, precision calibration, and kernel auto-tuning.

## Why TensorRT?

TensorRT can provide **2-10x faster inference** compared to standard frameworks like PyTorch or ONNX Runtime, with lower latency and higher throughput. However, TensorRT compilation is complex:

- **Hardware-specific**: Engines must be compiled for a specific GPU architecture
- **Time-consuming**: Compilation can take 10-60 minutes per model
- **Technical expertise**: Requires understanding of precision modes, batch sizes, and optimization profiles
- **Version-sensitive**: TensorRT and CUDA versions must match between compilation and runtime

## How Roboflow Helps

Roboflow's platform and `inference-models` ecosystem simplify TensorRT deployment with three compilation options:

| Feature | Automatic Compilation (RF Cloud) | On-Demand Compilation (RF Cloud) | Local Compilation |
|---------|----------------------------------|----------------------------------|-------------------|
| **Availability** | Paid plans (new models) | Paid plans (existing models) | Early access program |
| **When to Use** | New models trained on the platform | Models created before auto-compilation | Any model, any GPU architecture |
| **GPU Support** | Roboflow platform GPUs | L4, T4, L40S | Any NVIDIA GPU |
| **Setup Required** | None (automatic) | CLI + workspace whitelisting | Early access enrollment |
| **Compilation Location** | Roboflow cloud (automatic) | Roboflow cloud (on-demand) | Your own hardware |
| **Best For** | New training workflows | Retroactive compilation | Custom GPU architectures |

### 1. Automatic Compilation After Training (Paid Plans)

For **new models on paid Roboflow plans**, TensorRT compilation happens automatically after training completes:

- ✅ **Automatic optimization** - Models are compiled immediately after training
- ✅ **GPU-specific engines** - Compiled for the GPU devices available on the Roboflow platform
- ✅ **Zero configuration** - No manual setup or compilation required
- ✅ **Production-ready** - Optimized engines ready for deployment

!!! note "New Models Only"
    Automatic compilation is enabled for **new models** trained on paid plans. For older models, use the on-demand compilation option below.

All models with TensorRT backend implementation are supported. See the [Models Overview](../models/index.md) page for the complete list of models with TRT backend support.

### 2. On-Demand Compilation on Roboflow Platform (Experimental)

For models created before automatic compilation was available, the `inference-cli` provides an on-demand compilation command that triggers TensorRT compilation jobs on Roboflow's cloud infrastructure.

- 🔄 **Compile existing models** - Retroactively compile models trained before auto-compilation
- ☁️ **Cloud-based** - Runs on Roboflow's infrastructure
- ⚠️ **Limited GPU support** - Restricted to GPU types available in Roboflow's cloud (L4, T4, L40S)

!!! warning "Limited GPU Support"
    On-demand compilation is limited to the GPU types available in Roboflow's cloud infrastructure (currently NVIDIA L4, T4, and L40S).

    This feature requires:

    - ✅ **Paid Roboflow account**
    - ✅ **Workspace whitelisting** - Contact Roboflow support to enable this feature for your workspace

See the [On-Demand Compilation](#on-demand-compilation-on-roboflow-platform) section below for detailed usage instructions.

### 3. Local Compilation CLI (Early Access)

For customers who need to compile models for **any NVIDIA GPU or Jetson device**, Roboflow offers a **local compilation CLI** that enables:

- 🔧 **Compile on any NVIDIA GPU** - Use your own hardware for TensorRT compilation
- 🎯 **Any GPU architecture** - Not limited to cloud-available devices
- ☁️ **Automatic artifact registration** - Compiled engines are uploaded to the Roboflow platform
- 🚀 **Seamless deployment** - `inference-models` automatically downloads and uses the compiled engines
- 🔒 **Compile once, deploy everywhere** - Share compiled models across your infrastructure

```bash
pip install inference-cli
inference enterprise inference-compiler compile-model \
    --model-id <project-id>/<version> \
    --api-key <your_api_key>
```

#### FP16 engines on TensorRT 11

TensorRT 11 removed the FP16 builder flag: an engine runs in the precision written in the ONNX graph. On TensorRT 11 the compiler converts the graph to FP16 before parsing it (with `onnxconverter-common`) and keeps the inputs and outputs in FP32. On TensorRT 10 it still uses the builder flag. The compiler stops with an error when the converted network has no FP16 layer.

#### Verifying compilation results

Pass `--verification-config <file.json>` to compare every compiled engine with the ONNX model it was built from. Both models run on the images from the file and their post-processed predictions are compared. When a result is outside the tolerance, the command fails and the engine is neither installed locally nor uploaded.

```json
{
  "images": ["https://example.com/image-1.jpg", "/data/images/image-2.jpg"],
  "tolerances": {
    "fp32": {
      "confidence_threshold": 0.4,
      "confidence_margin": 0.05,
      "min_box_iou": 0.95,
      "max_confidence_difference": 0.02,
      "min_matched_fraction": 1.0
    },
    "fp16": {
      "confidence_threshold": 0.4,
      "confidence_margin": 0.05,
      "min_box_iou": 0.9,
      "max_confidence_difference": 0.05,
      "min_matched_fraction": 1.0
    }
  }
}
```

`images` are URLs or local paths. A relative path is relative to the directory of the config file, not to the working directory, so the same file works in Python mode and in container mode. `tolerances` needs one object per compiled precision (`fp32` and `fp16`). No tolerance has a default: every field of the task's schema must be given. The values above are an example, not a recommendation.

| Task type | Tolerance fields |
|---|---|
| `object-detection` | `confidence_threshold`, `confidence_margin`, `min_box_iou`, `max_confidence_difference`, `min_matched_fraction` |
| `instance-segmentation` | object detection fields + `min_mask_iou` |
| `keypoint-detection` | object detection fields + `keypoint_confidence_threshold`, `max_keypoint_distance_px`, `max_keypoint_confidence_difference` |
| `classification` | `min_top_class_agreement`, `max_confidence_difference` |
| `multi-label-classification` | `max_confidence_difference` |
| `semantic-segmentation` | `min_pixel_agreement`, `min_class_iou` |

For detection-like tasks both models run with `confidence_threshold`. A prediction is *confident* when its confidence is at least `confidence_threshold + confidence_margin`; only confident predictions must have a counterpart, because a prediction just above the threshold can fall below it in the other model. Two predictions are the same object when they have the same class and box IoU of at least `min_box_iou`. `min_matched_fraction` is the lowest allowed share of confident predictions, of both models, that have a counterpart. The verification fails when neither model returns a confident prediction, so use images on which the model detects something.

For key point detection both models run with their own key point threshold switched off, so every key point comes back with its real position and confidence. A key point is compared when its confidence is at least `keypoint_confidence_threshold` in either model. Its distance must be at most `max_keypoint_distance_px` and its confidence difference at most `max_keypoint_confidence_difference`. The verification fails when no key point of a matched prediction is compared.

For semantic segmentation `min_pixel_agreement` is the lowest allowed share of pixels with the same class, per image. The largest class dominates that share: a model that returns only background still agrees on every background pixel. `min_class_iou` covers it. For each class that either model predicts, the IoU is the number of pixels both models give the class divided by the number of pixels either model gives it, counted over all images; the lowest class IoU must be at least `min_class_iou`.

Predictions that are not finite (NaN or infinity) fail the verification for every task type.

A model architecture can replace the default verifier of its task, with its own tolerance schema, through `register_predictions_verifier` in `inference_cli/lib/enterprise/inference_compiler/core/model_checks/registry.py`.

---

## On-Demand Compilation on Roboflow Platform

Detailed instructions for using the on-demand cloud compilation feature.

### Installation

Install the Roboflow CLI:

=== "uv"
    ```bash
    uv pip install inference-cli
    ```

=== "pip"
    ```bash
    pip install inference-cli
    ```

!!! tip "CLI included with inference"
    If you have `inference` installed, the CLI is already available.

### Basic Usage

Compile a model for specific GPU devices:

```bash
inference rf-cloud batch-processing trt-compile \
    --model-id <project-id>/<version> \
    --device nvidia-l4 \
    --device nvidia-t4
```

### Command Options

| Option | Description | Required |
|--------|-------------|----------|
| `--model-id`, `-m` | Model ID to compile (format: `workspace/project/version`) | ✅ Yes |
| `--device`, `-d` | Target GPU device(s) for compilation | ✅ Yes |
| `--job-id`, `-j` | Custom job identifier (auto-generated if not provided) | ❌ No |
| `--notifications-url` | Webhook URL for job completion notifications | ❌ No |
| `--api-key` | Roboflow API key (uses `ROBOFLOW_API_KEY` env var if not provided) | ❌ No |

### Supported Devices

Currently supported compilation targets:

- `nvidia-l4` - NVIDIA L4 GPU
- `nvidia-t4` - NVIDIA T4 GPU
- `nvidia-l40s` - NVIDIA L40S GPU

### Example: Compile for Multiple Devices

```bash
# Set your API key
export ROBOFLOW_API_KEY="your_api_key_here"

# Compile model for L4, T4, and L40S GPUs
inference rf-cloud batch-processing trt-compile \
    --model-id <project-id>/<version> \
    --device nvidia-l4 \
    --device nvidia-t4 \
    --device nvidia-l40s \
    --job-id my-trt-compilation-job
```

### Monitoring Compilation Jobs

Check the status of your compilation job:

```bash
# List all batch jobs
inference rf-cloud batch-processing list-jobs

# Get details of a specific job
inference rf-cloud batch-processing job-details --job-id my-trt-compilation-job

# View job logs
inference rf-cloud batch-processing logs --job-id my-trt-compilation-job
```

### Using Compiled Models

Once compilation completes, the TensorRT engine is automatically available when loading your model:

```python
from inference_models import AutoModel

# TRT backend is used automatically when a compiled engine is available
model = AutoModel.from_pretrained(
    "<project-id>/<version>",
    api_key="your_api_key"
)

# Runs on the optimized TensorRT engine
results = model(image)
```

---

## Getting Access

To use TRT compilation via the CLI (options 2 and 3):

1. **Upgrade to a paid plan** - Visit [Roboflow Pricing](https://roboflow.com/pricing)
2. **Contact support** - Email support@roboflow.com to request access for your workspace
3. **Provide your workspace ID** - Include your workspace name in the request

## Best Practices

1. **Compile on your deployment hardware** - TRT engines are not portable across GPU architectures, so compile on the same hardware (or same compute capability) you will use in production
2. **Validate accuracy** - Verify that the TRT model's output matches your ONNX or PyTorch baseline before deploying
3. **Plan for compilation time** - Large models can take 30-60 minutes to compile

## Learn More

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [Roboflow Inference CLI](../../inference_helpers/inference_cli.md)
- [Models Overview](../models/index.md)

