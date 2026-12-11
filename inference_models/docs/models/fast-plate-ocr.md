# FastPlateOCR - License Plate Recognition

FastPlateOCR reads the characters of a cropped license plate. The v2 global models use a Compact Convolutional Transformer (CCT) trained on Latin-alphabet plates from more than 60 countries, and also predict the plate's region (country).

## Overview

**Resources**: [fast-plate-ocr GitHub Repository](https://github.com/ankandrew/fast-plate-ocr)

Key features:

- **Small and fast** - `xs` (about 3 MB) and `s` (about 5 MB) ONNX graphs with a fixed 64×128 RGB input
- **Fixed-slot decoding** - Ten character slots and no CTC; trailing pad characters are stripped
- **Region head** - Optional country/region prediction with probability
- **ONNX and TensorRT backends** - Both backends share the same pre-processing and decoding

## Models

### Pre-trained Model IDs

Pre-trained FastPlateOCR models are registered on the Roboflow platform and **require a Roboflow API key**.

| Model ID | Task | Description |
|---|---|---|
| `fast-plate-ocr/xs-v2-global` | `text-only-ocr` | CCT XS v2, global plates, 3.34 MB ONNX |
| `fast-plate-ocr/s-v2-global` | `text-only-ocr` | CCT S v2, global plates, 5.26 MB ONNX |

Inputs must be plate crops, for example from a license plate detector. The model does not localize plates.

## License

**MIT**

!!! info "Open Source License"
    The FastPlateOCR code and the pretrained weights are released by the upstream author under the MIT License. Model packages carry the upstream notice in `LICENSE.txt`.

## Usage

```python
import cv2

from inference_models import AutoModel

model = AutoModel.from_pretrained(
    "fast-plate-ocr/xs-v2-global", api_key="your_roboflow_api_key"
)

crops = [cv2.imread("plate_1.jpg"), cv2.imread("plate_2.jpg")]

# One plate string per crop, in input order
print(model.infer(crops))  # e.g. ['AB123CD', '7XK4421']

# Structured reads with per-slot confidence and region
reads = model.recognize_plates(crops, return_region=True, return_confidence=True)
print(reads[0])
# e.g. {'result': 'AB123CD', 'char_probs': [0.99, ..., 0.99], 'region': 'Italy', 'region_prob': 0.97}
```

### `recognize_plates` output

`recognize_plates(images, *, return_region=False, return_confidence=False, remove_pad_char=True)` returns one JSON-ready dict per crop with the fields of the upstream `PlatePrediction`:

| Key | Value |
|---|---|
| `result` | Decoded plate text. Trailing pad characters are stripped unless `remove_pad_char=False`. Repeated characters are kept. |
| `char_probs` | With `return_confidence=True`, the top probability of each of the ten slots, including stripped padding; otherwise `None`. |
| `region` | With `return_region=True`, the predicted region label; otherwise `None`. |
| `region_prob` | With both `return_region=True` and `return_confidence=True`, the region probability; otherwise `None`. |

Requesting a region from a package without a region head raises `ModelInputError`.

### Input contract

Both backends accept `np.ndarray` (`bgr` assumed; `HW`, `HWC` or an `NHWC` batch), `torch.Tensor` (`rgb` assumed; `HW`, `CHW` or `BCHW`), or lists of either. Pass `input_color_format` to override the channel order. Floating-point images are read on the `[0, 255]` scale. Every crop is resized on the host with OpenCV, exactly as the upstream library does, before the `uint8` NHWC batch is sent to ONNX Runtime or TensorRT. An empty list returns an empty list.

### Model packages

`from_pretrained` also accepts a local package directory:

| Backend | Files |
|---|---|
| ONNX | `weights.onnx` (unmodified upstream graph), `plate_config.yaml` (unmodified upstream config), `LICENSE.txt` |
| TensorRT | `engine.plan`, `plate_config.yaml`, `LICENSE.txt`, optional `trt_config.json` |

By default, auto-negotiation loads only FP32 packages for this model: the device's FP32 TensorRT engine if there is one, otherwise the FP32 ONNX package. Pass `quantization="fp16"` or a `model_package_id` to load an FP16 engine. The ONNX package's default TensorRT provider options also set `trt_fp16_enable=False`; pass `("TensorrtExecutionProvider", {...})` with your own options to change that.

Without `trt_config.json`, TensorRT batch limits are read from the engine's first optimization profile. Outputs are bound by name (`plate`, `region`).

## Accuracy

Given identical input pixels, the ONNX backend returns the same strings and regions as the upstream `fast_plate_ocr.LicensePlateRecognizer`. Probabilities differ only by ONNX Runtime floating-point noise. The resize step uses the installed OpenCV, so different OpenCV releases can change individual pixels by one intensity level.
