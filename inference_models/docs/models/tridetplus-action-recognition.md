# TriDet+ action recognition

A trained `tridetplus-videomaev2-vitb` package detects action instances in a
complete video. Submit a video URL or base64 payload to
`/infer/action_recognition` with the trained model ID. Each instance has a
class, confidence and inclusive source-frame indices. Instances can overlap.
The streaming workflow requires a different model because the detector needs
the end of the video.

```python
from inference_models.models.tridetplus.model import TriDetPlus

model = TriDetPlus.from_pretrained("/path/to/package", device="cpu")
result = model.infer_video("clip.mp4", confidence=0.5)
for instance in result.predictions:
    print(instance.class_name, instance.start_frame_idx, instance.end_frame_idx)
print(result.source_fps, result.frame_count)
```

For local file decoding, install the `video-decoding` extra alongside the Torch
backend. Direct calls to `infer(frames, fps=...)` take a complete sequence of
RGB source frames at a constant frame rate. Use the file API for variable-rate
videos and for inputs too large to keep in memory.

The model declares its clip geometry and limits as
`model.video_sampling.dense_clips`. A server that decodes on the model's behalf
reads the same contract, so both paths cut identical clips.

In the `inference` server, set `TRIDETPLUS_ENABLED=False` to stop serving this
architecture.

## Model package, version 1

- `model.safetensors` contains the complete encoder and detector state under
  `encoder.` and `detector.`. Encoder keys are the state of a `transformers`
  `VideoMAEForVideoClassification` built without a classifier: the network under
  `encoder.videomae.` and the pooled norm under `encoder.fc_norm.`. Query, key
  and value weights are separate matrices, and the key bias is zero. Detector
  keys use the names and shapes of the shipped PyTorch module. The loader checks
  all keys and shapes. Frozen and fine-tuned encoders use the same format.
- `class_names.txt` contains one unique nonempty class name per line in output
  channel order. The first line has class ID zero.
- `inference_config.json` describes the trained architecture and readout.
  A compatible example follows.

```json
{
  "schema_version": 1,
  "architecture": "tridetplus-videomaev2-vitb",
  "resize": "tensor_bilinear_noaa",
  "clock": "presentation",
  "normalization": "imagenet",
  "clip_frames": 16,
  "stride_frames": 4,
  "pooling": "mean_then_norm",
  "confidence": 0.5,
  "detector": {
    "levels": 6, "head_layers": 4, "bins": 16, "k": 1.5, "pad_to": 2304,
    "pre_nms_threshold": 0.001, "pre_nms_topk": 8000, "min_duration": 0.05,
    "sigma": 0.5, "min_score": 0.001, "max_segments": 8000
  }
}
```

The decoder stretches each frame to 224 × 224 using the recorded bilinear
resize (`tensor_bilinear_noaa` or `pil_bilinear`). VideoMAEv2 encodes 16
consecutive frames at a stride of four native frames. The readout averages all
final tokens and applies the trained layer normalization. Features round to
FP16 for storage. The detector runs in FP32. The encoder uses BF16 autocast on
CUDA devices that support it and FP32 otherwise.

The detector uses the center of each observed window to map fractional feature
coordinates to seconds. The `presentation` clock uses decoded timestamps after
subtracting the first timestamp. The `frame_index` clock uses the source frame
index divided by the reported FPS. Class-wise Gaussian Soft-NMS runs in seconds
before clipping to the video duration and applying the user confidence threshold.
This multilabel mode preserves individual detections and disables segment voting.
For variable-rate clips, use source-frame indices to look up actual presentation
times. The reported average FPS alone does not determine those times.

## Input limits

The reader keeps 16 resized frames and encodes at most two windows at once.
The detector runs once after the last frame. Shorter sequences are padded to
the recorded `pad_to` length for the detector; longer sequences round up to the
coarsest pyramid stride. This padding matters because the detector uses global
temporal statistics. Videos shorter than 16 frames yield an empty timeline.
A final incomplete encoder window is discarded. Detections are mapped back
to the full decoded timeline, including the trailing frames.

The runtime limits a video to 4,096 feature steps (16,399 source frames), a
source frame to 8,847,360 pixels, and a vocabulary to 256 classes. The HTTP
server also enforces its configured video size and duration limits. A video
over the limit receives an error; the runtime does not return partial spans.
