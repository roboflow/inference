# TriDet+ action recognition

A trained `tridetplus-videomaev2-vitb` package detects action instances in a
complete video. Submit a video URL or base64 payload to
`/infer/action_recognition` with the trained model ID. Each instance has a
class, confidence and inclusive source-frame indices. Instances can overlap.
The Action Recognition Model block in Workflows processes windows of incoming
frames. It rejects whole-video models, including TriDet+, even when the source
is a file. Use the HTTP endpoint or the Python file API for offline detection.

```python
from inference_models.models.tridetplus.model import TriDetPlus

model = TriDetPlus.from_pretrained("/path/to/package", device="cpu")
result = model.infer_video("clip.mp4", confidence=0.5)
for instance in result.predictions:
    print(instance.class_name, instance.start_frame_idx, instance.end_frame_idx)
print(result.source_fps, result.frame_count)
```

For local files, install the `video-decoding` extra alongside the Torch backend.
`infer_video` decodes frames one at a time and encodes overlapping clips in
small batches. It keeps timestamps and one feature vector per clip until the
video ends. The detector then scores the full timeline.

If you already have a constant-rate decoder, pass its RGB frame iterator
directly to `model.infer(frames, fps=source_fps)`. It reads the iterator once
and returns predictions at the end. To preserve the timing of a variable-rate
file, use `infer_video` with a package that sets `clock` to `"presentation"`.

The model declares its clip geometry and limits as
`model.video_sampling.dense_clips`. A server that decodes on the model's behalf
reads the same contract, so both paths cut identical clips.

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
  "frame_side": 224,
  "pooling": "mean_then_norm",
  "confidence": 0.5,
  "detector": {
    "levels": 6, "head_layers": 4, "bins": 16, "k": 1.5, "pad_to": 2304,
    "pre_nms_threshold": 0.001, "pre_nms_topk": 8000, "min_duration": 0.05,
    "sigma": 0.5, "min_score": 0.001, "max_segments": 8000
  }
}
```

Record the geometry used during training. Each clip contains `clip_frames`
consecutive source frames. A new clip starts every `stride_frames` frames.
The decoder stretches each frame to a square with side `frame_side` using the
recorded resize method. Version 1 packages that omit `frame_side` use 224 pixels.

Clip length must be an even integer from 2 through 256. Stride must be an
integer from 1 through the clip length. The side must be a positive multiple of
16 pixels. Each clip can contain up to 6,272 encoder tokens:
`(clip_frames / 2) × (frame_side / 16)²`. For other geometries, the encoder
uses trilinear interpolation of the native 16-frame, 224-pixel positional grid
with `align_corners=False`. Use this convention when training or exporting.

The readout averages all
final tokens and applies the trained layer normalization. Features round to
FP16 for storage. The detector runs in FP32. The encoder uses BF16 autocast on
CUDA devices that support it and FP32 otherwise.

The package field `clock` tells the file reader how to assign a time in seconds
to each frame. Both settings put the first frame at zero and use the same
frames in each clip.

- `"presentation"` uses the time when the video file says each frame appears,
  including any uneven gaps. Subtracting the first frame's timestamp expresses
  those times as seconds since the video began.
- `"frame_index"` assumes evenly spaced frames. At a reported 25 FPS, it
  assigns times of 0.00, 0.04, and 0.08 seconds to the first three frames,
  even if the file says the third frame appears at 0.10 seconds.

The detector predicts action boundaries as positions in the sequence of clip
embeddings. Each embedding represents the midpoint in time of its clip. If two
adjacent clip centers are at 0.32 and 0.48 seconds, a boundary halfway between
their embeddings maps to 0.40 seconds.

Class-wise Gaussian Soft-NMS runs in seconds
before clipping to the video duration and applying the user confidence threshold.
This multilabel mode preserves individual detections and disables segment voting.
For variable-rate clips, use source-frame indices to look up actual presentation
times. The reported average FPS alone does not determine those times.

## Input limits

The reader buffers one window of resized frames. The encoder handles up to two
clips per call through 1,568 tokens per clip, and one clip per call above that.
The detector runs once after the last frame. Shorter sequences are padded to
the recorded `pad_to` length for the detector; longer sequences round up to the
coarsest pyramid stride. This padding matters because the detector uses global
temporal statistics. Videos shorter than one clip yield an empty timeline.
A final incomplete encoder window is discarded. Detections are mapped back
to the full decoded timeline, including the trailing frames.

The detector accepts at most 4,096 feature steps. For each geometry, the runtime
also limits the clip count so the reader accepts at most 16,399 source frames,
including an incomplete trailing stride. A source frame can contain up to
8,847,360 pixels, and a vocabulary can contain up to 256 classes. The HTTP
server also enforces its configured video size and duration limits. A video
over the limit receives an error; the runtime does not return partial spans.
