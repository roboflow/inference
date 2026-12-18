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
`infer_video` applies the video's display rotation before resizing each frame.
It decodes frames one at a time and encodes overlapping clips in small batches.
It keeps timestamps and one feature vector per clip until the video ends.
The detector then scores the full timeline.

If you already have a constant-rate decoder, pass its RGB frame iterator
in display orientation to `model.infer(frames, fps=source_fps)`. It reads the iterator once
and returns predictions at the end. To preserve the timing of a variable-rate
file, use `infer_video`.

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
  "normalization": "imagenet",
  "clip_frames": 16,
  "stride_frames": 4,
  "frame_side": 224,
  "pooling": "mean_then_norm",
  "confidence": 0.5,
  "detector": {
    "levels": 6, "head_layers": 4, "bins": 16,
    "pre_nms_threshold": 0.001, "pre_nms_topk": 8000, "min_duration": 0.05,
    "sigma": 0.5, "min_score": 0.001, "max_segments": 8000
  }
}
```

By default the encoder reads every frame. If training used a fixed sampling rate,
record it in `sample_fps`. At each sampling time the reader uses the first frame
at or after that time, or the last frame if the video ends first. Each clip contains
`clip_frames` frames from that sequence. A new clip starts every `stride_frames`
frames. Predictions always refer to frames in the original video.
The package must specify `frame_side` in pixels. The decoder stretches each frame
to a square of that size using the recorded resize method.

Clip length must be an even integer from 2 through 256. Stride must be an
integer from 1 through the clip length. The square side must be between 64 and
1080 pixels and divisible by 16. Each clip can contain up to 81,920 encoder tokens:
`(clip_frames / 2) × (frame_side / 16)²`. For other geometries, the encoder
uses trilinear interpolation of the native 16-frame, 224-pixel positional grid
with `align_corners=False`. Use this convention when training or exporting.

The readout averages all
final tokens and applies the trained layer normalization. Features round to
FP16 for storage. The detector runs in FP32. On CUDA, the encoder uses BF16
on Ampere and newer GPUs and FP16 on older GPUs such as the T4.
The encoder uses FP32 on the CPU.

For files, the reader gets playback times from the video and treats the first
frame as time zero. For an RGB frame iterator, it calculates each frame time
from its index and the constant FPS supplied by the caller.

The detector keeps 768 channels at every level of its temporal pyramid.
Each coarser level doubles the time between positions. At each candidate position,
the model predicts a distance and a spread for each boundary of the action.
It combines these Gaussian scores with the nearby start and end scores for that class.
The weighted mean gives the location of each boundary in the sequence of clip embeddings.
Each embedding represents the midpoint in time of its clip. If two
adjacent clip centers are at 0.32 and 0.48 seconds, a boundary halfway between
their embeddings maps to 0.40 seconds.

If two predictions have the same action label, TriDet+ compares their start
and end times. The more they overlap, the more it lowers the score of the
weaker prediction. Predictions with different labels can overlap without
affecting each other's scores.

TriDet+ then trims each interval to the video boundaries and drops predictions
whose adjusted scores fall below the confidence threshold. If both predictions
survive, each keeps its own start and end.

For variable-rate clips, use source-frame indices to look up actual presentation
times. The reported average FPS alone does not determine those times.

## Input limits

The reader buffers one window of resized frames. The encoder handles up to two
clips per call through 1,568 tokens per clip, and one clip per call above that.
The detector runs once after the last frame. It pads the sequence to the next
multiple of `2 ** (levels - 1)` only when needed. With six levels, 33 windows
require 64 positions and 64 windows need no padding. GroupNorm excludes padded
positions from its statistics.
Videos shorter than one clip yield an empty timeline.
A final incomplete encoder window is discarded. Detections are mapped back
to the full decoded timeline, including the trailing frames.

The detector accepts at most 4,096 feature steps. For each geometry, the runtime
also limits the clip count so the reader accepts at most 16,399 source frames,
including an incomplete trailing stride. A source frame can contain up to
8,847,360 pixels, and a vocabulary can contain up to 256 classes. The HTTP
server also enforces its configured video size and duration limits. A video
over the limit receives an error; the runtime does not return partial spans.
