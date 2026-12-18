# Action Recognition alerts and counts

Use **Action Recognition Model v3** with a sliding-window model and a video
stream. Keep `predictions` connected to Action Recognition Visualization for
the running timeline. Choose one of the two other outputs for downstream work.

| Goal | Output | When it arrives |
| --- | --- | --- |
| Notify an operator of a possible camera handoff | `new_actions` | On the frame that first adds a range to the timeline. The model must run before you receive an alert. |
| Count handoffs or save their final frame bounds | `completed_actions` | Usually about one model window after the range ends. A pending background call can add delay. |

Both outputs are lists of `action_recognition_prediction` ranges and can be
empty. A range can grow without another early alert. If two ranges first
appear on different frames and a later window joins them, you can receive
**two alerts for one completed range**. Conversely, adjacent handoffs can
merge into one range. Neither output guarantees one notification per
physical cut.

## Classify each tracked object

1. Connect detections to a tracker such as Byte Tracker.
2. Pass the original video frames and the tracker's `tracked_detections` to
   **Dynamic Crop v3** (`roboflow_core/dynamic_crop@v3`).
3. Feed `$steps.crop.crops` to **Action Recognition Model v3**, using the
   actual step name in place of `crop`.

Dynamic Crop v3 keeps the source frame number, time and frame rate on each
tracked crop. For example, `camera | crop: track:0` and
`camera | crop: track:12` accumulate separate windows even when the order
of detections changes. The detection ID still identifies the individual
crop. Missing, `-1` and non-finite tracker IDs leave crops independent.
Dynamic Crop v1 and v2 continue to identify each crop by detection ID alone.

A track ID identifies a track for the lifetime of the tracker. If a person
leaves and returns under another ID, a new timeline starts. Reusing an ID
in the same video can mix histories. Missing detections leave gaps in the
source clock. Models requiring regular sampling skip windows with missing
required samples beyond their tolerance and report the gap in
`predictions.error_status`. Other models can use the available samples
once the minimum count is met. A track that disappears sends no final
frame to flush a partial window or complete open actions.

The model prepares each sampled frame before storage. For example, V-JEPA
resizes each crop directly to its configured square size. If frame sizes
still vary, Action Recognition v3 centers each frame on a black canvas
just before inference or remote encoding. It rounds the window's maximum
height and width up to even values. A crop can therefore have different
borders in overlapping windows. Equal-size windows bypass this padding.
Action Recognition v1 and v2 keep their previous frame preparation.

When using the server workflow proxy, the model manager must forward
`direct_square_resize` for pre-buffer resizing and `end_exclusive_spans` for
continuous completion timing. The direct gateway supplies these fields.
Without them the proxy uses the existing frame size limit and conservative
completion timing. Variable-size frames can then acquire black borders
before reaching a model that would otherwise resize them directly.

## Send a webhook on a new handoff

Replace the model ID, the class label and the receiver URL in this example.
Run the workflow on consecutive frames from the same stream. A single image
does not provide enough history.

```json
{
  "version": "1.0",
  "inputs": [{"type": "WorkflowImage", "name": "image"}],
  "steps": [
    {
      "type": "roboflow_core/roboflow_action_recognition_model@v3",
      "name": "actions",
      "images": "$inputs.image",
      "model_id": "camera-cuts/1",
      "class_filter": ["handoff"]
    },
    {
      "type": "roboflow_core/continue_if@v1",
      "name": "on_handoff",
      "evaluation_parameters": {"ranges": "$steps.actions.new_actions"},
      "condition_statement": {
        "type": "StatementGroup",
        "statements": [{
          "type": "BinaryStatement",
          "left_operand": {"type": "StaticOperand", "value": ["handoff"]},
          "comparator": {"type": "any in (Sequence)"},
          "right_operand": {
            "type": "DynamicOperand",
            "operand_name": "ranges",
            "operations": [{
              "type": "ActionRecognitionPredictionsPropertyExtract",
              "property_name": "class_name"
            }]
          }
        }]
      },
      "next_steps": ["$steps.alert"]
    },
    {
      "type": "roboflow_core/webhook_sink@v1",
      "name": "alert",
      "url": "https://alerts.example.com/hook",
      "method": "POST",
      "json_payload": {"actions": "$steps.actions.new_actions"},
      "json_payload_operations": {
        "actions": [{"type": "ActionRecognitionPredictionsToDictionaries"}]
      },
      "cooldown_seconds": 0,
      "fire_and_forget": false
    }
  ],
  "outputs": [
    {"type": "JsonField", "name": "status", "selector": "$steps.alert.message"},
    {"type": "JsonField", "name": "completed", "selector": "$steps.actions.completed_actions"}
  ]
}
```

Continue If checks the whole list once per frame. It does not filter the
payload. The model's `class_filter` keeps other classes out of this example.
In Webhook Sink, apply `ActionRecognitionPredictionsToDictionaries` to the
`actions` field. It converts the list to JSON objects in order. The receiver
gets `class` for `class_name` and gets `confidence` only for scored ranges.
Read **every entry** in the request's `actions` array.

```json
{"actions": [{"class": "handoff", "class_id": 0, "start_frame_idx": 10, "end_frame_idx": 25}]}
```

The default five-second webhook cooldown can suppress a second real handoff.
Zero allows consecutive requests. Keep Continue If's stop delay at its
default. The example waits for the HTTP response so you can inspect the
status. A slow receiver can delay subsequent frames.

For one entry per completed range, change **both** `new_actions` selectors
to `completed_actions`. With a four-second model window, expect roughly four
seconds of video after the range ends. A shorter `stride_seconds` runs the
model more often but does not shorten its window.

## Count merged ranges

Connect Data Aggregator v1 directly to `$steps.actions.completed_actions`.
Apply `ActionRecognitionPredictionsPropertyExtract` with `class_name`, then
use `values_counts`. This counts each list entry in the interval when it
completes. Request totals can differ from the count. Data Aggregator v1
does not flush a partial interval when the video ends.

A range normally completes when the earliest frame reachable by the buffer
and any pending call is past the range end plus the distance used to merge
same-class ranges. Source-frame bounds are inclusive. For continuous
half-open predictions, a range ending at frame 14 can still join one
starting at 15. It completes once the earliest reachable frame is 16 or
later. For discrete predictions sampled every 10 frames, a range ending at
14 stays open through a possible start at 24. The block rounds fractional
sampling intervals up and uses this conservative rule when a model does
not declare its span convention. A completed range can coexist with gaps
in coverage after skipped or failed windows.

For files, the last reported frame must reach the block to close all open
ranges. An FPS cap can skip that frame. If a file understates its frame
count, extra frames can extend or join completed ranges. Earlier events
stay unchanged, so counts and frame bounds can differ from the final timeline.

Stopping a live stream does not flush pending ranges. Rewinding the video
or changing the model, class filter, stride, confidence or window length
starts a new `predictions.stream_generation`. Changing the server model's
preprocessing or span convention also starts a new generation, even if its
ID stays the same. The block discards open ranges
on reset or stream eviction. Both event lists belong to the current
generation, so an interrupted action cannot trigger a recording of new
footage when the frame counter restarts.
