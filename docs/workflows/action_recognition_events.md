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

For files, the last reported frame must reach the block to close all open
ranges. An FPS cap can skip that frame. If a file understates its frame
count, extra frames can extend or join completed ranges. Earlier events
stay unchanged, so counts and frame bounds can differ from the final timeline.

Stopping a live stream does not flush pending ranges. A frame rollback or a
change of window inputs reports the previous state's open ranges on the first
frame of the new state. Changing the model or evicting a stream discards them.

## Send one request per matching range

Add **For Each Action** after Action Recognition Model v3. Connect the original
image, `predictions` and either `completed_actions` or `new_actions` from the
same model. Set **Class filter** to `["handoff"]` to ignore other labels.
Connect the webhook directly to the block's `event_key` and `class_name`.
Set cooldown to zero. Two matching ranges in one frame make two attempts.
The key combines video, generation, label and source bounds. It identifies
a range within that run and does not guarantee delivery.

For evidence, run **Video Clip Recorder** on every original frame and connect
its anchor to For Each Action. Connect the expanded anchor to Vision Events.
Allow enough pre-roll for the action, completion delay and pipeline lag.
The host must already support recording. An anchor stays in the process.

## Check a procedure

Add **Action Sequence Validator** directly after the model. Keep it running on
every frame so it can see resets and the end of a file. For example, add this
step to a workflow with a model named `ar`.

```json
{
  "type": "roboflow_core/action_sequence_validator@v1",
  "name": "procedure",
  "image": "$inputs.image",
  "predictions": "$steps.ar.predictions",
  "completed_actions": "$steps.ar.completed_actions",
  "expected_sequence": ["pick", "insert", "inspect", "seal"],
  "strict_order": true,
  "max_cycle_duration_seconds": 45
}
```

Pick opens the cycle and seal closes it. Use distinct markers that occur
once in the procedure. Use independent arrival and departure markers to
audit the first or last task itself. Steps are ordered by completion.
Retries are allowed. Turn off strict order to check counts alone.

- Gate a webhook with Continue If on `has_violation`. It fires once for
  a confirmed fault. Send `summary`, `missing_steps` and `out_of_order_steps`.
- Use `cycle_completed` to log each `cycle_record`, including reviews. One
  frame can close several cycles. A quiet frame returns one neutral row.
- A gap in analyzed coverage, ambiguous order, another start, an unfinished
  file tail or a timeout sends the cycle to review. Timeouts advance with
  completed actions. An abrupt stop can lose the last cycle.
- Set `reset` to true to discard the current cycle silently. Late actions
  starting at or before that frame are ignored.

Both blocks keep up to 256 recent video identifiers per instance. Use one
station per stream. A rewind or generation change can mix old and new
ranges in the same frame. Both blocks skip those ranges and the validator
sends any open cycle to review. Keep the original stream connected throughout.
