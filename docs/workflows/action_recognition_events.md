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

## Link early alerts to a completed action

Use **Action Recognition Model v4** when a receiver opens a provisional
incident and later attaches the final clip. It keeps all three v3 outputs
and adds `action_events`, an ordered list of JSON objects. The list is empty
on frames without a change. A range can grow or gain confidence without
another event.

Suppose a fall detector first sees two fragments. A later window connects
them. Here A and B stand for opaque `event_id` values.

| Processing frame | Type | ID | Frame range | Receiver action |
| --- | --- | --- | --- | --- |
| 3 | `started` | A | 1–1 | Open incident A. |
| 5 | `started` | B | 5–5 | Open incident B. |
| 7 | `merged` | B | 1–5 | Redirect B to A using `merged_into`. |
| 15 | `completed` | A | 1–5 | Attach the clip to A and close it. |

Each record contains `type`, `event_id`, `class`, `class_id`,
`start_frame_idx`, `end_frame_idx`, and `confidence` when scored. For a
merge, the bounds describe the joined range. The first ID issued survives.
Each retired ID gets one record like this one.

```json
{"type":"merged","event_id":"B","merged_into":"A","class":"fall","class_id":0,"start_frame_idx":1,"end_frame_idx":5}
```

Process every record in order, even when a range starts and completes in
the same frame. Follow successive redirects if the survivor later merges
into another range. Use the full ID as a key. It belongs to the original
stream generation even if a reset carries its completion on a new frame.
Replaying the video creates new IDs.

If a file reports an early end and later corrects its length, a new alert
can merge into an ID that already completed. Redirect the alert to that
incident. The block keeps the original completion and sends no second one.

To adapt the webhook above, change the model block version to `@v4`.
Use `$steps.actions.action_events` for the Continue If input and the
webhook payload. Check that `SequenceLength` is greater than zero. Remove
`json_payload_operations` because the records are already JSON objects.
Keep the cooldown at zero so the receiver can see consecutive changes.

A missed webhook can leave an incident unresolved. The same completion
limits as v3 apply. Merging records cannot recall an alert someone already
received. If you only need counts, keep using `completed_actions`.
