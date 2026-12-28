# Decision Model

Use `roboflow_core/decision_model@v1` to ask one or more questions per image,
list of images or recorded clip. Select `gpt-6-luna` (default) or `gemini-decision-2`
for images. The output selectors stay the same when you switch models. Video
requires Gemini Decision 2.

## Route images with a boolean

Paste this definition into the Workflow editor. **Continue If** runs the review
step only when the probability of damage reaches 0.8. For example, 0.79 produces
`decision: false` and an empty `review_probability`. At 0.8 the review step runs.
Replace that step with the action you want to take on a damaged package.

```json
{
  "version": "1.0",
  "inputs": [
    { "type": "WorkflowImage", "name": "image" }
  ],
  "steps": [
    {
      "type": "roboflow_core/decision_model@v1",
      "name": "check",
      "media": "$inputs.image",
      "model_version": "gpt-6-luna",
      "question_type": "predicate",
      "question": "Is the package damaged?",
      "threshold": 0.8
    },
    {
      "type": "roboflow_core/continue_if@v1",
      "name": "if_damaged",
      "evaluation_parameters": {
        "damage": "$steps.check.decision"
      },
      "condition_statement": {
        "type": "StatementGroup",
        "statements": [
          {
            "type": "UnaryStatement",
            "operand": {
              "type": "DynamicOperand",
              "operand_name": "damage"
            },
            "operator": {
              "type": "(Boolean) is True"
            }
          }
        ]
      },
      "next_steps": ["$steps.review"]
    },
    {
      "type": "roboflow_core/property_definition@v1",
      "name": "review",
      "data": "$steps.check.probability",
      "operations": []
    }
  ],
  "outputs": [
    { "type": "JsonField", "name": "decision", "selector": "$steps.check.decision" },
    { "type": "JsonField", "name": "probability", "selector": "$steps.check.probability" },
    { "type": "JsonField", "name": "error_status", "selector": "$steps.check.error_status" },
    { "type": "JsonField", "name": "review_probability", "selector": "$steps.review.output" }
  ]
}
```

## Choose the answer type

| `question_type` | Configuration | Outputs |
| --- | --- | --- |
| `predicate` (default) | `threshold` from 0 to 1, default 0.5 | `probability` of yes and a boolean `decision` equal to `probability >= threshold` |
| `choice` | `options` such as `["intact", "dented", "crushed"]` | `choice` as a string, its `probability` and a `probabilities` dictionary keyed by option |
| `score` | `options` in order, e.g. `["intact", "cosmetic damage", "unusable"]` | Fractional `score` from zero to the last option index (0 to 2 here) and `probabilities` keyed by level |

Provide 2 to 255 distinct non-empty options for choice and score. Choice labels
can contain up to 128 printable characters. Use **Switch Case** on `choice` or
compare `score` in **Expression**. An optional `context` dictionary can include
values from prior steps, such as `{"line": "$inputs.line"}`. Each item in a
batch gets its own request and the corresponding context.

The default `api_key` is `rf_key:account` for Roboflow credits. Use
`rf_key:user:workspace` for a stored workspace key or supply the selected
provider's own key through a secret input. Each response includes
`input_tokens` and `output_tokens` when the provider reports them.

## Ask several questions about one image

Pass a list as `question` to send all questions in one request, so the image is
sent once. The questions share a type, options and threshold. Both `question`
and `options` can come from Workflow inputs.

```json
{
  "type": "roboflow_core/decision_model@v1",
  "name": "check",
  "media": "$inputs.image",
  "model_version": "gemini-decision-2",
  "question_type": "choice",
  "question": ["How is the lid?", "How is the base?"],
  "options": ["intact", "dented"]
}
```

`$steps.check.answers` has one entry per question, in the same order. Each entry
holds the outputs of the question type and its own `error_status`. If the model
answers only the second question, the first entry has `error_status: true` and
null fields, and the second is complete. The `error_status` of the step is true
if any answer is missing. The single outputs, such as `choice`, are null for a
list.

## Ask about several images together

Connect a list of images as `media` to send them in one request. Each question
gets one answer about the whole list. These steps ask about the last four frames
of a video.

```json
[
  {
    "type": "roboflow_core/image_stack@v2",
    "name": "stack",
    "image": "$inputs.image",
    "stack_size": 4,
    "resolution_width": 640,
    "resolution_height": 640
  },
  {
    "type": "roboflow_core/decision_model@v1",
    "name": "check",
    "media": "$steps.stack.frames",
    "model_version": "gemini-decision-2",
    "question_type": "predicate",
    "question": "Frame 1 is the newest. Did the package tip over?"
  }
]
```

The images go out in list order, labeled `Frame 1:`, `Frame 2:` and so on.
**Image Stack** and **Buffer** put the newest frame first. Early requests hold
fewer frames, while the stack fills. A list holds up to 64 images. Connect it from
a step, because a list in a Workflow parameter is rejected. Leave padding off in
**Buffer**, because a list with anything other than images raises a step error.

## Ask about the preceding video

Run this definition on a streaming host that manages the Workflow lifecycle.
[Enable recording](video_clips.md#enabling-recording) with
`WORKFLOWS_VIDEO_CLIP_RECORDING_ENABLED=True` before starting the process.
Leave sinks enabled. A single stateless HTTP request has no video history.

```json
{
  "version": "1.0",
  "inputs": [
    { "type": "WorkflowImage", "name": "image" }
  ],
  "steps": [
    {
      "type": "roboflow_core/video_clip_recorder@v1",
      "name": "recorder",
      "image": "$inputs.image",
      "pre_roll_seconds": 5,
      "post_roll_seconds": 0
    },
    {
      "type": "roboflow_core/rate_limiter@v2",
      "name": "limit",
      "depends_on": "$steps.recorder.anchor",
      "video_reference_image": "$inputs.image",
      "cooldown_seconds": 5,
      "next_steps": ["$steps.check"]
    },
    {
      "type": "roboflow_core/decision_model@v1",
      "name": "check",
      "media": "$steps.recorder.anchor",
      "model_version": "gemini-decision-2",
      "question_type": "predicate",
      "question": "Did a package fall off the belt during the clip?",
      "threshold": 0.8
    }
  ],
  "outputs": [
    { "type": "JsonField", "name": "decision", "selector": "$steps.check.decision" },
    { "type": "JsonField", "name": "probability", "selector": "$steps.check.probability" },
    { "type": "JsonField", "name": "error_status", "selector": "$steps.check.error_status" }
  ]
}
```

Keep **Video Clip Recorder** on every frame. Put **Rate Limiter** on the
decision step so frames between requests still reach the recorder. This example
requests a decision at most once per five seconds of video. The recorder can
also feed Vision Events.

The block reads the recorder's pre-roll, ending one millisecond before the
trigger. This lets the recorder finish the MP4 while the current frame waits
for the decision. It ignores post-roll. The first frame has no history. Early
clips can be shorter than the requested window, and the encoder can include an
earlier keyframe. The inline MP4 limit is 14 MiB. Shorten the pre-roll or lower
the resolution for larger clips.

## Handle missing answers

A refusal, invalid answer, empty list or unavailable clip returns `error_status: true`
and null answer fields. This includes disabled recording, an empty window,
an incomplete capture and an oversized clip. Guard negative branches with
`error_status == false` so they only consume valid answers. When the limiter
skips the whole step, all output fields are null. A failed provider request
raises a step error.
