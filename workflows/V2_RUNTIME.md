# Operating a Workflows V2 session

The JSON fragments below belong at the root of a V2 definition. The handler
example uses the test catalogue in
[the reaction compiler tests](tests/v2/unit/engine/reactions/test_compilation.py).
It assumes a step named `zone` that emits `entered` and an implementation
of `test/note@v1`.

## Declaring scalar inputs

The default V2 catalogue supports eight specialized scalar kinds.
A workflow parameter with `"kind": ["float_zero_to_one"]` accepts numeric
values from 0 through 1 inclusive and feeds a `float` port. Booleans,
nonfinite numbers and numeric strings fail validation.

The string kinds are `roboflow_model_id`, `roboflow_project`,
`roboflow_solution`, `inference_id`, `parent_id`, `prediction_type` and
`top_class`. Each accepts strings and feeds a `string` port. Validation
preserves aliases and opaque identifiers without contacting the platform.

Compatibility is directional. A generic `string` output cannot feed a
`roboflow_model_id` port, and neither can a `roboflow_project` output.
A custom catalogue can include these kinds via `kinds=BUILTIN_KINDS`
from `roboflow_workflows.v2.data`.

## Using typed inputs and frame metadata

Use `point` for a finite coordinate pair, `zone` for one polygon with at least
three points and `labeled_points` for SAM prompts. These use immutable tuples
in memory. A labeled point carries x, y and a foreground flag. The
`image_keypoints` kind stores SIFT features in a float32 tensor with columns
x, y, size, angle, response, octave and class ID.

A `bytes` input takes Python bytes, a one-dimensional uint8 tensor or base64
text. Binary sinks materialize tensor bytes on the host. A
`serialised_payloads` list can mix binary entries, text and JSON values.
Binary entries serialize as base64. Strings in a mixed list remain text on
input because there is no tag to distinguish base64 from ordinary text.

A `roboflow_api_key` can feed a `secret` port. A `ROBOFLOW_MANAGED_KEY`
identifies an account or user credential for a proxy-enabled block. Only
ports explicitly declaring this kind can accept the reference as a credential.
Authorization and credential resolution belong to the proxy.

Use the `image_metadata` and `video_metadata` outputs of a video source or
stream set, or pass an image to `roboflow_core/image_metadata@v1` or
`roboflow_core/video_metadata@v1`. Each record belongs to the contributing
frame and holds no pixels. Missing clocks remain unset. Stream sets preserve
camera indices. Use the execution and temporal context for aggregate timing.

## Working with rotated objects

Use `roboflow_core/roboflow_oriented_object_detection_model@v1` with a
model implementing oriented detection. Its `oriented_object_detection_prediction`
output keeps the native center x, center y, width, height and clockwise
angle in radians. A boolean heading, when available, selects the front edge.
Nonuniform scaling or perspective correction can produce a quadrilateral.
The transformed prediction retains all four corners in order.

- Use `roboflow_core/oriented_nms@v1` to suppress same-class duplicates.
  Polygon comparison runs on the CPU and synchronizes GPU inputs. Oriented
  non-max merging keeps the winning geometry and pools scores by polygon area.
- Use `roboflow_core/oriented_box_visualization@v1` to draw the corners and
  optional heading. Combining rectangles with quadrilaterals preserves corners.
  Both inputs must agree on whether heading is available.
- Use `roboflow_core/oriented_to_axis_aligned@v1` for consumers requiring
  ordinary boxes. This loses orientation and can increase measured overlap.

## Discovering plugins

Use `Catalogue.from_modules(["my_plugin"])` to load a plugin catalogue.
During import and factory execution, declarations with incompatible
`engine_compatibility` ranges are excluded. Compatible entries remain
available. A warning identifies each exclusion. Inspect
`catalogue.describe().get("excluded", [])` for the category, type and reason.
A workflow referencing an excluded type or alias fails at compilation with
the required range and installed engine version.

Explicit construction with `Catalogue(...)` outside discovery remains strict.
Invalid declarations, import errors and duplicate identities still fail
discovery. Excluded declarations reserve their aliases within their category.

## Returning results from blocks

Return ready values from `run`, `run_many` and every phase. This also applies
to workflow inputs and event fields selected by handlers. EE rejects futures
and awaitables even when complete or nested in mappings, lists, tuples, sets,
batches or selection payloads.

If a block submits work to an executor, collect the results inside the block
before returning. The block owns any timeouts and cleanup of outstanding work.
An exception raised while collecting results follows the normal block error
policy. Returning a future violates the contract even with `on_error: continue`.

Async event handlers and pipelined submissions remain available. The caller
can still use `pipeline.submit(inputs).result()` to retrieve a complete run.

## Choose a run mode

Use `session.run(inputs)` for a single passive call. A second overlapping
call on that session raises a contract error. Use `session.pipeline(options=...)`
for ordered concurrent submissions. Each submission captures its caller's
context variables. A failed submission aborts the pipeline and its outstanding
work. For independent failure handling, use separate sessions.

For an active plan call `run = session.start(handlers=...)` and
`run.wait()`. With `PipelineOptions(max_in_flight=4)` up to four workers
can progress through different stages. Each static step still runs on every
pulse from every source and shares its stage gate across sources. A slow
static call can therefore limit throughput. A model call occupying a single
stage cannot overlap another call to that stage.

When correlating observer callbacks, run start and finish receive the active
run ID. Pulse and group callbacks receive the specific pulse's `run_id`.
Use `pulse.active_run_id` to join those callbacks to the enclosing run.
The `source` of a pulse is its domain, which can be a source or an operator.

For alignment, inspect `run.operator_counters["pair"].late` for repeated or
decreasing timestamps discarded by the operator named `pair`. Set
`"late": "fail"` on the operator to stop on the first such timestamp.
A window's `clear_when` must reference a boolean hold input.

## Align two live sources

The leader is the input whose frames determine when to produce an aligned
result. Each leader frame gets the closest available frame from each other
input within tolerance. The earlier frame wins a tie. Use one ungrouped
input per camera. The following example assumes two sources named `front`
and `back`.

```json
{
  "operators": [{
    "type": "roboflow_core/align@v1",
    "name": "pair",
    "inputs": {"front": "$sources.front.image", "back": "$sources.back.image"},
    "leader": ["front", "back"],
    "align_by": [
      {"source": "capture", "tolerance_ms": 10},
      "media",
      {"source": "observation", "tolerance_ms": 250}
    ],
    "tolerance_ms": 40,
    "max_wait_ms": 250,
    "missing": "partial",
    "on_overflow": "resolve_oldest",
    "layout": "batch"
  }]
}
```

Use `"align_by": "capture"` to require capture time or an ordered list
such as `["media", "observation"]` to allow fallback. The first compatible
choice applies to all inputs. Each entry inherits the operator's
`tolerance_ms` and optional `clock` unless overridden. Legacy `coverage`
and `clock` definitions still work. Omitting both `coverage` and `align_by`
selects media time.

Capture time describes acquisition at the camera. Media time locates a
frame on a playback timeline. Both require a shared clock and time origin.
Observation time measures when the engine saw the frame and includes
transport and decoding delays. Streamvision currently advertises only
`observation` on `engine.monotonic`. This example therefore uses 250 ms
tolerance with those sources. The compiler checks declared capabilities.
The operator checks actual timestamps and fails if no allowed clock works.

By default the operator waits until each other input reaches the end of
the tolerance interval or ends. Set `max_wait_ms` to decide using available
frames after that much host time from admission, even if readers are idle.
Late arrivals cannot revise a result. The default `max_pending` is 32 samples
per input. Overflow fails unless `resolve_oldest` is selected, which resolves
the oldest leader or evicts excess follower samples. Missing matches drop
the result by default. With `partial`, unavailable members are filtered.

During a reported outage the operator settles pending work and stops
waiting for the disconnected input. Losing the sole leader suspends new
results. The default leader is the first input. An ordered list enables
failover and restores priority on the first returning frame. A silent
reader alone does not trigger failover. Use `$operators.pair.samples` as
the batch output anchor so delivery continues when either camera is absent.
The batch retains declared input order across leader changes.

The operator keeps a compatible clock on reconnect. A rollback or clock
change triggers a search among the allowed choices. Leader and clock
changes clear buffered frames and advance the alignment generation.
Handlers and global machines can subscribe to
`$system.events.alignment_initialized`, `alignment_degraded`,
`alignment_reset` and `alignment_restored` under the same prefix.
Observers receive `on_alignment_lifecycle`. Inspect the operator, generation,
leader, timestamp source, clock and reason to distinguish a camera returning
from a clock change.

## Source identity in passive batches

In a reused session, `delta_filter`, `rate_limiter` with `scope="source"`
and `continue_if` with positive `stop_delay` each keep one shared history
for inputs without a source identity. These inputs count once toward
`max_sources`, regardless of batch size. A source literally named
`anonymous` still has its own history.

For example, a fresh delta filter passes the first and third values in
`["car", "car", "truck"]`. The next batch starts with `"truck"` as the
previous value. Without timestamps, a plain image batch shares one
observation time. A positive cooldown admits only the first eligible item.
A true condition can hold the gate open for a later observation, never for
a false condition at that same time.

To keep cameras independent, supply stable `SampleContext.source_id`
values through `InputValue` metadata. The delta filter and rate limiter
prefer the video identifier when available. Keep timestamps in order for
each delayed gate.

### Choose the source for a delayed Continue If

By default, `roboflow_core/continue_if@v1` uses the combined call context.
When a condition combines several cameras, set `reference` to the input or
step output whose source and observation time should govern `stop_delay`.
For example, add these fields to the gate to track holds by front camera.

```json
{
  "reference": "$steps.front_counter.count",
  "stop_delay": 10
}
```

The count can be zero. The gate uses the reference's metadata and evaluates
the condition through `evaluation_parameters` as usual. An image reference
prefers its video identifier over its sample source ID. Without identity
the gate uses the shared anonymous history. Without observation time it
uses one engine timestamp per run. A filtered or missing reference skips
the invocation like any other required selector once bound.

## Limit how often downstream steps run

Use `roboflow_core/rate_limiter@v2` to let the first item through and then
wait for a cooldown. This example allows a notification once per minute
per camera, including at the exact 60-second boundary.

```json
{
  "type": "roboflow_core/rate_limiter@v2",
  "name": "limit_notifications",
  "depends_on": "$steps.model.predictions",
  "video_reference_image": "$inputs.image",
  "next_steps": ["$steps.notification"],
  "scope": "source",
  "cooldown_seconds": 60,
  "clock": "auto"
}
```

The reference frame supplies the source and timing context. If omitted,
the limiter uses `depends_on`. When that value is a prediction, pass the
original frame as the reference so auto can identify a recording.

| Clock | Time used |
|---|---|
| `auto` (default) | For a frame marked as a video file, prefer media time, then frame number divided by positive FPS. Otherwise use observation time. |
| `observation` | When the engine observed the input. Without timing context, the first call in the run sets the time for that run. |
| `media` | Source timestamp on the media timeline. |
| `capture` | Source timestamp of physical capture. |

For an interval, the limiter uses its end. Explicit media and capture clocks
require actual timestamps. Streamvision currently supplies observation time
and frame metadata, so use `auto` for its files and live streams.

The default `global` scope shares one cooldown. Each lane needs a consistent
clock ID and timing method. Different files with estimated times have separate
timelines. Use `source` for those files or `observation` for a shared limit.
Missing required timestamps and incompatible clocks fail before consuming
a pass. A backward timestamp stays blocked until the last pass plus the
cooldown. A live frame counter restarting does not affect observation time.

## Background dataset upload quotas

When a background upload receives a quota denial, that Dataset Upload
step skips new snapshots for one second for the same project, quota name
and minute, hour and day limits. A skipped row reports `error_status=false`
and the quota message. Already queued requests still reach the host.
A refund or a new quota window may take up to one second to become visible
to this step. Skips never extend the deadline.

Each step remembers at most 64 denials. Inline calls bypass this cache.
The host still reserves credit for each attempted upload and handles
refunds. Custom upload adapters can opt in by returning the shared
`QUOTA_DENIED` outcome from the dataset upload module on reservation denial.

## Control S3 upload frequency and latency

In `roboflow_core/s3_sink@v1`, `append_log` uploads the entire current
object on every call. With 1,024 equal-sized entries, that transfers about
512 times the final object's size before retries. The calling step waits
for the upload and any retries.

- **For periodic samples**, use the [rate limiter](#limit-how-often-downstream-steps-run)
  above. Set `next_steps` to `["$steps.upload"]` for a sink named `upload`.
  Choose `clock: "observation"` to sample by elapsed observation time even
  during fast replay. Skipped entries never reach S3.
- **For event-driven uploads**, put the sink inside an
  [async handler](#send-events-to-handlers) subscribed to the producing
  step's event. Bind the report text and pass it to the sink's `content`
  input. Check `error_status` inside the handler. Enqueuing the event
  does not confirm delivery. With `synchronous` overflow a full queue can
  block the publisher. Use `leaky` only if dropping older events is acceptable.

Async execution still transfers the same bytes. To keep every entry while
reducing repeated transfers, lower `max_entries_per_file` or choose
`separate_files` for one object per call. Both produce more objects.

## Choose failure handling

By default a block exception ends execution. To keep independent work running
when an implementation can safely recover, set a workflow preference and
override individual steps as needed. This example keeps the detector mandatory.

```json
{
  "execution": {"on_error": "continue", "recovery_mode": "best_effort"},
  "steps": [{
    "type": "roboflow_core/roboflow_object_detection_model@v3",
    "name": "detector",
    "model_id": "example/1",
    "image": "$inputs.image",
    "execution": {"on_error": "fail"}
  }]
}
```

Both settings inherit independently. With `continue`, the default
`best_effort` preserves implementation preferences. Check `plan.warnings`
for unsupported steps that remain fatal or coalesced calls that can lose
siblings. Use `strict` to require isolation of logical invocations. The
compiler can select another compatible implementation, disable coalescing
or reject the workflow. A native batch remains one invocation.

Implementation authors import `RecoveryCapabilities`, `Recovery`,
`InvocationFailure` and `RecoverableExecutionError` from
`roboflow_workflows.v2.engine.recovery`. Declare capabilities on the
implementation, or directly on an ordinary block with no alternatives.

```python
recovery = RecoveryCapabilities(run=Recovery.INVOCATION, run_many=Recovery.CALL)
```

Declare only methods that can remain consistent after a failure. Use
`raise RecoverableExecutionError("provider_timeout")` for a recoverable call.
A coalesced implementation promising `Recovery.INVOCATION` must instead
return an `InvocationFailure("invalid_crop")` at each failed row and ordinary
results elsewhere. Raising a whole-call exception in that case is fatal.
Register separate implementations for fused and isolated strategies.
Unexpected exceptions and invalid outputs remain fatal. No retries, state
rollback or external effect compensation occur.

Inspect `result.failures` for the step, indices and reason code and
`result.failed_paths` for affected output prefixes. Required consumers skip
failed positions. An aggregate depending on a failed member skips that group.
Recorded chunks preserve these diagnostics. Use stable lowercase codes without
customer data. Choose SAM session limits independently using the
[SAM video lifecycle guide](roboflow_workflows/v2/blocks/models/SAM_VIDEO_EVENTS.md).

Host callbacks have a separate policy. Plain callbacks remain fail-fast.

```python
from roboflow_workflows.v2.engine import OutputHandler

run = session.start(handlers={
    "preview": OutputHandler(callback=display_frame, on_error="continue"),
    "results": save_results,
})
```

Inspect `run.delivery_counters` per group or implement
`ExecutionObserver.on_delivery_failed`. A failed preview counts as an attempt.
Delivery continues with subsequent results. Recording failures, cancellation
and invalid asynchronous callback returns remain terminal.

## Send events to handlers

```json
{
  "handlers": [{
    "name": "notify",
    "on": "$steps.zone.events.entered",
    "execution": {"mode": "async", "queue": {"max_depth": 4, "overflow": "leaky"}},
    "bindings": {"zone": "$event.zone_id"},
    "workflow": {
      "inputs": [{"name": "zone", "kind": ["string"]}],
      "steps": [{"type": "test/note@v1", "name": "note", "text": "$inputs.zone"}],
      "outputs": [{"type": "JsonField", "name": "text", "selector": "$steps.note.text"}]
    }
  }]
}
```

The example keeps the newest four waiting events. With `"synchronous"`
overflow the publisher waits and runs the overflow event. Queue depth counts waiting events, excluding the
running payload and blocked publishers. Bind only the fields you need.

### Choose handler input ownership

Set `execution.input_ownership` on each handler. All three values work
with either execution mode. Running an overflowing async handler on the
publisher thread preserves its async ownership settings.

| Value | Default for | Behavior |
|---|---|---|
| `borrowed` | `sync` | Pass references to the original bound values. |
| `shared` | `async` | Share a read-only snapshot of overlapping values within one emission. |
| `private` | | Give the handler an independent snapshot of its bound values. |

Use the following execution settings for an async handler that annotates
frames in place or otherwise requires independent mutable inputs.

```json
{
  "execution": {
    "mode": "async",
    "input_ownership": "private",
    "queue": {"max_depth": 4, "overflow": "leaky"}
  }
}
```

The engine resolves demanded fields and prepares all shared and private
snapshots before dispatching any transition or handler. A shared consumer
only receives its bound fields. Shared consumers of the same object reuse
the copy even when the object occurs inside different containers. Opaque
copy hooks control how they copy their own internals.

**Treat shared inputs as read-only.** The compiler rejects declared
mutations it can trace directly to a shared binding. Undeclared writes
or mutations through aliases may still affect other consumers. Select
`private` to preserve the previous async isolation behavior.

Use async `borrowed` only if you can keep the underlying data stable until
all handlers finish. An emitter reusing a frame buffer could change what
a queued handler sees. A small borrowed crop can retain an entire frame.
Borrowing bypasses snapshot hooks and supports values without a copy hook.

In `run.reaction_counters`, `snapshots` counts shared and private deliveries.
The first handler in declaration order that needs a shared copy gets its
`snapshot_bytes` and `snapshot_unknown_sizes` charges. These counters
measure copying, not total memory retained. Borrowed deliveries add no
snapshot charges.
For example, passing a zone ID avoids retaining a frame per event.

Handler scheduling and error handling are independent. Set
`execution.on_error` inside the handler declaration to choose a policy.

| Policy | Synchronous handler | Asynchronous handler |
| --- | --- | --- |
| Omitted | Errors propagate to the emitter. A failed `run.signal(...)` raises to the caller and leaves the run active. | Report the failure and continue. |
| `continue` | Report the failure and continue to later subscribers. | Report the failure and continue. |
| `fail` | Propagate the error and terminate the active run, including for external signals. | Terminate the active run. |

Check `run.wait()` for terminal errors and `run.reaction_counters` for
per-handler outcomes. Failed invocations are never retried. Work already
underway may finish. Effects and state changes are preserved.

Active workflows can subscribe to `$system.events.handler_failed`.
Bind `$event.handler` and `$event.origin` for the failing handler and the
triggering event selectors, each limited to 256 characters. `$event.mode`
is `sync` or `async`, `$event.category` is `step` or `handler`, and
`$event.sequence` is the integer sequence of the triggering event. These
fields exclude input values and exception text. The event inherits the
original pulse and source context. Failures while processing this event
or a descendant still reach host diagnostics without emitting another
failure event. Delivery during fatal shutdown is best effort.

## Recover a live camera

Recovery is opt-in. This source retries the affected member while other
members continue to supply frames at their original indices.

```json
{
  "type": "video/stream_set@v1",
  "name": "gate",
  "references": ["rtsp://front/live", "rtsp://back/live"],
  "on_member_failure": "reconnect",
  "reconnection": {
    "initial_delay_seconds": 1,
    "max_delay_seconds": 30,
    "max_attempts": null
  }
}
```

For `video/stream@v1`, set `on_failure` to `"reconnect"`. Both policies
default to `"fail"`. The optional settings above show the defaults. Each
delay is sampled between half and all of the current bound. The bound
doubles up to the configured maximum. A successful frame resets the retry
budget. A finite limit ends only the exhausted member, subject to the set's
existing `end` policy. With unlimited retries, the session can remain open
without emitting frames until recovery or stop. File EOF remains terminal.
Conversion errors and failures to shut down the old decoder still surface
as errors. A stream set batches available cameras and does not guarantee
timestamp alignment.

Subscribe a handler or source-scoped state machine to any of these events.

| Selector | When it fires |
| --- | --- |
| `$system.events.source_disconnected` | Once per outage, including a failed live open |
| `$system.events.source_reconnecting` | At each retry |
| `$system.events.source_reconnected` | On the first frame from a replacement connection |
| `$system.events.source_reconnect_exhausted` | When the last permitted retry fails |

For example, adapt the handler above by setting `on` to
`"$system.events.source_disconnected"` and binding `zone` to
`"$event.source_id"`. Other fields are `attempt`, `connection_generation`,
`disconnection_duration_ms` and `reason`. The host can implement
`ExecutionObserver.on_source_lifecycle(source=..., event=...)`. Events are
dispatched on the source reader without waiting for a data pulse. Ordinary
handler concurrency and overflow behavior apply.

In reconnect mode, read the image's `SampleContext.source_metadata` for
`connection_generation` (starts at zero), `reconnected` (first delivered
source frame of the generation), `disconnection_duration_ms` (last outage)
and `set_generation` (increments when any member recovers). Compare
generations per logical source because downstream sampling can skip the
first frame. Decoder frame numbers can restart. A recording preserves
frame metadata. Retrospective processing does not reissue live notifications.

Built-in trackers using `SourceTrackers` and Velocity discard their own
temporal histories on a generation change. Tracker IDs may repeat, so key
cross-connection associations by source, generation and tracker ID. The
engine preserves managed state and does not cancel pending handler work.

## Share state and follow transitions

```json
{
  "state": {"global": {"entries": 0}, "source": {"last": ""}},
  "state_machines": [{
    "name": "lifecycle",
    "scope": "global",
    "initial_state": "idle",
    "states": ["idle", "running", "finished"],
    "transitions": [
      {"name": "begin", "from": ["idle"], "to": "running", "on": "$system.events.started"},
      {"name": "end", "from": ["running"], "to": "finished", "on": "$system.events.ended"}
    ]
  }]
}
```

Read `run.machine_state("lifecycle")` for the state name and version.
A block receiving the `managed_state` constructor resource can increment
`managed_state.global_.incr("entries")` atomically and set
`managed_state.source.set("last", zone_id)` when the call has one source.
Defaults seed absent keys once per state lifetime.

### Choose the state lifetime and storage

A passive call or pipeline submission starts with fresh engine-owned state,
including machine records and synchronous handler state. The session can
reuse loaded models. To track the same sources across passive submissions,
use `plan.create_session(state_lifetime="session")`. Active workflows already
retain state across pulses and reject `state_lifetime="invocation"`. These
settings govern processing state. Temporal history has its own lifecycle.

An explicitly supplied `ManagedState` service retains its own namespace.
Use different namespaces for independent tenants and deployments. With
Redis, use a stable namespace for restart continuity and plan key cleanup.
Expiration is disabled by default. Closing the session leaves persistent
keys intact. Reusing the same namespace and source ID can restore old records.

A block implementation declares `StateRequirements` with a source or global
partition and one or more representations. `NativeState` creates a local
object lazily. `SerializableState` supplies a factory, serializer, deserializer
and schema version. Access the current partition with `managed_state.current()`
or pass an input index to disambiguate a batch. Keep mutable processing
data in that partition and reusable resources on the block instance.

The Python host can require one storage type or list acceptable choices
in preference order. For example, to prefer persistent state while allowing
native implementations at startup, use the following options.

```python
from roboflow_workflows.v2.engine.plan import CompileOptions
from roboflow_workflows.v2.engine.state import StateStorage, StorageFailure

options = CompileOptions(
    state_storage=(StateStorage.PERSISTENT, StateStorage.NATIVE),
    on_storage_failure=StorageFailure.FAIL,
)
```

Compilation checks implementation support. Session creation checks the
available resources. A persistent-only request requires a supplied service.
Runtime storage failures fail by default. Opting into
`StorageFailure.RESTART_LOCAL` lets an affected private partition start fresh
locally and reports the loss through diagnostics. The partition stays local
for its remaining lifetime. There is no automatic migration back to Redis.
This policy does not redirect explicit shared key operations.

The engine orders the whole stateful call by default. Implementations can
declare a single phase or inclusive phase range with `OrderedAccess`.
Keep all state access inside that interval. The implementation handles
ordering within a batch and synchronization of device work. A failure
inside the interval discards touched private state by default. Choose
`StateOnError.PRESERVE` only if the implementation leaves usable state.
A failure after the interval does not undo earlier changes.

### Configure Redis expiration at runtime

The host sets one lifetime per Redis backend, applying independently to
each key, including machine records and serialized processing state.
Workflow definitions and in-memory stores have no expiration setting.

```python
from roboflow_workflows.v2.engine.state.redis import ExpirationPolicy, RedisStateBackend

backend = RedisStateBackend(
    redis_url,
    ttl_seconds=3600,
    expiration_policy=ExpirationPolicy.AFTER_ACCESS,
)
```

With a positive whole-second TTL, successful sets, increments and
compare-and-set writes renew the full lifetime. Failed conditions do
not renew it. The default `AFTER_WRITE` leaves reads unchanged.
`AFTER_ACCESS` also renews successful reads, including inspections.
A frame alone does not extend the lifetime of unrelated keys.
Existing keys receive the policy on the next qualifying operation.
Use consistent settings across workers sharing a namespace.
A machine that loses its record after initialization follows
`on_state_loss`. A private serialized partition missing on load starts
fresh. Choose a lifetime longer than the expected processing interval.

If the current state owner previously loaded or saved that partition, the
next access reports `processing_state_lost` with `reason="record_missing"`.
Active workflows can subscribe to `$system.events.processing_state_lost`
and bind `$event.step`, `$event.reason` and `$event.source_id`. Global and
unnamed partitions have a null source ID. A loss inside a handler is
recorded in diagnostics only to avoid triggering recursive handlers.

The engine cannot distinguish expiration from deletion or eviction.
First use, a new owner and explicit discard do not trigger a missing-record
notification. If the record disappears between load and save, the existing
compare-and-set conflict check still applies. The engine does not replay
the block.

### Restore and recover machine instances

The caller selects a `StateRestorePolicy` when creating the managed-state
service. For example, a replacement worker that expects persisted records
can require them on first access.

```python
from roboflow_workflows.v2.engine.state import ManagedState, StateRestorePolicy
from roboflow_workflows.v2.engine.state.redis import RedisStateBackend

state = ManagedState(
    RedisStateBackend(redis_url),
    namespace=deployment_namespace,
    restore_policy=StateRestorePolicy.REQUIRE_EXISTING,
)
session = plan.create_session(resources={"managed_state": state})
```

| First access policy | Missing record | Existing record |
|---|---|---|
| `INITIALIZE_OR_RESTORE` (default) | Create | Restore |
| `REQUIRE_EXISTING` | Raise `StateRestoreError` | Restore |
| `REQUIRE_NEW` | Create atomically | Raise `StateRestoreError` |

This check happens once per machine instance per service, including each
new source ID. It runs lazily on inspection or transition. It does not
reserve an entire namespace or change the handling of ordinary block state
defaults. A fresh service cannot tell a first installation from a deleted
record. Use separate namespaces for independent deployments.

After initialization a confirmed missing record uses the machine's
`on_state_loss` setting. The default `"fail"` raises `MachineStateError`.
Use `"reinitialize"` to resume from the initial state. For a gate that
needs to inspect the scene before admitting another visit, declare a
recovery state and provide a transition out of it.

```json
{
  "state_machines": [{
    "name": "gate",
    "scope": "global",
    "initial_state": "idle",
    "states": ["idle", "occupied", "unknown"],
    "on_state_loss": {"action": "recover", "state": "unknown"},
    "transitions": [
      {"name": "enter", "from": ["idle"], "to": "occupied", "on": "$steps.zone.events.entered"},
      {"name": "clear", "from": ["occupied", "unknown"], "to": "idle", "on": "$steps.zone.events.cleared"}
    ]
  }]
}
```

This example assumes a `zone` step emitting `entered` and `cleared`.
Recovery creates a record only if the key is still absent. The triggering
operation then proceeds against the current record. Corrupt records,
undeclared stored states, connection failures and uncertain writes raise
errors. None triggers automatic reinitialization.

Call `run.reset_machine("gate")` during an active run to explicitly replace
the current record with the initial state at version zero. For source scope
pass `source_id`. Each reset or recovery starts a new generation. A handler
carrying a stamp for this machine and source must still match the generation,
version and state. Older stamped decisions return `stale`. Unstamped
transitions continue to use current state. Running handlers continue and
external effects already performed remain in place.

Subscribe to `$system.events.machine_state_lost`, `machine_state_recovered`,
`machine_state_reset` or `machine_state_incompatible` under the same prefix.
Observers receive `on_machine_lifecycle`. The event identifies the machine,
source, reason and available state, version and generation. A terminal
failure can end the run before asynchronous reporting finishes.

## Adjust controls and replace a graph

For a declared parameter named `threshold`, add this control.

```json
{"controls": {"threshold": {"type": "input", "input": "$inputs.threshold", "default": 0.5}}}
```

Use `session.controls.update(threshold=0.7)` to change later admissions.
Work already admitted keeps its snapshot. For a graph edit, compile the new
plan and inspect `session.assess_update(new_plan)`. If it preserves state,
call `update = session.prepare_update(new_plan)` and then
`run.apply_update(update, timeout=5)` during an active run or
`session.apply_update(update)` while idle. An active update pauses admissions
and drains accepted work. A concurrent stop rejects the update. A reset
requires explicit `reset=True` at preparation and can discard state.

For machine declaration changes, use `reset=True` to rebuild the reaction
runtime. If the caller retains its managed-state service, the default
`StateCompatibilityPolicy.REQUIRE_COMPATIBLE` requires existing machine
paths, scopes and all previously declared state names to survive. Adding
states or machines and changing transitions or initial states is allowed.
Check that existing states still have appropriate outgoing transitions.
Pass `state_compatibility=StateCompatibilityPolicy.REQUIRE_EXACT` to
`session.assess_update`, `prepare_update` or `update` to require identical
machine declarations. Both policies preserve the existing check for
unchanged managed-state defaults. An incompatible update needs isolated
replacement storage. These checks compare the two plans in a session.
Starting a new process with a persistent namespace validates individual
records on access and has no previous plan for comparison.

## Record and replay

```json
{
  "recording": {"type": "file", "directory": "captures/{run_id}", "groups": ["frames"]}
}
```

Each start writes the `frames` output group into its own directory. Without
the placeholder, a literal directory must be empty or new for every run.
For a retrospective workflow, pass the concrete directory using
`plan.retrospective.start(recording=...)` after the capture finishes.
The reader may request a subset of recorded entries in any order. Keep the
group name, anchor domain, selected fields, kinds and layouts unchanged.

Use only trusted definitions and path inputs for local capture and Python
result directories. They address the host filesystem directly. Recording
also performs synchronous device-to-host copies for GPU tensors, so measure
capture throughput separately.

## Moving model workflows from V1

Choose the definition version before binding inputs. A block ID can appear
in both catalogues with different parameters. For example, a V2
`roboflow_core/roboflow_object_detection_model@v3` step uses these fields.

| V1 setting | V2 action |
| --- | --- |
| `images` | Bind `image`. A batch can share one model ID. |
| `confidence_mode: "custom"` and `custom_confidence` | Set `confidence` to the numeric threshold. Use `"best"` for the evaluated threshold. |
| `class_filter: []` | Omit the filter or use null to keep every class. A nonempty filter must name known classes. |
| Per-image model IDs | Bind one literal or WorkflowParameter per step. Split mixed-model batches before dispatch. |
| `max_candidates` or model-side active learning | Remove these fields. Review candidate limits and explicitly configure any upload step separately. |
| Instance segmentation `mask_decode_mode` | Remove this parameter. The fast implementation requests compact score grids on capable models. Wire `segmentation` to consumers that support it. Export `predictions` only if you need full-resolution masks. |
| Keypoint detection v3 | Bind `image`, use numeric `confidence` or `"default"` for skeletons and `keypoint_confidence` for individual points. |
| Single-label classification v3 | Bind `image`. Use numeric `confidence` or `"default"` (0.5). The output threshold is applied at serialization. |
| Multi-label classification v3 and semantic segmentation v2 | Bind `image`. Use numeric `confidence`, `"default"`, or `"best"` for the model threshold. |
| Action recognition v1 consuming one frame per step | Supply an oldest-first temporal group as `frames` and the positive input rate as `source_fps`. A single image selector cannot supply a clip. |
| SAM 3 v3 | Supply `image` and `class_names` on a native host. Check the V2 schema for per-class thresholds and NMS settings. The server gateway does not support this block. |

The direct model manager and updated enterprise workers report the loaded
model's named postprocessing parameters and supported mask formats. Explicit
options unsupported by the model fail before inference. Omit unset NMS options
for models such as RF-DETR that only accept confidence. Older workers without
this metadata retain the gateway's compatibility checks and dense mask path.

The server gateway handles preprocessing, inference and postprocessing in
one call. Enabling pipeline overlap does not separate those costs. Native
hosts can use separate phases with supporting models. For a changing model
ID set, choose `ModelCache(max_models=8)` to allow eight dynamically loaded
or pending keys. A ninth distinct key fails until the host replaces the
cache. Supplied instances are exempt. Existing callers have no default limit.

For one-off HTTP label rendering prefer accurate quality. Fast labels reuse
sprites in a long-lived session. Stitching limits output to 16,777,216
pixels by default. Raise `max_canvas_pixels` only after budgeting memory
for the panorama and intermediate buffers.

Use versioned upload IDs and review image size and compression settings
when migrating. The server accepts only managed notification providers.
For direct Python sessions, expose custom SMTP only to trusted definitions
with a destination-restricting connector and scoped secrets.

## Vendor settings and prompts

V2 uses the same process settings as V1. Set these environment variables
before starting the inference server.

| Variable | Default | Scope |
|---|---:|---|
| `WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS` | 8 | Concurrent requests in one VLM block invocation |
| `WORKFLOWS_VLM_SEGMENTATION_MAX_POLYGON_VERTICES` | 500 | Maximum vertices per polygon before the decoder skips it |

An explicit `max_concurrent_requests` on a block overrides the default in
either direction. Independent invocations have separate limits. Standalone
Python hosts can install these settings through `configure_process` before
first use, as in V1.

The OpenAI-compatible endpoint allowlist and environment-secret access gate
still use the host environment.

Each VLM block creates its direct HTTP client on the first direct request
and reuses it across concurrent calls. A block that only uses the platform
proxy never creates a direct client. At session shutdown the block closes
any client it created. The host owns the lifetime of injected clients.

When a provider explicitly reports an output token limit, the affected
image keeps its available raw text and any token counts exposed by the block.
The block returns `error_status=True` and `predictions=None`, even if the
text contains complete boxes. The OpenAI-compatible block uses its existing
string error field and returns a nonempty message alongside the text.
A token limit alone triggers neither a retry nor the engine's `on_error`
handler. Check the error field before using raw text downstream.

When the provider gives no token-limit signal and the detection decoder
recovers complete boxes from malformed JSON, it returns those boxes with
`error_status=True`. A caller that requires a complete result must check
the flag even when predictions are present.

The same partial-result rule applies to valid JSON containing a mix of usable
and unusable boxes or polygons. A detection with zero width or height after
coordinate conversion and rounding is unusable. A box one pixel wide and
one pixel high remains valid. An explicit empty list succeeds. A nonempty
list with no usable entries yields `error_status=True` and `predictions=None`.

### Standalone VLM formatters

Use `roboflow_core/vlm_as_detector@v2` or `roboflow_core/vlm_as_classifier@v2`
to convert JSON text or a decoded dictionary into native predictions.
Both return `predictions`, `error_status` and `inference_id` without another
model call. If the provider already supplies predictions, use them directly.
Raw text alone does not carry the provider's token-limit status.

For a Florence-2 object detection step named `florence`, add this step
when the model's processed-image coordinates match the input image.

```json
{
  "type": "roboflow_core/vlm_as_detector@v2",
  "name": "boxes",
  "image": "$inputs.image",
  "vlm_output": "$steps.florence.parsed_output",
  "model_type": "florence-2",
  "task_type": "object-detection"
}
```

The same step accepts `$steps.florence.raw_output`. Florence-2 returns
geometry in processed-image pixels. A static crop or resize inside the model
package can change that coordinate system. The formatter cannot undo those
transforms. Pass an image in the matching frame or map the coordinates
before formatting. The parser requires equal box and label counts for
labelled tasks and skips zero-area boxes without rounding.

For classification, provide `image`, `vlm_output` and the ordered `classes`
list. A single-label answer can be `{"class_name": "cat", "confidence": 0.9}`.

### VLM classification IDs

Only IDs in the configured `classes` list are stable across images when
the list and its order stay the same. V2 appends unexpected labels to each
prediction's `class_names` mapping and confidence vector. With
`classes=["dog", "cat"]`, ID `2` can mean `bird` in one image and `truck`
in another. Resolve extra IDs using that prediction's `class_names` before
grouping results across images. This follows V1 tensor behavior. Clients
migrating from V1 NumPy should check for IDs at or above `len(classes)`
instead of checking for `-1` in classification results.

### SAM3 interactive prompts

SAM3 interactive accepts points on the outer image boundary. Video prompts
must fall within the pixel grid. To use one set of prompts for both, require
`0 <= x < width` and `0 <= y < height`.

## Migrating SAM video workflows

The V1 SAM2 and SAM3 video blocks gained an `output_format` selector for
serialized masks. V2 returns native predictions and does not accept this
selector. V1 SAM3 visual workflows that use the new single `box` or `mask`
inputs need adaptation before running in V2. The V2 visual inputs remain
`points` and `boxes`.

## Host controls for concurrent sessions

Share a single `WorkerThreadBudget(limit=16)` from `roboflow_workflows.v2.engine`
across sessions via `PipelineOptions(worker_thread_budget=budget)`. Choose
the limit for your host. A pool reserves its workers together and raises
`ContractError` on insufficient capacity. Source, dispatcher and reaction
threads are outside this limit. Omit the budget to retain the default.
Set `record_trace=False` at session creation when consumers do not need
individual trace events. Observers can use `on_step_settled` for aggregate
counts and terminal errors.

The default object cache permits immediate decoder buffer reuse. Only use
`ObjectCache(stream_ordered_cuda=True)` if the producer reuses the buffer on
the cache write stream or explicitly waits for that copy before reuse.
Readers establish a dependency on their current CUDA stream.

Host adapter authors can call `platform_ports()` in
`roboflow_workflows.v2.blocks.roboflow_platform.ports` to enumerate the
seven resource names and their expected protocols. Provide adapters only
for the resources the workflow needs. The older `platform_client` interface
is separate.
