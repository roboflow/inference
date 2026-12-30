# Changelog

This is the canonical changelog for the `roboflow-workflows` package, including
blocks, dependencies, and execution-engine behavior. Add engine behavior changes
under `## Unreleased` → `### Execution engine`; one entry is sufficient.

Package releases record their bundled execution-engine compatibility version,
which can remain unchanged across package releases. The package version and
engine version are separate; workflow and block compatibility use the engine
version. The mapping starts with package `0.2.2` below.

Earlier engine changes and migration guidance remain in the
[historical execution-engine changelog](https://docs.roboflow.com/workflows/developer-guide/developer-guide/execution-engine-changelog).
See the [engine release rule](../.cursor/rules/execution-engine-version-changelog.mdc)
for contributor and maintainer responsibilities.

## Unreleased

- **V2 models** — Negotiate postprocessing options and native segmentation
  grids with compatible workers. Share the forward phase across image tasks
  and the keypoint serializer across V1 and V2. Keep supported SAM3 text
  masks compressed through selection.
- **V2 blocks** — Validate annotation parameters by field, avoid cold label
  sprite caches for one-shot CPU requests and optimize velocity history
  updates. Expose a catalogue of platform port protocols and defer inline
  upload preparation until after quota checks.

- **V2 Gemini** — Add `gemini-helium` to the existing v6 block and use a 300-second timeout for direct Google requests. Managed requests keep their existing timeout.

- **V2 query diagnostics** — Explain how to map clip-local segments through `sampled_frames` when a V1 query requires the cumulative timeline used by `ActionRecognitionPropertyExtract`.

- **V2 Dynamic Crop** — Validate predictions once per batch and use aligned row views to avoid repeated metadata scans and full-frame mask copies per crop.

- **V1 enterprise Kafka** — Latest mode retains the newest matching key across both bounded backlog scans.

- **V2 model blocks** — Classification v3 restores the confidence threshold at serialization. Action recognition accepts fractional frame periods and half-open spans, and budgets selected copies. The default model cache rejects local code packages and direct local storage loading unless the host explicitly enables them.

- **V2 provider support** — Align Claude, Gemini, OpenAI and Muse model choices with V1, forward the OpenAI service tier, and preserve the first occurrence of duplicate class names.

- **V2 credentials and sinks** — Environment secret access requires both the environment flag and a host-provided `EnvironmentSecrets(allowed_names=...)` resource. Hosts may use `StaticSecrets` instead. Managed email and SMS fail before queueing without a platform client. Twilio uses a 30-second timeout. Webhooks validate JSON and redact transport errors. Monitoring backs off after workspace failures.

- **V2 tracking and geometry** — Rate Limiter v1 defaults to a shared cooldown. Use `scope: source` for independent cameras. Detection differences honor row labels, measured gaps are symmetric, class locks update keypoints, and custom skeletons fall back to vertices. Missing tracker frame rates default to 30 FPS with a warning.

- **V2 image boundaries** — Hosts can restore native provenance after decoding with their image codec. Validate image and mask dimensions before allocating raster buffers. Collapsed predictions retain the requested output coordinate system.

- **V2 server block policy** — The Inference server now uses V1 block categories and historical names when applying disabled block rules to V2 ports. Discovery and validation exclude blocks that require unsupported server resources. The standalone Python catalogue remains available.

- **V2 segmentation** — Dynamic Crop preserves native instance masks in crop coordinates when prediction output is requested. Detections List Rollup merges masked children without losing their masks.

- **V2 visualizations** — Halo Visualization uses the same per-pixel alpha as V1 with Supervision 0.30.

- **V2 vision language models** — Qwen VLM v4 supports Qwen 4 Max on OpenRouter and checks reasoning levels per model. The Claude v5 default now matches V1 at `claude-sonnet-5-5`. Explicit model selections are unchanged.

- V2 Dynamic Crop skips translating unused prediction outputs, and Detection Classes Replacement gathers winning scores across single-label crop classifications in a batch.

- **Opt-in V2 model ownership** — Add `ManagedModels` for host-owned, pinned direct models from the optional in-process model manager. Native phased execution and the existing `ModelCache` default remain unchanged. Hosts must finish sessions and external output consumers before closing the owner. Untrusted packages require an explicit host opt-in, disabled by default.

- **V2 combined detection visualization** — Add `roboflow_core/detection_visualization@v1` to draw boxes and labels in one step with shared palette parameters. Accurate rendering preserves the existing accurate box-then-label chain; explicit fast quality uses portable fast implementations with documented outline raster differences. Existing blocks and defaults are unchanged.

- **V2 empty coarse masks** — Return an empty full-image mask raster when no instances remain, preserving device and frame metadata without interpolating zero channels.

- **V2 annotation singleton columns** — Normalize noncanonical singleton inner strides before packing prediction columns as bytes, preserving exact integer class IDs and allowing single-detection visualization outputs.

- **V2 visualization consolidation** — Replace the five prototype detection painters with `accurate` and `fast` implementations of `roboflow_core/bounding_box_visualization@v1` and `roboflow_core/label_visualization@v2`. Accurate rendering remains the default. Fast boxes use approximate tensor outlines; fast labels cache opaque sprites and use reference rendering for other styles. Both retain canonical parameters, image metadata and copy ownership. Prototype type identifiers and the public drawing intermediate are removed; old prototype workflows must use the canonical blocks. Batch amortization, fused painting and input mutation remain separate follow-up work.

- **V2 model package layout** — Move `blocks.language` to `blocks.models.vision_language_models` and group the seven `blocks.models.roboflow_*` model families under `blocks.models.roboflow_platform`, dropping the `roboflow_` prefix from each Python family package. Public `roboflow_core/...@vX` block identifiers and parameters are unchanged.

- **V2 block definitions are explicit** — Block parameters, output declarations and ordinary execution now live in their family/version module. Shared model, geometry, drawing, state and transport algorithms remain shared. Concrete `Params` classes replace thin declaration bases. Some schema titles and direct Pydantic validation headers therefore change to `Params`; obsolete inherited descriptions are removed. Parameter validation and workflow compiler diagnostics are preserved.

- **V2 model configuration per call** — Model IDs, package IDs and configuration options now have one value for the entire image batch of a block invocation. Images and per-image user prompts remain batched; list-valued configuration such as class filters is one list for the call. Scalar input selectors can choose a different model or configuration on the next call. Per-image configuration selectors are rejected during compilation; use separate model steps for different models. A selected `None` model ID raises an error; it no longer skips an image. Direct empty image batches do not load or call a model. Custom instance-segmentation subclasses receive a call-local `ModelInput` in `_segmentations(network_input, raw_output)`, replacing `ModelGroup` and its per-row grouping fields.

- **V2 catalogue names and versioned packages** — Use `roboflow_core/...@vX` identifiers and organize block implementations by category, family and version. Ported blocks use their originating V1 family/version; native V2 blocks have distinct versioned identities. Matching identifiers do not imply identical V1/V2 parameters or runtime behavior. V1 is unchanged.

- **V2 mask consensus bounds** — Mask-derived consensus boxes use half-open pixel extents, preserving single-pixel masks and the full width and height of downstream crops. Continuous box coordinates are unchanged.

- **V2 nearest-neighbor coordinate checks** — Reject known conflicting image identities, crop offsets, resize scales or camera sources before computing distances. Distances, cutoffs and ties remain in the shared local pixel frame; callers align predictions upstream. Missing metadata remains unknown.

- **V2 provider error redaction** — Stability AI adapters redact provider-echoed API keys before shortening error diagnostics and discard original secret-bearing exception chains.

- **V2 retained default discovery (opt-in)** — Export and register the existing retained image, geometry, code, embedding/depth/OCR, generation, annotation, sink, notification and Secret-store blocks through the public catalogue. Construction retains caller-owned models and transports; service and device qualification remain separate. Retired families stay excluded.

- **V2 final active tail discovery (opt-in)** — Register the existing Qwen3.5 VLM, ten active language providers, seven analytics/motion blocks, ONVIF and three decorative drawing blocks through the public catalogue and package exports. Language outputs and input-only Secret values have explicit kind registration. Buffer maps to the existing `roboflow_core/window@v1` operator. Models and industrial transports remain caller-owned; optional SDKs and services are acquired only by explicit active operations. Real services/models/devices, supported-runtime qualification and retained family limits remain separate. V1 behavior and defaults are unchanged.

- **V2 platform metadata, search and events (opt-in)** — Add custom metadata, visual search, visual search classification, vision events and event bundles to default V2 discovery and class exports. Hosts supply explicit ports; compilation and schema discovery create no providers. Metadata and search retain their documented synchronous/sequential baseline. Examples 94 and 97 use fake ports; real services and release builds require separate qualification.

- **V2 drawing discovery (opt-in)** — Register trace/heatmap and polygon-zone/line-counter/reference-path visualization blocks in `create_catalogue()` and expose their classes from the V2 block packages. Whole-frame history is bounded per source; counter drawings share current producer geometry validation and per-image count selectors. See development examples 73 and 74. V1 remains unchanged.

- **V2 segmentation discovery (opt-in)** — Register `roboflow_core/mask_edge_snap@v1`, `roboflow_core/segment_anything@v1`, `roboflow_core/sam3@v3`, `roboflow_core/sam3_interactive@v1`, `roboflow_core/segment_anything_2_video@v1` and `roboflow_core/sam3_video@v1` in `create_catalogue()` and expose their block classes through the V2 block packages. SAM models come from the caller-owned `models` resource; hosted execution is deferred. Video steps require an explicit `max_session_frames` policy; frame/source limits do not bound bytes or objects per frame, and tracker identities belong to an episode. SAM3 concept peak-memory bounds and real-backend/device qualification remain open. See development examples 83, 86 and 107.

- **V2 Roboflow platform discovery (opt-in)** — Register asset attributes, dataset upload and model monitoring in `create_catalogue()` and export their three block classes. Hosts supply explicit ports and credentials; active calls without the required port fail with actionable guidance. Examples 95–96 use local fake ports; release builds and real platform services require separate qualification.

- **V2 local VLM and direct OCR discovery (opt-in)** — Add opt-in Florence-2, Moondream2, Cosmos 3 Edge, current unified Qwen v4 and direct Google Vision OCR adapters. Florence exposes decoded text and explicit grounding coordinate modes while retaining auto/V1 defaults. Local models use host-owned cache; provider transports and credential boundaries stay explicit. Real-model/provider/device qualification is separate. Examples 109 and 110.

- **V2 Action recognition discovery** — Register `roboflow_core/roboflow_action_recognition_model@v1` in the opt-in catalogue and export `ActionRecognitionBlock`. Caller-loaded local models classify bounded clips; see development example 106.

### Execution engine

- Share the fused box and label renderers and their PyTorch fallbacks
  between V1 and V2.

- Require numeric operands for V2 UQL `Multiply`. Strings and sequences
  no longer repeat, and booleans are rejected. Use `ToNumber` before
  `Multiply` for numeric text and supply `other` as a JSON number.
- Skip V2 background Dataset Upload snapshots for one second after a host
  quota denial for the same project, quota name and limits. Inline uploads
  still consult the host on every sampled call.
- Add an optional `reference` selector to V2 Continue If to choose the
  source and observation time for `stop_delay` in multi-input workflows.
- Share one anonymous source across batch positions and runs for V2 Delta
  Filter, per-source Rate Limiter and delayed Continue If. Supply explicit
  source IDs to preserve independent histories for separate cameras.
- Skip API key validation for V2 Dataset Upload and Asset Library Attributes
  when the step sets `disable_sink=true`. Enabled calls still require a key.
- Reduce worst-case comparisons in V2 OCR stitching's `collimate` mode
  from cubic to quadratic by skipping completed lines. Preserve reading
  order, including ties.
- Add `roboflow_core/rate_limiter@v2` to Workflows V2. Choose automatic,
  observation, media or capture timing for shared or per-source cooldowns.
  Existing `@v1` workflows retain their timing behavior.
- Remove the retired V2 Llama Vision and Qwen 3.5 and 3.6 OpenRouter
  implementations. The default catalogue is unchanged. For direct imports,
  migrate to `roboflow_core/openrouter@v3` with the provider's `model_id`.

- Restore `roboflow_core/vlm_as_detector@v2` and
  `roboflow_core/vlm_as_classifier@v2` in the default V2 catalogue. Both
  accept JSON text or a decoded dictionary without another model call.

- V2 VLM decoders discard zero-area boxes, including boxes that collapse
  after clipping or rounding, and flag the affected result.

- V2 VLM detection and segmentation results flag skipped entries while
  retaining valid boxes, labels and masks. Empty lists remain successful.

- V2 detection decoders flag partial recovery from malformed JSON while
  preserving complete boxes and their row identities.

- V2 VLM blocks preserve available text and token counts on provider-reported
  output token limits, flag the affected result and suppress predictions.

- V2 VLM blocks create a direct HTTP client only on first use and share it
  across requests within the block. Proxy-only calls skip client creation.

- V2 VLM blocks honor the V1 host settings for concurrent requests per
  step and segmentation polygon vertex limits. An explicit block concurrency
  value continues to take precedence.

- V2 dynamic crop, visualization and geometry blocks share coordinate
  mapping calculations. Each block retains its existing frame checks.

- V2 reinitializes a missing private processing record and reports
  `processing_state_lost` with reason `record_missing` when the current
  state owner previously loaded or stored that record. The event includes
  the source ID for named partitions.

- V2 hosts can set a sliding TTL on Redis state keys. Renewal happens on
  successful writes or optionally reads. Expiration remains disabled by default.

- V2 passive submissions now start with fresh engine-owned state. Use
  `plan.create_session(state_lifetime="session")` for continuity across calls.
  Active sessions retain state. Stateful implementations can declare ordered
  access, source partitions, native or serializable storage and failure behavior.
  Anonymous HTTP images no longer consume named camera capacity. Release async
  handler payloads retained by chained exceptions.

- **V2 typed inputs and predictions** — Add geometry, binary, image keypoint,
  frame metadata and credential kinds. Support native oriented detection,
  polygon suppression, exact transformed corners, explicit axis projection
  and oriented visualization. Managed references require an opted-in port.

- **V2 scalar kinds** — Added `float_zero_to_one`, `roboflow_model_id`,
  `roboflow_project`, `roboflow_solution`, `inference_id`, `parent_id`,
  `prediction_type` and `top_class`. These can feed their respective
  `float` or `string` ports. Generic values cannot satisfy narrower ports
  by name alone.

- **V2 plugin discovery** — `Catalogue.from_modules()` logs and excludes
  blocks, sources and operators whose declared engine version range excludes
  the installed engine. Compilation reports the mismatch for the type or any
  alias. Explicit catalogue construction still rejects incompatible entries.

- **V2 requires ready values** — Workflow inputs, bound event fields and
  block and phase results reject futures and awaitables, even when complete.
  Resolve deferred work inside the producer. Pipeline submissions still
  return futures.
- **V2 handler input ownership** — Async handlers now share read-only
  snapshots of overlapping event bindings by default. Set
  `execution.input_ownership` to `"private"` for the previous per-handler
  copy behavior, especially when mutating inputs. Sync handlers continue
  to borrow by default. Both modes support all three ownership choices.
- **V2 state machines** — Choose first-use restore and retained-state update
  policies, recover a deleted record into a declared state, and observe
  machine lifecycle events. Explicit resets and recovery rotate the record
  generation so previous stamped decisions become stale. Older two-field
  records remain readable and acquire a generation on their next transition.
- **V2 alignment** — Select a shared timestamp with ordered `align_by`
  preferences and optional tolerance overrides. Live runs can bound waits,
  resolve overflow and switch reference inputs during outages. Observe
  alignment lifecycle events through handlers, machines and observers.
- **V2 failure isolation** — Configure block recovery globally or per step.
  Strict mode checks invocation isolation during compilation. Best effort
  reports limitations in plan warnings. Output groups and reaction handlers
  have separate failure policies. Observe handler failures through system
  events and SAM video session changes through step events. Existing defaults
  remain in place. See [runtime behavior](V2_RUNTIME.md).

- **V2** — Sources can publish disconnect, retry, recovery and exhaustion
  events to observers, handlers and source-scoped state machines without a
  data pulse. The built-in tracker family and velocity block restart their
  per-camera history on a new connection generation. Managed state persists.

- **V2** — Add opt-in strict dynamic definition conflict handling, shared
  pipeline worker budgets, trace suppression and step settlement callbacks.
  Coordinate session updates with active resets and group CUDA recording
  transfers into bounded staging buffers. Add opt-in stream-ordered CUDA
  image snapshots for the object cache.

- **Rendering** — Share tensor box and label primitives across V1 and V2. Keep V1 imports for callers and remove scalar device uploads from opacity blending.

- **V2 runtime and compiler** — Aggregate parameter errors, validate compiler dependencies, share selector and path checks, bound repeated RLE validation, and reduce per-crop validation work. Reuse sliding-window indices and retire finished pipeline stages.
- **V2 server** — Sanitize missing-input errors, share declaration keys with the parser and describe saved child references. Legacy schema and dynamic-output routes ignore the version when V2 preview is disabled.
- **V2 blocks** — Reset tracker and analytics histories when requested, share model parameters and palette declarations, defer inline server upload pixel conversion until quota admission, restrict heatmap work to the active area and separate ONVIF transport from motion control. Visual search classification runs up to eight CPU queries concurrently on ports that opt in. Direct Python callers can instantiate `VisualSearchClassifier` for execution. Workflow definitions keep the same type.

- Share keypoint metadata and mask encoding helpers with the server adapter and keep the classification inference ID consistent across outputs.

- **V2 review fixes** — Validate compiled plans and dynamic outputs, isolate session state, propagate passive pipeline context and support recording projections. Eight stateless analytics blocks support demand pruning. The default catalogue records secret names only. Remove the ambiguous unversioned dataset upload alias and accept integer webhook timing selectors.
- **V2 models and rendering** — Allow hosts to bound dynamic model loads with `ModelCache(max_models=...)`, release closed model sessions, handle constant depth maps and render grayscale inputs in color. Share drawing work in detection visualization and cache small QR codes per block.

- **V2 schemas** — Mark parameters accepting secret selectors as private, including fields that also accept literal credentials. This metadata guides clients and does not redact stored workflow definitions.

- **V2 execution** — Speed up nested literal copies and plan lookups, serialize nested query parameters in workflow descriptions, normalize event validation failures and avoid a CUDA synchronization during mask materialization. Guard allocations for resize, perspective correction, mosaics, slicing and template matching.
- **V2 processing** — Convert CPU images directly between OpenCV and CHW planes, draw square boxes directly on CPU canvases, bound mask counting and merging, and compare sparse CPU masks using their foreground bounds.
- **V2 tracking** — Path deviation keeps the latest distance row and restarts on a changed reference path. Smoothing keeps individual track rows. Polygon raster caching is bounded. Skip unused event-log serialization and provide migration guidance for retired tracker IDs.

- **V2 input and invocation behavior** — Missing values for required typed parameters fail before steps run. Strict consumers skip null scalar port payloads as they do null batch elements. Use `allow_none=True` to consume nulls. Typed groups keep known indices while omitting null children their kinds reject. Tuple literals containing mutable objects are private to each call.

- **V2 session ownership** — Direct runs on the same session cannot overlap. Sessions close engine-created blocks and factory products with synchronous close hooks on shutdown, construction failure, and reset. Caller-provided objects stay open. Distinct implementation factories no longer share default resources.

- **V2 compiler limits** — Bound input dimensionality to eight axes and window size to 10,000. Traverse deep step and state machine dependencies iteratively and reject malformed type fields with definition diagnostics.

- **V2 active execution** — Settle failed worker runs, restore delivery gates after graph updates and use one control version for work selection. Per-source admission defaults to the larger of two or the pipeline's maximum in-flight count. Reaction callbacks reject self-blocking overflow. Incomplete recordings are withheld after write failures and replay cleanup attempts all releases.

- **V2 compilation** — Workflows with repeated selectors no longer retrace every path through the graph during mutation checks. The compiler skips this analysis when no input is mutated and reuses results within each compilation otherwise. Conflict warnings and strict validation still apply.

- **V2 workload discovery** — Built-in blocks now describe operations, resource dependencies and runtime restrictions before execution. Unresolved dataset project selectors remain visible. Custom blocks without declarations continue to report unknown work. No workflow migration is required.

- **V2 coalesced `run_many` calls (opt-in)** — An `Implementation` may define `run_many(self, *, invocations)` alongside its required `run`. Eligible run-mode steps pass the admitted scalar argument mappings of one run in one call, after validating every row. Eligibility requires a prunable, non-control block with no batch-accepting refs, mutation, events, retained inputs/outputs or selected `managed_state`. Original row arguments, indices, output placement and canonical contracts remain unchanged. The call has one batched context (use `source_id_at`), one whole-call pipeline stage and one physical trace; `wants` queries apply to every row. Ready results produce ordered logical observer callbacks and retain logical step invocation counts. `errors.InvocationBatchError(position)` can attribute a synchronous failure to its original row and cause. Call or readiness failure produces no row callbacks; output-field validation follows callbacks, and observer exceptions cannot undo earlier callbacks. There is no scalar retry after a batch starts. Implementations retain responsibility for submitted work on failure; the engine does not drain remaining futures.

- **V2 overlap analysis and crop rollup (opt-in)** — `create_catalogue()` registers `roboflow_core/overlap_analysis@v1` and `roboflow_core/detections_list_rollup@v1`. Overlap reports intersection/reference-area records and follows the reference entry metadata; callers supply comparable coordinates because no alignment is performed. Masks use their longest contour at an explicit CPU reference boundary, with selective reference-mask requests. Crop rollup maps child predictions into the parent frame, merges boxes, dense/RLE masks, views or native keypoints, preserves empty-family layout and validates child alignment and lineage. Known crop lineage overrides V1's integer-offset fallback; nested masks use the parent canvas. The float32 IoU prefilter can differ from latest V1 at higher-precision or threshold boundaries. Examples 57 and 58 document the contracts and CPU boundaries; no speedup is claimed.

- **V2 catalogue: tracking, shapes, measurements and image processing (opt-in)** — `create_catalogue()` adds 27 ports of latest V1 blocks: `trackers` library variants (`roboflow_core/trackers_sort@v1`, `roboflow_core/trackers_bytetrack@v1`, `roboflow_core/trackers_ocsort@v1`, `roboflow_core/trackers_botsort@v1`); track consumers (`roboflow_core/track_class_lock@v1`, `roboflow_core/stabilize_detections@v1`, `roboflow_core/velocity@v1`); `roboflow_core/image_stack@v1`; circle, corner, dot, ellipse, triangle and halo (`roboflow_core/halo_visualization@v2`) painters; distance, size, mask-area and pixel-colour measurements; grayscale, blur, threshold, morphology and contrast blocks. The retired `roboflow_core/byte_tracker@v3` identity is excluded from default V2 discovery; use `roboflow_core/trackers_bytetrack@v1`. V1 remains unchanged; README 61 compares the trackers. Deliberate differences from V1: annotation `color_axis: TRACK` draws an unchanged image for a frame with zero rows; size rejects masks whose raster differs from the prediction's image and malformed reference polygons; distance and mask-area calibration must be finite; halo clips saturated pixels instead of wrapping. CPU tensors use V1's OpenCV for blur, morphology, adaptive threshold and halo blur; other devices copy to the host where V1's algorithm requires it.

- **V2 custom Python representation policy** — The default representation policy accepts dynamic blocks declaring `tensor_compatibility: tensor_native` and passes V2 images and native predictions unchanged; no NumPy or Supervision conversion. `allow_local_code=True` is still required. A host policy derived from the base `RepresentationPolicy` still rejects `tensor_native` unless it overrides `check_compatibility`; the error names the policy and the remedy. Example 66.

- **V2 selected-parameter constraints** — Preserve bounds declared on selector alternatives, including selectors inside containers. A selected value cannot bypass those bounds through a permissive literal alternative; valid selected payloads keep their identity.

- **V2 configuration errors and source history** — Reject a bare selector during compilation when a block requires a list or dictionary of selectors, with an example of the accepted form. Window diagnostics explain how passive workflow inputs declare a stationary axis. Frame delay exposes a literal `max_sources` limit (default 256); exceeding it raises `FrameHistoryCapacityError` before the rejected call copies data or changes history, instead of silently evicting another source; earlier calls in a failed batch may already have advanced their histories. Reset clears the retained histories. Cache descriptions explain default-source sharing, the missing-value sentinel and the absence of automatic expiry. Examples 50–56 document these rules.

- **V2 routing, history and prediction comparison (opt-in)** — The standard catalogue adds switch, delta and rate-limiter gates; image copying and frame delay; object-cache get/set; detection consensus and difference; and embedding change/outlier sampling. Stateful blocks derive source identity from the relevant input even when another selected parameter has no metadata. Cache blocks share one lazily created cache per session; callers can supply a cache explicitly, and a processing reset recreates only the session-owned default. Direct image copies preserve device, spatial metadata and CUDA readiness. Blocks declare retained inputs/outputs so mutation diagnostics include buffers kept across calls. Difference retains V1's greedy matching and documents its float32 threshold boundary; sampling defines constant/zero-vector behavior and finite-window rank limits. Examples 50–56 exercise these capabilities.

- **V2 passive history (opt-in)** — A source-free session can retain operator history across calls when each operator declares `passive_max_emissions = 1`, reads one upstream domain, and uses a supported flush policy (`Window.partial="drop"`). Emitted work continues in the submission's existing worker team. Warming outputs are `None`; a gate filtering an emitted collection produces `[]`. Row counts follow selected output lineage. Cancellation consistently aborts admitted submissions; failed history requires processing reset. Example 55 demonstrates copying reusable image buffers before retaining them.

- **V2 CUDA label patch selection** — Label painting weighs extra patch dispatches against copying a larger enclosing region. The portable heuristic now groups the tested medium-density layout on CUDA, trading some Thor latency in that layout for a larger Orin improvement. CPU/MPS retain area-based selection; pixels and public block contracts are unchanged.

- **V2 query and formatter clarification** — Static query definitions validate at workflow compilation without being recompiled for each selected payload; selected template placeholders still validate at invocation time. Classification property descriptions distinguish single-label numbers from multi-label lists and name `top_class_confidence_single` for numeric gates. CSV discovery and examples explain gated final rows and constant-only columns; templates document how present `None` renders. No V1 behavior changes.

- **V2 catalogue: V1 block ports (opt-in)** — `create_catalogue()` of `roboflow_workflows.v2.blocks` registers ports of the latest V1 blocks, plus a native semantic painter: crops, slicing and preprocessing (`roboflow_core/absolute_static_crop@v1`, `roboflow_core/relative_statoic_crop@v1`, `roboflow_core/dynamic_crop@v1`, `roboflow_core/image_slicer@v2`, `roboflow_core/image_preprocessing@v1`); classification, multi-label classification, keypoint, instance and semantic segmentation models beside object detection; region and parent mapping (`geometry`); prediction filters and transformations (`transforms`); detection combine and merge (`combine`); the UQL gate `roboflow_core/continue_if@v1`; formatters (property definition, expression, string template, CSV, first non-empty value, current time, JSON parser); and the `annotations` painters (nine V1 visualization ports and `roboflow_core/semantic_segmentation_visualization@v1` for native class grids). The existing 21 types keep their classes and contracts. Where a prototype and a port are related, both stay registered under different types: `roboflow_core/continue_if_boolean@v1` takes a ready boolean and `roboflow_core/continue_if@v1` a UQL condition; `roboflow_core/simple_box_visualization@v1` and `roboflow_core/simple_label_visualization@v1` remain fast prototypes beside the ports `roboflow_core/bounding_box_visualization@v1` and `roboflow_core/label_visualization@v2`. Their class descriptions now say which is which. `roboflow_workflows.v2.blocks.LabelVisualizationBlock` is still the prototype; the port is exported there as `AnnotationLabelVisualizationBlock`. The package also exports every newly registered block class, `TIMESTAMP_KIND` (output kind of `roboflow_core/current_time@v1`, registered with that block) and the gate's `HoldCapacityError` and `ObservationOrderError`; `control` and `formatters` export them too, and `formatters.BLOCKS` lists all seven formatters. Building the catalogue loads no model and creates no resource; model blocks still read the host's `models` resource. Examples 42–49 use `create_catalogue()` and add only their own stand-in blocks. The generic engine, catalogue duplicate rules and V1 registration are unchanged.

- **V2 native data foundations (opt-in)** — `FrameRef` describes the image a prediction was made on (id, size, parent and workflow-root mapping, mosaic sources, video metadata) without reading pixels; `FrameRef.prediction_metadata()` adds a versioned `workflows_v2_frame` record next to the legacy keys, and `frame_of` reads it back and rejects records that disagree with the legacy keys. `PredictionRows` is an opt-in carrier of a native prediction plus aligned `(N, ...)` tensor columns (kind `prediction_rows`); one row selection applies to both. `native_semantic_segmentation` carries the unchanged `SemanticSegmentationResult` (label grid and winning confidence); the per-class RLE `semantic_segmentation_prediction` is unchanged. `NATIVE_KINDS` now lists every native carrier, so it also includes `native_semantic_segmentation`, which has no V1 tensor-native counterpart. A semantic grid of a cropped or resized image refuses `root`/`parent` output conversion instead of losing data. `create_catalogue()` registers both kinds, and the `*` media wildcard serializes, decodes and converts both through their own kinds. Row selection no longer imports V1 `tensor_native`. Recording codecs `v2/PredictionRows@1` and `v2/SemanticSegmentationResult@1` are added. Example 38 demonstrates frames, rows and semantic results.

- **V2 model cache and detector selection (opt-in)** — `ModelCache` loads each distinct `ModelRequest(model_id, model_package_id)` once, with concurrent identical misses sharing one load; a failed load is not cached and the next call retries. `auto_model_loader(**options)` imports `inference_models.AutoModel` lazily on first load. A host can still pass a plain mapping of loaded models; it never loads. `roboflow_core/roboflow_object_detection_model@v3` takes `model_id` and an optional `model_package_id`, each a literal or a string selector; each non-empty batch uses one model request and one `pre_process`/`forward`/`post_process` sequence, preserving image order. Its predictions now carry the `FrameRef.prediction_metadata()` frame record (source, video time and root geometry) besides the existing model metadata, class names and prediction type.

- **V2 mask providers (opt-in)** — `roboflow_workflows.v2.data.masks` adds `GridMaskProvider`, `DenseMaskProvider` and `RLEMaskProvider` behind `mask_provider_of`. A caller asks for binary instance masks the same way for low-resolution score grids, dense masks and COCO RLE; each answer states whether it is the representation's reference result or a labelled approximation. `SegmentationView.select` now uses the shared row selection: it copies selected row-metadata dicts, shares tensors for an identity selection and validates detections with the object detection kind. Example 40 demonstrates the providers.

- **V2 query foundation (internal)** — `roboflow_workflows.v2.blocks.query` validates existing UQL JSON once and evaluates it on plain Python runtime values. Literals that need prediction, image, frame-metadata or zone adapters fail at compile time with an "adapter pending" error. No filter, transformation or expression block uses it yet. Example 41 demonstrates validation and evaluation.

- **V2 package layout and alpha import migration** — Opt-in V2 code lives in `roboflow_workflows.v2`: `engine` (compilation, execution, sources, operators, reactions, state, recording and updates), `data` (batches, kinds, images, native predictions, masks and `ContractError`), `blocks` and `recording_codecs`. The temporary `roboflow_workflows.execution_engine.v2` namespace is removed, including its forwarding modules; imports through it now fail. Use `from roboflow_workflows.v2.engine import ...` for engine APIs, `roboflow_workflows.v2.data` for data APIs and `roboflow_workflows.v2.blocks` for packaged blocks. Discover the packaged catalogue with `Catalogue.from_modules(["roboflow_workflows.v2.blocks"])`. `data` imports no engine runtime, `engine` imports no block family, and importing `roboflow_workflows.v2` loads neither. `ContractError` is defined in `roboflow_workflows.v2.data.errors`; `engine.errors` re-exports the same class. Classes and V2 logger names use canonical modules. Block contracts and their digests are unchanged; V1 behavior, imports and defaults are unchanged.

- **V2 implementation contributions (opt-in)** — A host can add implementations to an existing V2 block without changing its class, its catalogue or any workflow definition. `Catalogue.with_contributions([ImplementationContribution(...)])` returns a new catalogue whose description of the block lists the added `Implementation` classes before its own, in the host's order. A contribution names the block's canonical type and its `contract_digest`, a versioned digest (`v1:sha256:...`) of the parameter schema and selectors, outputs, effects and events that ignores documentation, `Params` and nested model class names, aliases, metadata and module paths. A different contract, digest version, alias, an implementation that restates the contract, narrows `run()`, requests `managed_state`, repeats a name or serves a quality label the block's own implementations do not serve is rejected; `Catalogue.contribution_problem` reports the reason without raising. Selection by target capabilities and quality labels, plan pinning and selected-only resource resolution are unchanged. Each added `ImplementationSpec` records an `ImplementationOrigin` (provider, version, contract), shown by `describe()` only for contributed implementations, so plan comparison requires a reset when the provider or its version changes, and also when the block's implementation list changes without changing its selection; re-applying identical contributions preserves the graph. `Catalogue.merge` keeps one block class once when its implementation lists match and now rejects different lists instead of silently keeping the first. A contributed implementation must match the block's recorded parity criterion and its readiness, lifetime and mutation rules (`contributions` module documentation). Example 37 adds a host-supplied box painter to `roboflow_core/simple_box_visualization@v1` with pixel-identical output. Catalogues without contributions, their descriptions and V1 are unchanged.

- **V2 parallel workflow branches (opt-in)** — `PipelineOptions.max_workflow_parallelism` adds reusable worker teams for independent ready branches and their joins, including nested workflows. Its default is 1; the engine owns `max_in_flight * max_workflow_parallelism` execution threads, including team leaders. Pipelined temporal operators admit downstream emissions separately, allowing progress with `max_in_flight=1`; pending emissions participate in drain, updates and cancellation. A worker that finishes a pulse runs the next waiting one itself, so a chained emission costs no extra dispatcher round trip. Older control versions run first, then deeper pending operator emissions, while preserving order within each domain. The keyword-only `max_pending_operator_pulses` guard defaults to 4096 pending emissions and fails the active run with an attributed error on overflow; it bounds a count, not retained bytes. Compilation includes output readers in conflicting-mutation diagnostics and logs successful compilation warnings once per plan scope. Conflicts remain warning-only by default and warnings add no ordering; strict rejection is opt-in. Example 36 demonstrates branches, operators, live updates, drain and cancellation. V1 and serial execution defaults are unchanged.

- The V2 ByteTrack block accepts an explicit nominal `frame_rate` for live sources whose decoder reports no finite positive fps. Without an override it uses source metadata. The value scales the lost-track buffer; it is not processing throughput and does not age tracks for frames dropped upstream.

- V2 live-update assessment compares nested handler and retrospective plans against equivalent catalogues by their runtime contracts. Recompiling an unchanged capture/replay workflow no longer falsely requires a reset or fails as unsupported. Changed runtime kind validators and providers remain conservative; recording codecs cannot be changed or removed across an update, while unrelated additions are allowed. Live changes during recording remain unsupported.

- The opt-in V2 catalogue includes batched, phased object detection with caller-loaded models, per-source ByteTrack with an explicit source bound, separate box/label painters and a fused detection painter. Drawing can share prepared detections; in-place labels declare their mutation. Painters draw with the V1 tensor primitives on CPU and CUDA; a host can add other implementations through catalogue contributions. Painter steps take no `backend` parameter; a definition that still sets it fails compilation with a message naming the removed field. Painters join pending work on the caller CUDA stream and bound sprite caches across changing image widths. These blocks do not download or own models; legacy block registration and defaults are unchanged.

- The opt-in V2 Python API supports execution sessions as context managers, exposes host-facing execution/resource/update errors and the update receipt, and documents explicit video-source catalogue discovery. Session exit keeps the existing rule that active runs and pipelines must finish first; caller-owned model and service resources remain caller-owned. Legacy engine selection is unchanged.

- **V2 explicit processing reset of idle sessions and live runs (opt-in)** — `ExecutionSession.assess_update(plan)` tells, without constructing anything or writing state, whether an update preserves the graph, needs a reset or is unsupported, listing separately what rules out a preserving update (`preserve_blocked_by`) and what rules out a reset (`reset_blocked_by`), and what a reset would replace and keep (steps, operators, handler sessions, controls, managed state and per-step resource sources). `prepare_update(plan, reset=True)` and `update(plan, reset=True)` construct every step and handler session again in a fresh resolver: block-local state restarts, `Factory` values are created again, caller values are passed again. Engine-owned managed state starts fresh with declared defaults; replacement assessments distinguish closing the previous engine-owned service from leaving previous caller-owned state untouched. A caller's service is kept with its values or explicitly replaced by an isolated one (another backend or namespace), and is never cleared or closed. Resets that would change state defaults on a kept service, or split a source from the state it shares, are refused with named reasons. The control panel object stays: controls declared alike keep their values at the commit, others start at their defaults. Each change now reports `requires` (`preserve`, `reset`, `unsupported`), in the same words as `PlanDiff.kind`; `breaking` is read from it, older `PlanChange(..., breaking)` calls keep working, and a preserving update never resets. Results, sessions and receipts report a `processing_version` next to `graph_version`; receipts carry the reset's `receipt.cleanup`, a read-only `updates.Cleanup` (`state`: `pending`, `done` or `failed`; `errors`, `finished_at`, `wait(timeout)`) that cannot close, cancel or finish the engine's retirement, and `receipt.cleanup_failures`, for idle and active resets alike. Changed sources, inputs and recording remain unsupported. Applied candidates no longer keep their instances alive. `ActiveRun.apply_update` applies a reset candidate live: operators and reactions are built before the cut, then steps, operators, reactions, stage gates and domain progress are replaced while sources, readers and workers stay open; operator ordinals continue per name, ended sources are told to the new operators and partial windows are dropped, never flushed. The replaced reactions refuse later signals. Old processing closes in a documented order (run reactions, run operators, session reactions, engine-owned state) on a background thread that is started before the cut; a reset that cannot start one is refused with nothing changed. While a retirement is pending, the session refuses another reset, idle or in this or a later run; preserving updates still apply. `receipt.cleanup_failures` lists every cleanup failure known so far, also of a cleanup that finished after the call returned. The new reactions refuse signals until the resume. The new reaction runtime gets no second `started` event, and the assessment names the handlers subscribed to it (`handlers_on_started`); state machines initialize on their first event. The reset boundary is host-quiescent, not device-quiescent: the engine waits for declared futures and adds no device synchronization. `Block` documents that a reset constructs a new instance while the old one may still run, and drops the old one without a close or `reset_state()` call. Active receipts add raw `called_at`, `cut_at`, `drained_at`, `resumed_at` stamps and the durations `admission_pause_seconds`, `drain_after_cut_seconds`, `call_to_resume_seconds` and `run_build_seconds`; `drained_seconds` and `paused_seconds` keep their earlier meaning, from the start of the boundary reservation, so they include its lock waits. Resets are refused when a retained source and the new processing would hold different values of one resource (`source_resource_shared`, `source_resource_overridden`), compared by the values themselves under full resolver precedence and including handler-plan steps, so one object passed under two keys (`log` and `demo.log`) counts as shared; when a replacement state on another backend object has the current namespace (`state_isolation_unknown`); or when a replacement state uses the backend of the engine-owned state, which the reset closes (`state_backend_closes`). A live run that records (`recording_run`) or whose sources all ended (`sources_ended`) rules a reset out at assessment and preparation; the idle session can reset once the run finished.

- **V2 additive graph updates (opt-in)** — Compare compiled plans and prepare compatible additions while retaining existing block instances, local and managed state, controls and session resources. Idle sessions use `ExecutionSession.apply_update` or `update`; running active sessions use `ActiveRun.apply_update` to pause admission, drain admitted work, publish the new graph and resume with sources and temporal buffers retained. New prunable consumers can extend an unchanged control’s closure. Only added steps are constructed; incompatible edits are rejected, and results carry a `graph_version` separately from the control version. Active updates support handler patches and bounded waiting, and reject recording runs. Open passive pipelines must close before an update. Closing a busy session is rejected; closed sessions reject execution and updates. Examples 29 and 30 demonstrate retained state, new output demand, temporal windows, timeout/retry and rejection.

- **V2 source identity and observation time** — Active sources can read their declared name from `Source.source_name` before `open()`. Source authors can import `engine_observation()` and `ENGINE_CLOCK_ID` from `roboflow_workflows.v2.engine.sources` to timestamp individual members of a collected batch; the previous `roboflow_workflows.v2.engine.active.execution` imports remain available. The source lifecycle documentation now distinguishes construction on the caller thread from `open`, `read` and `close` on the reader thread.

- **V2 causal reset of shared static steps** — In a pipelined active run with several sources or operators, a `reset_on_enable` member that reads only workflow inputs runs in every source's route. A newer pulse from one source could reset it while an older pulse from another source was still upstream; the older call then ran against the reset instance. The pulse that resets such a member now first waits until all work admitted under older control versions has finished. Only pulses that reach such a member before its reset wait; ordinary updates, `keep_ticking` controls and source-bound members do not wait. A cancelled or failed run no longer raises a `TypeError` from the reset guard's abort check.

- **V2 tensor serialization** — Recording and native JSON outputs now accept singleton and empty tensor views with non-unit strides, including one-detection model results. Dtypes, shapes and values are preserved; existing recording and wire formats are unchanged.

- **V2 capture and retrospective analysis (opt-in)** — An active V2 definition can declare a root `recording` of selected output groups into a local file directory, and one `retrospective` stage that reads it later. The engine writes each delivered group in order during delivery, before user handlers. It keeps named fields, layouts, filtered entries, original source/temporal context and pulse identity. Images, tensors and native predictions are stored as binary tensors and decoded on the CPU. `Catalogue(codecs=...)` registers codecs for new payload types; a payload without a codec, a changed group schema, an existing directory and an unfinished recording fail explicitly. Workflow replay requires the lossless `block` policy; `latest` is rejected before replay starts. A workflow retrospective reads recorded fields as `$sources.<group>.<field>` through `plan.retrospective.start(...)`. Every replay has new block instances and fresh managed state, and never constructs or calls capture-side sources or blocks. Python retrospectives (`run_python`) iterate the whole recording lazily and repeatably, or receive one call per saved chunk, and register their own result files. Completed and gracefully stopped recordings are replayable; recording, failed and cancelled ones are rejected. Example 20 demonstrates capture, threshold replays, windows, two aligned sources, both Python modes and the error cases on synthetic CPU data. Definitions without these sections, and V1, are unchanged.

- **V2 events, reactions and managed state (opt-in)** — Blocks can declare events and emit them with source and temporal context. Separately compiled handler workflows run synchronously or through bounded asynchronous queues, with visible delivery, drop, failure and snapshot counters. Active runs accept external signals and expose workflow-defined state machines, including handler-selected transitions protected against outdated decisions. Graceful stop drains admitted event cascades; cancellation discards waiting work. Injectable global and per-source state provides atomic single-key operations in memory or through the optional Redis backend (`roboflow-workflows[redis]`), with caller-controlled sharing and explicit backend failures. Examples 17–19 demonstrate the behavior with two synthetic cameras, interactive acknowledgement/reset and real Redis clients in multiple processes. V1 remains unchanged; workflows without these features do not create reaction workers or state connections.

- **V2 payload lifetime and execution overhead** — Remove reference cycles created while building entries and projecting results. Completed runs no longer retain images and predictions through these helpers until cyclic garbage collection. Avoid a second traversal of resolved plain inputs and validate selectors without per-call selector objects; runtime mapping checks use the standard ABC. Validation, output metadata and serial/pipelined behavior are preserved.

- **V2 bounded pipelining (opt-in)** — `PipelineOptions(max_in_flight=...)` lets different runs or pulses of one V2 session execute at different stages at once, while serial execution stays the default and the reference. Every step, phase, operator push and group delivery admits one call at a time, in order per source (or per passive pipeline). So a stateful block sees its calls in order, while frame 1 can run phase A as frame 0 runs phase B. `phase_overlap = False` on a block or implementation holds one gate for its whole call. Active runs take `session.start(..., pipeline=PipelineOptions(...))` with a per-source `block` (lossless, bounded read-ahead) or `latest` (newest pending value only, dropped values counted) overload policy, plus `cancel()`. Passive sessions take `session.pipeline(options=...)`: a context manager whose `submit` returns a `Future` once an idle worker accepts the run, raising `PipelineFullError` when none is free in time. While a pipeline is open, `session.run` and a second pipeline raise. A failed submission aborts the pipeline; runs waiting behind it fail with `PipelineAbortedError`, and running block calls finish. Observer and error-handler callbacks of a pipelined run are serialized; `current_pulse_run_id()` attributes them. Counters report retained and executing work, stage waits, drops and result age. They count work items, never bytes or device memory. In an active definition, mutating a workflow input in place is now reported (warning by default, `MutationConflictError` with `mutation_conflicts="error"`), because every pulse shares it; serial behavior is unchanged. Development examples compare serial and pipelined ResNet-18 runs on CPU and MPS; no CUDA behavior or speedup is claimed.

- **V2 block phases and implementation selection** — Blocks can declare private acyclic phase graphs alongside explicit `run()` methods. Opt-in phase execution uses the existing passive, nested and active execution paths, with invocation-local intermediates and phase-attributed failures. Class-owned alternatives are selected at compile time from a declared target; plans explain the choice and resolve only the selected constructor resources. Introspection lists implementations and phases without loading models. Phase execution is serial in this version; ordinary blocks and V1 defaults are preserved. Runnable tensor-native ResNet-18 examples exercise CPU and optional MPS execution.

- **V2 alignment, windows and temporal blocks** — Active V2 definitions can declare root-level `operators`: `roboflow_core/align@v1` pairs samples of several inputs on a named clock (nearest within a tolerance, `drop`/`partial` for missing inputs, as named fields or an `[N]` batch) and `roboflow_core/window@v1` collects successive samples into one T axis, with a held parent-level reference and `drop`/`emit` for partial windows. Operator outputs (`$operators.<name>.<port>`) run through the same graph with their own pulses, causes, gates, output groups and nested workflows. Every operator input has an explicit retention bound; exceeding it or using incompatible clocks raises an operator error. Non-increasing timestamps increment the late counter and are dropped by default. Set `late="fail"` to report an operator error. Windows accept only stationary layouts without an existing T. Block outputs declare `first`, `last` or `selected` context policies; `Selected`/`Selection` choose members by full logical index, and a selection stays a collection even with one member. New V2 blocks: `roboflow_core/static_crop@v1`, `roboflow_core/best_frame@v1` and `roboflow_core/top_k_brightest@v1`; `roboflow_core/mosaic@v1` takes the last member's timestamp. Passive definitions accept explicit timestamped `[N,T]` inputs and reject operators. Operators are root declarations only in this version. Existing V1 behavior is unchanged.

- **V2 finite sources and output groups** — Add class-owned source declarations and an opt-in active execution path alongside passive invocation. Independent sources deliver named output groups with source identity, pulse identity and indexed timestamps; one shared graph preserves block state, nested workflows and conditional execution. Finite runs support bounded admission, cooperative stop/drain and attributed failures. Unaligned cross-source consumers are rejected pending explicit synchronization operators. Existing V1 behavior and passive V2 definitions remain unchanged.

- **V2 tensor-native media** — The opt-in V2 catalogue accepts tensor-backed images and all eleven native prediction/tensor kinds. Crop and resize operations preserve image identity and spatial transforms through nested workflows; prediction outputs can retain own coordinates or restore workflow-root coordinates with anisotropic scaling. Faithful serialization preserves native dtype, shape and provenance, including empty values; wildcard outputs handle native carriers, and the legacy `numpy_array` label accepts tensor-native depth values. Composite mosaics retain source-tile provenance and reject ambiguous restoration to contributing roots. V2 image block authors use `ImageData.tensor_image` and explicit pixel export at visualization boundaries; existing RGB NumPy workflow inputs remain accepted. Existing V1 behavior, defaults and dependencies are unchanged.

- **Opt-in Workflows V2 sequential engine** — Add class-owned block parameters and configuration selectors, pure compilation, persistent execution sessions, nested workflows, indexed batching and conditional execution. Selected values retain identity and are checked against kinds, shared field constraints and custom validators; literal normalization happens during compilation. Nested input boundaries retain kind checks and codecs; whole-child gates also govern forwarded outputs and their consumers. Configured outputs retain their declared kind validators and codecs. Resources support scoped factories, including constructor defaults. Dynamic blocks support session-shared state (explicitly shareable across sessions), execution context and input/output representation policies; `tensor_native` requires a capable policy. V2 has its own catalogue and structural/workload introspection. Development examples compare sequential V1/V2 behavior and exercise CPU image workflows. Select it through `roboflow_workflows.v2.engine`; existing V1 defaults, discovery and execution remain unchanged. The earlier V2 draft's detached registry and `inputs`/`config` syntax are replaced by class-owned parameters and flat steps.

### Fixed

- Blocks that raised an error on a grayscale image, such as the output of Convert
  Grayscale, now return what they return for the same image in BGR: the Mask, Halo,
  Background Color, Heatmap, Crop, Model Comparison, Rich Label, Icon and Grid
  visualizations, SIFT, SIFT Comparison v2, Convert Grayscale, Morphological
  Transformation v1, Template Matching, Dominant Color, Dynamic Crop with
  `mask_opacity`, and BoT-SORT with `enable_cmc`. These visualizations return a BGR
  image also when there is nothing to draw.
- Blur, Pixelate, Text Display, Anomaly Heatmap and Camera Focus v2 now accept the
  `(H, W, 1)` image that Morphological Transformation v1 returns.
- Polygon Zone and Line Counter visualizations no longer fail when one step
  receives both grayscale and color images of the same size.
### Added

- Data Aggregator v1 can now report cumulative counts and numeric statistics per video on every frame with `interval_unit="cumulative"` and `video_reference_image`. Distinct values, distinct counts and value frequencies remain interval-only. Workflows saved with `interval_unit="cumulative"` require the release containing this change (or newer) and fail validation on older servers.

## `0.10.0`

Bundled execution engine: `1.22.0`.

### Added

- Oriented Object Detection Model and Oriented Box Visualization now appear
  in their respective Workflow Builder categories. Search for `OBB` or
  `rotated bounding boxes` to find both blocks.
- Expose `detection_id` through `DetectionsPropertyExtract` and `ExtractDetectionProperty` to join tracker IDs to original predictions and filter individual detections by ID.
- Allow `image_slicer@v2` to preserve timestamps and stable per-tile video IDs for fixed grids with `preserve_video_metadata=True`.
- Add `roboflow_core/mistral_vlm@v3` with Mistral 5 Nano and Flash (`low` by default, `high`, `max`) and Mistral Large 4 (default model, `high` only) via OpenRouter. When upgrading Large 4, remove `reasoning_effort` or set it to `high`. Existing v1 and v2 workflows keep their original settings.

### Changed

- SAM2 and SAM3 video blocks now read tensor box prompts in bulk to reduce
  CUDA synchronization when a frame contains multiple detections.

### Fixed

- The query language models no longer fail when two threads use them for the first time together. Seven models in `core_steps/common/query_language/entities/operations.py` (`OperationsChain` and the models that it contains) built their schemas on first use, and that build is not thread-safe. On a new server, two requests at the same time could fail: `POST /workflows/blocks/describe` answered HTTP 500 (`AssertionError: this is a bug! please report it` from `model_json_schema()`), and workflow execution could fail in `execute_operations` with `AttributeError: type object 'OperationsChain' has no attribute '__pydantic_core_schema__'`. The schemas are now built at import. They are unchanged.
- Workflow JSON now preserves `perspective_transform` for oriented detections
  after resizing, rotation, flipping, deskew or perspective correction,
  including after a crop. With both `coordinates_system: parent`
  (the default) and `coordinates_system: own`, `image` gives the dimensions
  used by the returned boxes. Projected detections include `original_image`
  when the original dimensions are known. To draw boxes on the original
  image, apply the inverse of `perspective_transform` to each corner.
- After Camera Calibration or Stability AI Outpainting, an explicit null
  `perspective_transform` means the original coordinates are unavailable.
  Use `coordinates_system: own` to draw on the processed image.
- Dynamic Crop v2 keeps the source prediction in the input image's coordinates.
  Its source prediction and detections on its source image can be combined
  even when the mapping back to the original is unavailable.
  Saving oriented detections with `coordinates_system: own` now preserves the
  crop offset and original size so Detections Combine can reuse them.
  Older results without an offset can still match a top-left crop of the
  same size. For other crops, regenerate the results to include the offset.
- Detections Combine accepts equivalent oriented box transforms even when
  one matrix is multiplied by a tiny nonzero scale factor. It keeps
  `original_image` when either input provides it.
  It reports an input error if the original dimensions disagree or if it
  cannot verify that both sets of oriented detections use the same image
  coordinate system.

### Execution engine

- Engine `1.22.0` records oriented box mappings in pixel-edge coordinates.
  A full-width box spans 0 to the image width, including after a flip.
  `copy_and_replace` checks for canvas size changes only when the original
  pixels are already in memory. It never loads the source just to compare
  sizes. If the sizes differ and the block supplies no mapping,
  `perspective_transform` is null. Copies that preserve the same pixel
  grid can still be combined even when the original mapping is unknown.
- After Camera Calibration, resizing or warping a crop starts a new coordinate
  system for oriented boxes. Detections Combine now returns the same box
  positions in either input order when combining corrected predictions with
  new detections on the warped image.

## `0.9.0`

Bundled execution engine: `1.21.0`.

### Added

- Add Claude Opus 5.6 and Sonnet 5.6 to `roboflow_core/anthropic_claude@v6` for all existing tasks and instance segmentation with disconnected regions and holes.
- `roboflow_core/decision_model@v1` answers a yes/no, multiple-choice or scoring question with GPT-6 Luna or Gemini Decision 2. A threshold turns the probability of yes into a boolean for Continue If and Expression. Gemini Decision 2 can also evaluate the preceding video from a Video Clip Recorder anchor.

### Deprecated

- Roboflow Custom Metadata (`roboflow_core/roboflow_custom_metadata@v1`) and Model Monitoring Inference Aggregator (`roboflow_core/model_monitoring_inference_aggregator@v1`), because Roboflow Model Monitoring is being removed. Saved Workflows that use them still run. Use Roboflow Vision Events to record predictions with custom metadata.

### Fixed

- Blocks that read JSON from a VLM answer no longer fail when the model adds a note with coordinates in brackets after the JSON, for example `[]` followed by `Note: the animal at [94, 245, 638, 773] is a fox.` A note after the JSON is ignored, including corrections written in prose or as bare coordinates. If the note contains another object or list of objects, the answer is read as before.
- A clip whose window already ended when it is requested no longer waits for another frame if the frame after the window was skipped, either because the encoder's queue was full or because `clip_fps` left it out. The recorder closes the window once the frames queued before it are encoded. Decision Model asks for such a clip while the stream waits for its answer, so that frame could not arrive: the clip timed out after 5 seconds and the block returned no answer.
- Google Gemini blocks (`roboflow_core/google_gemini@v4` to `@v8`) now wait up to 300 s, not 120 s, for an answer
  when the step uses your own Google API key, so long generations no longer fail with a read timeout. Steps on the
  Roboflow managed key are unchanged.
- Google Gemini blocks (`roboflow_core/google_gemini@v4` to `@v8`) no longer start the queued requests of a step after
  one of its requests fails, on both your own Google API key and the Roboflow managed key. The step fails with the same
  error, without first waiting for requests whose answers it would discard. Requests already running are not interrupted.
- Gemini 4 Helium in the Google Gemini blocks (`roboflow_core/google_gemini@v6`, `@v7` and `@v8`) now uses `gemini-helium`, the id Google serves. `0.8.2` sent `gemini-4-helium`, so every run of that model failed with a 400. Workflows that select `gemini-4-helium` must select `gemini-helium`.
- Bounding Rectangle (`roboflow_core/bounding_rect@v1`) passes an empty prediction set through. A frame where the segmentation model found nothing comes with no mask, and the block used to raise `ValueError: Mask missing`, which stopped the workflow.
- Text Display (`roboflow_core/text_display@v1`) accepts a workflow input or a step output for `font_scale`, `font_thickness`, `padding` and `border_radius`. Linking any of the four used to raise `TypeError` during validation, which the hosted API returned as a 500 `Internal error.` Linked values follow the same limits as fixed ones, and a value outside them fails with an error that names the field.

## `0.8.2`

Bundled execution engine: `1.21.0`.

### Added

- Add Gemini 4 Helium (`gemini-4-helium`) to the Google Gemini blocks (`roboflow_core/google_gemini@v6`, `@v7` and `@v8`) with `low`, `medium`, `high`, `xhigh` and `max` thinking levels and instance segmentation.

## `0.8.1`

Bundled execution engine: `1.21.0`.

### Removed

- Withdrew Action Recognition Model v3 (`roboflow_core/roboflow_action_recognition_model@v3`) and the `ActionRecognitionPredictionsPropertyExtract` and `ActionRecognitionPredictionsToDictionaries` query operations, which `0.8.0` shipped, because a stream reset could report an interrupted action on new footage. Existing v1 and v2 workflows keep their behavior.

## `0.8.0`

Bundled execution engine: `1.21.0`.

### Added

- Add Qwen4-35B-A3B via FP8-only OpenRouter routing to the Qwen VLM block (`roboflow_core/qwen_vlm@v5`) with `none`, `low`, `high` and `xhigh` reasoning levels.
- SAM2 and SAM3 Video Tracker blocks accept `output_format="rle"` to preserve holes and disconnected regions in serialized masks. The default `"polygons"` emits the largest contour. Both formats connect to blocks that accept instance segmentation predictions.
- SAM3 Video Tracker (`roboflow_core/sam3_video@v1`) can start visual tracking from a single XYXY pixel box or a COCO RLE mask in the workflow JSON or a workflow parameter. Labeled points can refine the single box. Both literal and parameter-supplied single-object seeds require `first_frame`. A box must overlap the frame by at least one pixel on each axis. A mask must match the frame size, include foreground pixels and be used on its own. For each video, the block checks the seed against the frame that consumes it before it loads weights; a bad seed is a runtime input error (HTTP 400). When a restarted stream rejects the seed or fails to prompt, the block drops that video's previous session, so later frames prompt again instead of tracking from the previous stream. These inputs require the corresponding `inference-models` update (`0.44.0` and earlier lack both arguments).

### Fixed

- The default in-memory workflows cache now sweeps expired entries periodically on writes, so entries that are never read again no longer accumulate.
- Muse Ember 1.1 in the Meta VLM block (`roboflow_core/meta_vlm@v4`) now calls `meta/muse-ember-1.1`. OpenRouter withdrew the `meta/muse-ember-1.1:free` endpoint on 2026-12-16, so every run of that model failed with a 404, or was refused by the Roboflow managed proxy. The model is now billed at OpenRouter's paid rate.

## `0.7.0`

Bundled execution engine: `1.21.0`.

### Added

- Add GPT-6.3 Astra to the OpenAI block (`roboflow_core/open_ai@v9`).

### Execution engine

- `ExecutionEngine.init` has a new parameter, `run_single_step_waves_inline` (default `False`). With `True` and a host-provided `executor`, a wave of one step runs on the thread that calls `run()` instead of being submitted to the executor. The engine submits every step to the host's executor and waits for it, also when the wave holds a single step, so a linear workflow pays two thread hand-offs per step; the parameter removes them. It is for a host that runs one workflow run at a time on a pool of its own, such as a video stream pipeline. With the default nothing changes: every step of every wave goes through the host's executor, whose size keeps bounding how many steps run at once across concurrent runs. A host that shares its executor between concurrent runs to bound them, such as an HTTP server, should leave the parameter off. With the parameter on, results, step errors and `contextvars` propagation are the same as through the executor: the step still runs inside its own copy of the caller's context. What differs is the thread: a block in a one-step wave runs on the thread that called `run()`, so raw `threading.local` state it sets lands there, `ExecutionObserver.step_scope()` is entered there, the profiler records the same events, but the `step_execution` event of that step and the events recorded inside it carry the calling thread's id (`tid`) instead of a pool worker's, and the executor does not bound how many one-step waves run at once across concurrent runs. Waves of two or more steps, and runs without a host executor (the engine's own per-run pool), are dispatched as before, with or without the parameter.
- The order in which a compiled workflow's steps run is established once and reused by every run. Each run used to copy the execution graph and derive the order again. The order depends only on the compiled graph, which does not change between runs; what each run owns (its position in the order, step outputs, branch masks) is still created per run. Results are unchanged. A host that modifies a compiled workflow's `execution_graph` in place between runs is not supported: the order established on the first run is kept.

### Changed

- `WorkflowImageData.numpy_image` is much faster for an image held as a tensor with more than one channel, which is what every block that reads pixels pays once per frame when `ENABLE_TENSOR_DATA_REPRESENTATION` is on. The tensor is now copied to host memory as it is and OpenCV interleaves the colour planes; before, numpy reversed the channels three bytes at a time. In a local measurement with a CPU tensor, a 1920x1920 frame converts in 0.2 ms instead of 7.3 ms. The returned array holds the same bytes as before and is still contiguous, writeable and independent of the tensor. Single-channel images already took a fast path and are unchanged.
- Visualization blocks with a colour palette (Bounding Box, Label, Mask, Dot and the other blocks built on `ColorableVisualizationBlock`) resolve the palette once per `(color_palette, palette_size, custom_colors)` and keep it; the 64 most recently used combinations are kept. supervision builds `sv.ColorPalette.DEFAULT`, `ROBOFLOW` and `LEGACY` from hex strings on every access, the blocks read the attribute twice, and the tensor-native Bounding Box and Label blocks asked for the palette on every frame. The colours are unchanged. `getPalette` still returns a new palette object on every call, with its own list of colours; the `sv.Color` objects in that list are now shared between calls, so a caller must not modify one in place.
- Bounding Box Visualization (`roboflow_core/bounding_box_visualization@v1`) paints square-cornered boxes on a CUDA image with one Triton kernel launch and one small table upload per frame, where it used about 25 torch operations. The pixels are the same, including where boxes overlap (the later box wins). On an NVIDIA L40S with a 1920×1920 frame the painter's host CPU time per frame falls from about 440 µs to about 60 µs at 10 boxes and from about 760 µs to about 170 µs at 300 boxes. The first frame with boxes compiles the kernel (about one second, once per process). The previous torch painter still draws rounded corners, images on other devices, frames with more than 1024 boxes or borders thicker than 64 pixels, and everything when Triton is not installed or the kernel cannot be compiled.
- Label Visualization (`roboflow_core/label_visualization@v1`) pastes labels with square-cornered backgrounds (`border_radius` 0, the default) on a CUDA image with one Triton kernel launch and one small table upload per frame, where it used about ten torch operations. The pixels are the same, including where labels overlap (the later label wins). On an NVIDIA L40S with a 1920×1920 frame the paste's host CPU time per frame falls from about 180 µs to about 60 µs at 10 labels and from about 1.1 ms to about 0.7 ms at 300 labels; preparing the labels on the host, the larger part of the block's time, is unchanged. The first frame with labels compiles the kernel (about one second, once per process). The previous torch paste still handles rounded backgrounds, images on other devices, frames with more than 1024 labels, and everything when Triton is not installed or the kernel cannot be compiled.

## `0.6.0`

Bundled execution engine: `1.20.0`.

### Added

- FastPlateOCR (`roboflow_core/fast_plate_ocr@v1`) reads plate crops with the XS
  or S global v2 model. It returns plate text by default and can also return
  the predicted country or territory, region confidence, and per-character
  confidences. Trailing padding can be retained. The block runs locally in the
  Workflow worker.

- Add Muse Ember 1.1 to the Meta VLM block (`roboflow_core/meta_vlm@v4`).
- Google Gemini v8 (`roboflow_core/google_gemini@v8`) and OpenAI v9 (`roboflow_core/open_ai@v9`) are new block versions with an `oriented-object-detection` task. Gemini v7, OpenAI v8 and every earlier version keep the manifest and the behavior they shipped with, so a workflow that pins one of them is unchanged. The task takes `classes` (OpenAI also `output_classes`) and a new `class_heading` input, a mapping of class name to whether the class has a front. A strict response schema has the model return one rotated rectangle per instance as `cx`, `cy`, `length`, `width` and `angle_deg` (clockwise direction of the main axis), in absolute pixels of the uploaded image: the downscaled PNG that `object-detection` uploads for OpenAI, the original JPEG for Gemini. `predictions` are native `oriented_object_detection_prediction` detections, with ordered corners, a front flag per row and the `class_heading` completed for every class, so Oriented Box Visualization and the native serializer apply to them. A class with a front keeps a full-circle angle; a class without one is written with its longer side first and an angle in half a turn. Like the other absolute-coordinate formats, detections get confidence `1.0`. Each side is scaled back by the factor of its own axis, since an upload's size is rounded per axis, and an entry is skipped like a malformed one when its box collapses (a side that vanishes next to a large coordinate) or has no overlap with the image; a box that crosses an edge is kept. The upload is built from the pixels the workflow already holds, so an image given as a URL is not fetched a second time, and the answer is decoded with the size of that upload. Gemini rejects `google_code_execution` for this task.

- The same two new block versions accept `reference_examples` for the `oriented-object-detection` task. An annotation takes an optional `obb`, the native `[center x, center y, width, height, angle]` of an oriented prediction: pixels of the example image, `angle` in radians clockwise from +x, `width` along the heading. A box given as `obb` alone gets the `x`, `y`, `width` and `height` of its axis-aligned box, so a whole oriented prediction is a valid annotation, and the manifest schema of both blocks accepts an annotation given as `obb` alone. The schema requires positive oriented side lengths and accepts a null `obb` only alongside a complete horizontal box. Gemini gets the example images with each rotated outline drawn and a triangle on the front edge of the classes that have a front. OpenAI gets crops cut along the rotation and turned upright, the front on the right, or the long side horizontal for a class without a front. The task's `class_heading` decides which classes have a front, keyed by the labels the model answers with (`output_classes` when set). For this task every annotation of an example needs an `obb`, and a box that crosses the edge of its image is kept whole instead of clipped. The manifest shows the input for the object, keypoint and oriented detection tasks. Without examples the requests are unchanged, and so are object-detection requests with examples. Both new versions refuse an `obb` that is not five finite numbers with a positive width and height, in every task; Gemini v7 and OpenAI v8 still ignore an `obb` on an annotation, as they did.

- Python 3.14 support: `requires-python` is now `>=3.11,<3.15`.
- `WorkflowImageData.get_height_and_width()` returns `(height, width)`, the same values as `numpy_image.shape[:2]`, without converting between representations. Blocks that only need the size of an image should call it instead of `numpy_image.shape`, which copies a tensor image to host memory. An image that holds only its source (base64 string, file or URL) is still decoded through `numpy_image`.

### Changed

- Dependency ranges are wider, on every Python version: `pydantic>=2.8.0,<2.13.0`, `opencv-python>=4.8.1.78,<4.14.0`, `shapely>=2.0.4,<2.2.0`, `scikit-image>=0.19.0,<0.27.0`, `pybase64>=1.0.0,<2.0.0`. On Python 3.14 `zxing-cpp` is `>=3.0.0,<4.0.0`; older Python versions keep the previous range.
- Mask Visualization (`roboflow_core/mask_visualization@v1`) and mask-to-polygon serialization work only within the region each mask covers, and polygon-to-mask conversion of model responses fills masks directly; outputs are unchanged. Mask painting and polygon-to-mask conversion take these paths only on Supervision releases verified to match, and otherwise defer to Supervision.
- `roboflow_core/embedding_model@v1` in remote step execution against the hosted Serverless API, where deployments serve `POST /infer/embeddings` with `SERVERLESS_IMAGE_EMBEDDINGS_ENDPOINT_ENABLED`: Inference servers now bill each embedded image as a `model` usage row, except in a call that fails with a server error, and a deployment can cap the images in one request with `SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE` (no cap unless set). No block code changes; the block sends one image per request by default.

### Fixed

- SAM2 Video Tracker (`roboflow_core/segment_anything_2_video@v1`) and the `visual` mode of SAM3 Video Tracker (`roboflow_core/sam3_video@v1`) apply each prompt to the frame it arrives with. The blocks used the stream frame number as the index inside the tracking session, but every prompt starts a session that counts from 0. With `first_frame`, the first frame had no mask and the prompt landed on the second frame. With `every_n_frames` and `every_frame`, prompts after the first one could never take effect.
- Keypoint Visualization (`roboflow_core/keypoint_visualization@v1`) in `edge` mode without `edges` now draws vertices when the keypoints are known not to be a COCO person skeleton. Previously supervision's built-in skeleton was chosen by keypoint count alone, which drew COCO bones on other 17-keypoint skeletons and nothing for counts without a built-in skeleton.
- Reading an image's `size`, `height`, `width` or `aspect_ratio` with the `ExtractImageProperty` operation (for example in a Property Definition block) no longer copies the image to host memory when the image is held as a tensor. With `ENABLE_TENSOR_DATA_REPRESENTATION` on, every read used to download the whole frame from the device and copy it a second time to reverse the channels, only to return two integers. The returned values are unchanged.
- The same copy is gone from the other places that only read an image's size, which now call `WorkflowImageData.get_height_and_width()`: the VLM response parsers (VLM as Classifier, VLM as Detector and the detection decoding built into the OpenAI, Anthropic Claude and OpenAI Decisions blocks), Google Vision OCR, Visual Search Classifier, the response converters of the Segment Anything 2, Segment Anything 3 and Seg Preview blocks, the SAM video blocks' detection assembly, Detections Stitch, GeoTag Detection and `WorkflowImageData.create_crop`. Outputs are unchanged.

### Known limitations on Python 3.14

- The OPC UA Reader (`roboflow_enterprise/opc_reader@v1`) and OPC UA Writer (`roboflow_enterprise/opc_writer_sink@v1`) blocks are not supported. Their client library, `asyncua` 1.x, cannot connect to a server on Python 3.14. A workflow that uses one of them fails at compilation with `WorkflowEnvironmentConfigurationError`. A writer created with sinks disabled still initialises. Python 3.11–3.13 are not affected.
- A custom Python block whose `run` function uses an undefined name in an annotation is accepted at initialisation. Python 3.14 evaluates annotations lazily, so the error appears only if the annotation is read.

## `0.5.1`

Bundled execution engine: `1.20.0`.

### Fixed

- Oriented Object Detection Model (`roboflow_core/roboflow_oriented_object_detection_model@v1`) runs as a remote step against the hosted API. With `WORKFLOWS_REMOTE_API_TARGET=hosted` it used to raise `ValueError`; it now calls `HOSTED_DETECT_URL` through API v0 (`/{model_id}`), as the other Roboflow model blocks do. The block no longer declares the `oriented_object_detection_hosted_remote_unsupported` restriction. Local execution and remote steps against a self-hosted server (API v1) are unchanged.

## `0.5.0`

Bundled execution engine: `1.20.0`.

### Execution engine

- Add native `oriented_object_detection_prediction` with original-image float geometry and frozen class heading semantics. Native model, visualization, row filters, combination, crop offsets and serialization retain ordered fronts in NumPy and tensor carriers. Projective transforms retain ordered quadrilaterals instead of silently fitting new rectangle annotations.
- **`host_manages_block_lifecycle` init parameter.** A host sets
  `workflows_core.host_manages_block_lifecycle=True` to promise that it will call
  `close()` on the engine. The default is `False`. A block that holds a thread, or
  another resource garbage collection cannot free, reads the parameter and stays
  idle without it. The Video Clip Recorder is the first such block. Only the host
  can set it: a workflow definition or a run input cannot. A host that calls
  `ExecutionEngine.init` directly and wants video clips must pass it and call
  `close()`. Other workflows are unaffected.
- **Two-phase close.** `ExecutionEngine.prepare_close(deadline_seconds=None)` calls
  `prepare_close(deadline_seconds)` on every block that defines it, so a block can
  stop taking work and start finishing before `close()`. Hosts call it before they
  shut down their thread pools and still call `close()` after. Each phase runs at
  most once, also under concurrent calls. A failing block is logged and does not
  stop the others. Blocks without `prepare_close` and hosts that never call it
  behave as before.
- **`video_clip_anchor` kind.** An in-process reference to the video that a Video
  Clip Recorder step buffers around one frame. It serializes to metadata only
  (recorder, video identifier, frame timestamp, frame number, availability) and
  cannot be deserialized.
- **Compile-time checks for video clip anchors.** Compilation fails with
  `ExecutionGraphStructureError` when an anchor is exposed as a workflow output or
  bound into a step that runs outside the process: an inner workflow with remote
  dispatch, remote Custom Python, or a remote Roboflow model step. Compilation
  warns when a recorder sits under flow control, where it loses pre-roll. The
  tracking is conservative: when a step receives an anchor through an input that
  does not declare the anchor kind (Expression, Frame Delay, Buffer, Dimension
  Collapse), its wildcard, `list_of_values`, `dictionary` and kind-less outputs
  count as anchors. Workflows without a recorder are unaffected.

### Added

- Oriented Object Detection Model (`roboflow_core/roboflow_oriented_object_detection_model@v1`) runs native oriented-box models and outputs `oriented_object_detection_prediction`; Oriented Box Visualization (`roboflow_core/oriented_box_visualization@v1`) draws their footprints and class fronts. As a remote step the model block needs a self-hosted inference server: with `WORKFLOWS_REMOTE_API_TARGET=hosted` it declares a hard restriction and raises, since no hosted API serves native oriented boxes.
- Ten new block versions add `on_selected_model_discontinuation`: Anthropic Claude v6 (`roboflow_core/anthropic_claude@v6`), Google Gemini v7 (`roboflow_core/google_gemini@v7`), OpenAI v8 (`roboflow_core/open_ai@v8`), SpaceXAI v4 (`roboflow_core/spacexai@v4`), Kimi v4 (`roboflow_core/kimi_openrouter@v4`), Google Gemma v5 (`roboflow_core/google_gemma@v5`), Meta v4 (`roboflow_core/meta_vlm@v4`), Mistral v2 (`roboflow_core/mistral_vlm@v2`), Z.ai v3 (`roboflow_core/zai_vlm@v3`) and Qwen v5 (`roboflow_core/qwen_vlm@v5`, OpenRouter backend).
  From these versions on, a model the provider retires stays a valid value of the model field. `substitute_with_successor` (default) runs the model that replaced it and adjusts settings that model does not accept; `raise_error` fails the step: at compilation for a fixed value, at input validation for a workflow input, at execution for a value produced by another step.
  Each block keeps its own `DISCONTINUED_MODEL_TRANSITIONS` table; the mechanism is shared in `core_steps/common/model_discontinuation.py`. OpenAI v8 retires `gpt-5`: the block runs it on `gpt-5.1` sends `reasoning_effort` `low` in place of `minimal`, which `gpt-5.1` does not accept, and sends `medium` when the setting is unset, because the default is `medium` on `gpt-5` and `none` on `gpt-5.1`. The other nine tables start empty. To retire a model, remove it from the block's model list and add `"<retired>": ModelTransition(successor="<served model>")` to the table, with `adapt_parameters` when the successor rejects a setting the retired model accepted. The steps are written above each table.
- Image Stack v2 retains the newest frames when its stack size decreases.
- Pixel Color Count v2 adds explicit color and grayscale modes and rejects
  images that do not match the selected mode. The rejection is a `RuntimeInputError`,
  which servers report as a client error (HTTP 400), not as a step failure (HTTP 500).
- Perspective Correction v2 preserves separate regions and holes when transforming
  an instance segmentation mask.
- The OWLv2 Model block (`roboflow_core/owlv2_model@v1`) detects objects with an uploaded model and text prompts from each request.
  Local execution calls `ModelsProvider.run_owlv2_text`. Remote execution calls `InferenceHTTPClient.infer_from_owlv2`.
- **Video Clip Recorder** (`roboflow_core/video_clip_recorder@v1`). Keeps a rolling
  H.264 buffer of the frames a workflow processes, per `video_identifier`, and
  outputs an `anchor` per frame for the Vision Events sink.
  - A clip covers `[trigger - pre_roll_seconds, trigger + post_roll_seconds]` of
    processed frames and starts on a keyframe up to one second earlier. Both rolls
    default to 5 s and are capped at 60 s; a host can raise the cap to 300 s.
  - Other settings: `label`, `playback_speed`, `clip_fps`, `max_width` and
    `max_processing_lag_seconds`.
  - Frames are encoded with libx264 through PyAV, or with NVENC through
    PyNvVideoCodec when they are CUDA tensors and the library is installed.
  - Recording is off by default. The operator enables it per process with
    `WORKFLOWS_VIDEO_CLIP_RECORDING_ENABLED=True`. Without it the anchor is
    `unavailable:recording_disabled`, the recorder starts no thread and keeps no
    footage, and the event is sent without video.
  - With recording enabled, it records only on a host that sets
    `workflows_core.host_manages_block_lifecycle`, as stream pipelines do. On any
    other host, HTTP requests included, the anchor is
    `unavailable:unsupported_host`. With `disable_sinks` it is
    `unavailable:sinks_disabled`.
  - An encoder that keeps failing (9 frames in a row, over at least 2 seconds) is
    given up for that stream: NVENC falls back to x264, and a failing x264 stream
    reports `unavailable:no_encoder` instead of `ok`.
  - One recorder step records the first 16 streams it sees. A further stream is not
    recorded and its anchor is `unavailable:too_many_streams`.
  - The block requires engine `>=1.20.0`.
- **Video clips on Vision Events** (`roboflow_core/roboflow_vision_events@v1`, numpy
  and tensor-native variants).
  - New inputs: `video_clips` (one anchor or a list of up to 4), `video_label`,
    `confirm_ingestion` and `clip_upload_timeout_seconds` (default 55 minutes, at
    most 60).
  - New `videos` output with each clip's `video_id`, `label`, `video_status`,
    `requested_window` and `available_from`.
  - The event is posted at once with the video ids. Each clip is uploaded in the
    background as soon as its post-roll is recorded.
  - Each clip's final outcome is logged once as a `vision_event_clip_completed`
    record. It carries a clip report: requested and actual window, frames, missing
    frames by cause, and timings. With `confirm_ingestion`, a clip whose
    confirmation cannot be polled is still reported, as `put_accepted` with
    `ingestion: pending`.
  - Requests without `video_clips` are unchanged. Local Event Store mode sends the
    event without video (`unavailable:unsupported_sink_mode`).
- **Video clip settings.** The `WORKFLOWS_VIDEO_CLIP_*` environment variables switch
  recording on (`WORKFLOWS_VIDEO_CLIP_RECORDING_ENABLED`, default `False`) and set
  the roll caps, the memory and upload limits, the temp directory and the NVENC
  options. `docs/workflows/video_clips.md` lists them with their defaults and
  describes the clip contract, host support and the measured performance.
  - `WORKFLOWS_VIDEO_CLIP_BUDGET_BYTES` (1 GiB) bounds the clips of a process:
    captured, built and being uploaded. A capture counts with its estimated size
    and claims its real size as soon as its MP4 is built; a clip that no longer
    fits is released and completes as `upload_failed` with a `budget_exceeded`
    error. Recording buffers are bounded per stream and are not counted against
    it; the encoder queue holds at most 30 frames and one merged progress
    notification between two frames.

### Changed

- Native oriented object detection needs `inference-models>=0.41.0` and the `inference-sdk` release that adds it; Supervision `<0.31.0` support is unchanged.
- Dropped Python 3.10 support after interpreter EOL.
- Security maintenance, no functional change in the package code. Dependency floors move to the first release that fixes each advisory and the lockfile is refreshed to match:
  - `filelock>=4.2.1,<5.0.0` (was `>=3.20.3,<5.0.0`): GHSA-v4x8-3wr5-3wq8 (`ReadWriteLock` overwrites or unlinks files through a planted symlink or journal file), GHSA-69hj-f68j-2879 (`UnixFileLock` truncates and chmods a file another user links onto the lock path), GHSA-fq56-3cx3-fjxp and GHSA-rfpc-qcw5-3pc4 (`SoftFileLock` admits two holders), GHSA-6627-m3xw-93mp, GHSA-9c4x-gm8v-wgc4 and GHSA-m462-7rxw-wvpg (`StrictSoftFileLock` protocol directories), GHSA-j8f7-rjxc-mr56, GHSA-cwqr-hh33-gh44, GHSA-8mx5-7m5m-r77g, GHSA-9vhv-jxww-xfm5, GHSA-567q-5qvw-pf92 and GHSA-9j6q-wvj5-jgjg. Lockfile: 3.32.7 -> 4.3.2 (major version).
  - `msgpack>=1.2.3` (was unbounded): GHSA-j586-36cw-2gc2, unbounded memory leak in the C extension when map key validation fails. Lockfile: 1.2.2 -> 1.2.4.
  - Lockfile only: `hydra-core` 1.3.7 -> 1.3.8 (GHSA-wf6j-7hvr-gr93, unsafe PyYAML loading in `hydra.utils.instantiate()`), a transitive dependency through `inference-models`.
- **Operator warning: `filelock` 4 fails in two setups where `filelock` 3 worked.** Both raise `PermissionError` (`EACCES`) instead of waiting for the lock. The package locks its font cache, and `inference-models` locks the model cache.
  - Lock file in a sticky directory (mode `1777`, such as `/tmp`) that is owned by a user other than the current user and the directory owner. This affects a shared cache directory created with mode `1777` and used by containers that run as different users. Use a directory without the sticky bit, or run every writer as the same user.
  - Cache on a filesystem without `flock` support (`ENOSYS`, for example Lustre mounted with `noflock` or some FUSE daemons) where new files get group or other write bits and atomic rename-exchange is not supported. `filelock` 3 silently switched to a soft lock there. Mount with `flock` support, or make new files in the cache private to the owner.

### Fixed

- Keep native OBB image headers through filtering, combination, crop/scale/root transforms and empty selections; derive Perspective bounds from ordered corners.

- Preserve native class names across colliding model-local IDs, initialize external native input lineage, render empty tensor predictions, admit native perspective connections without rounding corners, and declare native blocks in workload discovery.

- Keep legacy oriented-corner scaling and perspective rounding unchanged; float corner transport is specific to native OBB metadata.

- Reject native oriented detections at ordinary detection conversion and input boundaries; use the dedicated native kind and model block.

- Reject native oriented detections in query-language `DetectionsShift`, `DetectionsOffset`, and `DetectionsRename` before mutation; these operations are excluded from native kind compatibility.

- Clip native Dynamic Crop extraction windows to image boundaries while retaining the complete ordered geometry relative to the visible crop.

- A video clip whose uploader worker thread cannot start completes at once as
  `upload_failed`. Its admission ticket and capture are released, and the next
  clip still uploads.
- Compact segmentation masks stay compact when converting crop predictions to root coordinates. Resizing compact predictions uses the existing nearest-neighbour sampling one instance at a time, preserving mask pixels and serialized outputs without allocating a full dense mask stack. Dense and tensor-native paths are unchanged.

## `0.4.2`

Bundled execution engine: `1.18.0`.

### Changed

- **Anthropic Claude v2 and v3 default to `claude-sonnet-4-6`, and v4 defaults
  to `claude-sonnet-5`.** Release `0.4.1` moved the three defaults to
  `claude-sonnet-5-5` and added that model to their options. Each version now
  defaults to the newest Sonnet it offered before `0.4.1`, and
  `claude-sonnet-5-5` is no longer an option in v2 to v4; use v5 for it. v1
  keeps `claude-sonnet-4-6` and v5 keeps `claude-sonnet-5-5`. Claude Sonnet 5
  does not accept `temperature`; a configured value is dropped with a warning,
  as for the other models released since Claude Opus 4.7.

## `0.4.1`

Bundled execution engine: `1.18.0`.

### Changed

- **Anthropic Claude v1 to v5 no longer offer Claude Sonnet 4.5; v1 defaults to
  `claude-sonnet-4-6` and v2 to v4 default to `claude-sonnet-5-5`.** Anthropic
  retired `claude-sonnet-4-5-20250929` on November 30, 2026, so every step that
  used it, by default or by choice, failed with the provider's `404`. Steps that
  relied on the default work again with no change to the Workflow definition.
  Claude Sonnet 5.5 is added to the model options of v2 to v4. It does not
  accept `temperature`; a configured value is dropped with a warning, as for
  the other models released since Claude Opus 4.7. v1 stays on Claude Sonnet
  4.6 because its `max_tokens` default of 450 was sized for a model that does
  not think by default. v5 already defaults to `claude-sonnet-5-5`. In all five
  versions a definition that sets `model_version` to `claude-sonnet-4-5` is
  rejected when the Workflow is validated; pick another model. In v1 the same
  applies to the aliases `claude-3-5-sonnet` and `claude-3-5-sonnet-v2`, which
  resolved to the retired model.

### Fixed

- Anthropic Claude v1 returns the first text block of the response. It used to
  read the first block of any type, which fails when a model that thinks by
  default puts a thinking block first.

## `0.4.0`

Bundled execution engine: `1.18.0`.

### Execution engine

- **`WorkflowImageData.has_video_metadata()`** (engine `1.18.0`). The new method
  tells video metadata supplied by the image's producer from the placeholder
  that `WorkflowImageData.video_metadata` returns for an image without metadata
  (frame 0 at 30 FPS). Blocks that derive time from video metadata can use it to
  pick another clock for such images. Compilation and execution of existing
  Workflows do not change. A block that calls the method must declare
  `>=1.18.0` in `get_execution_engine_compatibility()`; Rate Limiter v2 does.

### Added

- SAM3 v3: opt-in `use_compact_masks` for RLE predictions avoids allocating a dense mask stack. Defaults to false; polygon output and tensor-native predictions are unchanged. Enable only with compact-compatible downstream consumers. Detections Stitch also requires `use_compact_masks=true` to preserve compact output when all non-empty inputs are compact; dense or mixed inputs retain dense output. Polygon visualization reads compact crops directly. Compact decoding takes the canvas from the RLE `size` (matching the dense decode), Dynamic Crop densifies the selected compact mask before cropping instead of raising `TypeError`; the returned mask retains only the crop buffer.

- **Rate Limiter v2** (`roboflow_core/rate_limiter@v2`, requires engine
  `>=1.18.0`). v1 is unchanged. v2 picks the clock for the cooldown from
  `video_reference_image`:
  - no reference image, or an image without video metadata: wall-clock time.
    v1 reads the placeholder metadata such an image reports (frame 0 at 30 FPS),
    so its time never advances and it suppresses `next_steps` on every run after
    the first. This shows in long-running engines (InferencePipeline, WebRTC)
    when the reference image comes from a step that builds a new image, such as
    `stitch_images@v1`, `grid_visualization@v1` or `dynamic_crop@v1`;
  - a frame from a video file with a known, non-zero FPS: video time
    (`frame_number / fps`), as in v1;
  - a stream frame, a frame whose source is unknown, or a video file without
    FPS: the frame timestamp, as Time in Zone and Velocity do. v1 times stream
    frames that report FPS by `frame_number / fps`, so on a stream processed
    below its declared FPS v2 lets `next_steps` run more often than v1, at the
    configured wall-clock interval.

  Elapsed time is compared with the cooldown at microsecond precision, so a
  frame landing exactly on the cooldown (for example every frame at 10 FPS with
  a 0.1 s cooldown) passes, as in v1.
- Stabilize Detections v2 measures motion from bounding-box centers, so changes
  in box size alone no longer move the predicted box during detection gaps.
- Detections Merge v2 preserves the input image frame so merged boxes can be
  returned in root-image coordinates. Empty results keep image dimensions.
- Time in Zone v4 preserves the original entry time when reset is disabled,
  regardless of whether detections outside the zone are kept in the output.

### Changed

- **Credential properties are marked `private` in their manifests.** This covers
  S3 sink `aws_access_key_id` and `aws_secret_access_key`, ONVIF `camera_password`,
  the `password` of the MQTT writer (v1, v2), OPC writer, Microsoft SQL Server and
  PostgreSQL sinks, Kafka producer `headers`, and Webhook `headers` and
  `query_parameters`. Roboflow's workflow sharing strips private string values, so
  shared runs stop using the owner's value for the string fields. `headers` and
  `query_parameters` are objects, which that sharing code leaves alone for now.

### Fixed

- Detections Stitch drops cached crop-canvas `rle_mask` payloads whenever it re-anchors masks, in both dense and compact modes, so serializers encode the stitched geometry.

- Dynamic Crop and Relative Static Crop clip crop regions to image bounds before
  slicing pixels or recording origin metadata. Negative coordinates no longer
  wrap to the opposite edge; Dynamic Crop masks use the same clipped region,
  and Relative Static Crop video identities describe the visible region.
- Distance Measurement v1 reports zero when bounding-box projections touch on
  the selected axis, even when the boxes are separated on the other axis.
- Buffer v1 rejects a zero or negative `length` when validating a Workflow
  definition. Previously those values silently produced an empty history.
- Tensor-native Detections Difference v1 uses per-detection labels for class
  matching when they are present, including labels that share a class ID.
- Tensor-native Detections Classes Replacement v1 preserves each detection's
  replacement label when different text labels share a class ID. Detections
  Filter reads the per-detection label before the image-level class map.
- Stitch Images v1 sizes the panorama from both source images, so a positive
  horizontal or vertical warp offset preserves the nonoverlapping edge.
- Velocity v1 accepts empty detections without tracker IDs and preserves history
  for tracks that reappear on later frames.
- Size Measurement v1 accepts fractional coordinates in reference polygons.
- `roboflow_core/path_deviation_analytics` v1 and v2, and their tensor variants,
  now convert `triggering_anchor` to `sv.Position`. Every workflow using the
  block used to fail at runtime with `<anchor> is not supported.`, for example
  `CENTER is not supported.` for the default anchor.
- **`private` reaches the schema of Email v2, Twilio v1 and v2, and Qwen VLM v1 to
  v4.** Email `sender_email_password`, Twilio `twilio_auth_token`, Twilio v2
  `twilio_account_sid` and Qwen `api_key` declared `private=True` next to
  `json_schema_extra`, which Pydantic ignores, so the flag never reached the
  manifest. It now lives in `json_schema_extra`.
- ByteTrack blocks (`roboflow_core/byte_tracker@v1`, `@v2`, `@v3` and their tensor-native variants) initialize a video's tracker at 30 fps when its `VideoMetadata.fps` is missing, zero, negative or not finite, matching the blocks in `core_steps/trackers`. v2 and v3 used to build the tracker with `frame_rate=0`, which makes supervision remove a lost track almost immediately, so an object missed for three frames came back with a new tracker ID and line counters, time in zone and similar logic could miss or double-count it. v1 used to raise `ValueError` on every such frame. The warning is now logged once per `video_identifier`, when its tracker is created, instead of on every frame. Videos that declare a frame rate are unchanged.
- `roboflow_core/detections_nearest_neighbor@v1` accepts empty keypoint
  prediction sets on the NumPy path and returns no matches for them.
- Detections Combine (`roboflow_core/detections_combine@v1`): when **both**
  inputs are empty, the combined result now keeps the collection metadata the
  producers attached (for example `image_dimensions` and parent/root lineage on
  `sv.Detections.metadata`), so a serialised empty prediction reports the real
  image width and height instead of `null`. `sv.Detections.merge` discards
  empty inputs before merging; the block now reconciles collection
  metadata on those inputs, so agreeing values
  are preserved and conflicting or asymmetric non-empty metadata dictionaries
  raise `ValueError` instead of being dropped silently. A bare
  empty collection contributes no metadata and can be combined with a
  metadata-bearing empty. Non-empty inputs are unchanged.

## `0.3.0`

Bundled execution engine: `1.17.4`.

### Execution engine

- **Custom Python requests to Modal no longer follow redirects.** The syntax
  check and the HTTP execution request to the Modal `execute-block` endpoint,
  and the websocket connection to `wsapp`, used to follow a 3xx response and
  resend the `Modal-Key` and `Modal-Secret` headers to the host it named. A
  3xx response now fails the check or the block with `DynamicBlockError`, as
  any other unexpected status does. An endpoint set with
  `MODAL_WEB_ENDPOINT_URL` or `MODAL_WS_ENDPOINT_URL` must answer directly
  rather than redirect.
  
### Added

- Dynamic Crop v2 returns the source image and original prediction alongside each crop, so per-object records can retain the surrounding frame and its annotations.

- **Label by example for keypoint detection.** `roboflow_core/google_gemini@v6` and `roboflow_core/open_ai@v7` accept `reference_examples` for the `keypoint-detection` task.
  - Each annotation lists its `keypoints`: `[{"class": <keypoint name>, "x": ..., "y": ..., "occluded": false}]`, leaving out the keypoints the instance does not show. `occluded` is set by you and defaults to `false`. A keypoint prediction can be passed as it is, but its `confidence` is ignored and it has no `occluded`, so each of its keypoints is drawn as visible: first remove the keypoints the instance does not show and mark the hidden ones `occluded`. `class_id`, counted from 0, picks between keypoints that share a name. The names are checked against `keypoint_schema`.
  - The block draws each instance's skeleton on the examples: its edges, a filled dot for a visible keypoint and a hollow ring for an occluded one, each numbered by its position in the class skeleton. The text before the examples maps the numbers to the keypoint names. Gemini gets whole images, OpenAI crops of the instances, 256 to 512 pixels on the long edge.
  - The examples of one request draw at most 20,000 keypoints and skeleton edges together; a larger request is refused before any example image is loaded. An edge listed more than once in `keypoint_schema` is drawn once.
  - An example takes at most 5,000 annotations, for object detection too. Object-detection examples and requests without examples are otherwise unchanged.

- Action Recognition Model v1 and v2 support REMOTE step execution. Both
  keep per-video state in the workflow, read the sampling contract from model
  package metadata, and send each window to `/infer/action_recognition` as a
  short MPEG-4 clip.

- **Action Recognition Model v2** (`roboflow_core/roboflow_action_recognition_model@v2`)
  exposes one `predictions` output of kind `action_recognition_result`. It
  contains the cumulative `timeline`, the current `error_status`, and
  `analyzed_from_frame` and `analyzed_until_frame`. These inclusive bounds
  describe only the latest successful window and are null before the first
  success. `covered_frame_ranges` records the union of successful windows,
  including quiet windows, across the most recent 900 seconds at `source_fps`.
  `stream_generation` identifies the current model state even when a consumer
  skips the reset frame. Earlier failed or skipped windows can leave gaps.
  Each output owns its editable timeline entries.
  Cosmos reports the first and last sampled source frames. Models that use the
  observed window duration report the floored intended first sample position
  and the source frame that triggered the call.
  - On a file with a known frame count, the last frame can trigger a call on
    the buffered samples, even before the first full stride, if the model's
    minimum sample count is met. This window can overlap a preceding one.
  - Set `background_inference` to `true` for a live stream to classify windows
    on a worker. Results arrive on a subsequent frame. A stream keeps its
    initial mode until it resets. Late calls take the newest window and report
    uncovered frames in the result's `error_status`. Restarting or evicting a
    stream discards its queued work. By default calls run synchronously, and
    files always run synchronously.
  - **Migration:** Model `@v1` retains the Inference 1.8.6 outputs `timeline`
    and `error_status` and its synchronous, stride-based scheduling. Workflows
    using the development-only `background_inference` setting or
    `analyzed_until_frame` output should select model `@v2`. For a step named
    `actions`, connect `$steps.actions.predictions` to a typed consumer or
    return it as a workflow output and read the fields from that object.
    To use one field inside a workflow, connect **Property Definition** to
    `$steps.actions.predictions` and set its operations to e.g.
    `[{"type": "ActionRecognitionPropertyExtract", "property_name": "analyzed_until_frame"}]`.
    A Property Definition step named `coverage_end` exposes that frame number
    through `$steps.coverage_end.output`. The same operation accepts a serialized
    result in a scalar `WorkflowParameter`, such as a **Continue If** condition.
    To count action ranges, select **Timeline** and then **Count Items** (`SequenceLength`).
    When a frame bound is still null during warm-up, its operation chain returns
    null. Subsequent operations such as **Round** run once the bound is available.
    Query-language operations can opt in to this behavior by setting
    `stop_chain_on_none_result = True` on their operation definition class.

- Action Recognition Visualization (`roboflow_core/action_recognition_visualization@v1`) draws the results of Action Recognition Model `@v2` on its video from the original `image` and the model's `predictions` (`action_recognition_result`). `live` display shows the current frame with a strip of the last `history_seconds`: one lane per class, a bar per action range and a hatched zone for frames not analyzed yet. Its badge names the most recent action on the strip and how long ago it ended, so a quiet latest window does not hide it. It keeps no frames. `synchronized` display plays the video late so each label sits on its frame; the delay follows `predictions.analyzed_until_frame` instead of a fixed setting, capped by `max_delay_seconds`, and a badge shows the current delay. It tracks the window ranges from `predictions.analyzed_from_frame` and `predictions.analyzed_until_frame`, so frames in failed or skipped windows show `not_analyzed` instead of "No action" and those gaps are hatched in the strip. Delayed frames are stored compressed within `max_buffer_mb`; a budget that is too small shortens the delay and reports the status `behind` instead of raising. Outputs the image, the displayed frame number, the actions and their frame number, and a status. Implements `close()` to release buffered frames. Needs persistent video state; `synchronized` does not show the delayed tail of a video file.
  - Model v2 supplies recent successful window ranges and a stream identifier. The display can resume after a conditional step, recover quiet windows, and discard frames from an earlier model configuration.
  - Synchronized playback respects fractional delay limits and shows late-reported actions when a covered frame is still buffered within the configured limits. The buffer keeps downscaled JPEGs and restores each displayed image to its original dimensions for downstream coordinates. The badge reserves space for the age or delay before drawing action names.

### Changed

- Anthropic Claude block (v5) defaults `model_version` to `claude-sonnet-5-5`.
  The previous default, `claude-sonnet-4-5` (`claude-sonnet-4-5-20250929`), is
  retired by Anthropic on November 30, 2026. Workflows that set
  `model_version` explicitly are unchanged.

### Fixed

- OpenAI Decisions Switch (`roboflow_core/open_ai_decisions_switch@v1`): the example `context` now holds the `boxes` value that the example `context_operations` reduces, so the block's generated example definition validates. The description states the 0.9 `min_confidence` default and that a probability that is not a number from 0 to 1 runs `default_next_steps`.

- OpenAI Decisions (`roboflow_core/open_ai_decisions@v1`): the description no longer states how the Decisions API bills.

- QR Code Detection (`roboflow_core/qr_code_detector@v1`, both the numpy and
  tensor-native variants) no longer fails the run when an image has no QR code.
  OpenCV returns no corners in that case, and the block now returns empty
  predictions. Each box now covers all four corners of its code. The box used to
  be built from two corners on the assumption that the code was upright, so a
  code turned 45 degrees or more either way got an empty or inverted box, and a
  smaller tilt left part of the code outside the box.

- QR Code Detection (`roboflow_core/qr_code_detector@v1`): with
  `ENABLE_TENSOR_DATA_REPRESENTATION` off, the serialized result for an image
  with no QR code now reports the image `width` and `height`. They used to be
  `null`, while the tensor-native variant already reported them.

## `0.2.17`

Bundled execution engine: `1.17.3`.

### Execution engine

- **Successful Modal syntax checks of custom Python blocks are reused.**
  Workflows with custom Python blocks skip the compilation cache, so in Modal
  mode every compilation sent one request per block to the Modal executor to
  check its syntax. A successful check is now reused per process, keyed by
  workspace and block source (up to 1024 entries), for 10 minutes after the
  Modal call that made it, however often it is read. Failed checks and failures
  to reach Modal are not cached, so a retry checks again. Anonymous workspaces
  skip the cache so `MODAL_ALLOW_ANONYMOUS_EXECUTION` still applies. No
  migration is needed.

### Added

- OpenAI Decisions Switch block (`roboflow_core/open_ai_decisions_switch@v1`): routes each image to a branch by asking OpenAI's Decisions API one `choice` question over `cases`.
  - The model always has a "none of these" option. That answer, a probability below `min_confidence` (0.9 by default), a non-finite probability or one outside [0, 1], a refusal or an answer the block cannot read runs `default_next_steps`, or terminates the branch for that image when there are none.
  - `case_descriptions` tells the model what a case means, and `context` sends values from earlier steps with each image as JSON, per image for batch-oriented values. Nested NumPy arrays and scalars are converted to JSON-compatible lists and values.
  - Like every flow control block it has no outputs; use the OpenAI Decisions block with Switch Case to keep the probabilities.
- Roboflow Vision Events (`roboflow_core/roboflow_vision_events@v1`, both the numpy and tensor-native variants) gains an optional `extra_images` input: images keyed by label, each stored with the event as its own entry under that label, without annotations. Cloud events upload each one at JPEG quality 95, like the input image; local event store events embed them as base64. Labels must be non-empty. Omitting the field or using an empty mapping sends the event without extra images. If a configured image selector resolves to no image, the workflow skips the event for that frame. The Vision Events Bundle block is unchanged.
- Google Gemini v6 (`roboflow_core/google_gemini@v6`) gains a `keypoint-detection` task. It takes `classes` and a new `keypoint_schema` input, which maps each class to its skeleton: the keypoint names, the edges between them and, optionally, a template with where each keypoint sits on a reference instance, as (x, y) fractions of its box. A response schema has Gemini return one list of instances per class, each with its `box_2d` and one `{"point": [y, x], "occluded": bool}` per keypoint, normalized to 0-1000, or `null` for a keypoint outside the image. `predictions` holds keypoint detections, in the format of keypoint models in both data representations: a visible keypoint gets confidence 1.0, an occluded one (position estimated) 0.5, and a keypoint the model could not place is left out of its instance. Instances get confidence 1.0. Code execution is refused for this task.
- OpenAI v7 (`roboflow_core/open_ai@v7`) gains the same `keypoint-detection` task, with the same `classes` and `keypoint_schema` inputs and the same predictions. Strict structured outputs have the model return each instance's `box_2d` and one `{"x": int, "y": int, "occluded": bool}` per keypoint, in absolute pixels of the uploaded image, or `null` for a keypoint outside the image. As for `instance-segmentation`, the image is uploaded at its original resolution as JPEG with the `image_detail` hint, and an unset `model_version` runs `gpt-6-astra`.
- Add Gemini 4 Neon to the Google Gemini v6 block with low, medium, high, xhigh and max thinking levels and instance segmentation.
- GPT-6.2 Astra and GPT-6.2 Sol in the OpenAI v7 block (`roboflow_core/open_ai@v7`), with `low`, `medium`, `high`, `xhigh`, and `max` reasoning levels and the existing structured absolute-pixel detection format.
- Qwen 4 Max via OpenRouter in the Qwen v4 block (`roboflow_core/qwen_vlm@v4`), with the `none`, `low`, `high` and `xhigh` reasoning levels.

### Changed

- The package now requires `inference-models>=0.39.10` and `inference-sdk>=1.8.6`.
- The Embedding Model block accepts ConvNeXt classifiers: `convnext` is added to its
  `compatible_model_architectures`.
- `filelock` 4 is allowed (`filelock>=3.20.3,<5.0.0`), matching `inference-models`.

### Fixed

- The tensor-native Vision Events block (`roboflow_core/roboflow_vision_events@v1` with `ENABLE_TENSOR_DATA_REPRESENTATION=True`) now sends the same request headers as the numpy variant: the platform client's shared Roboflow API headers (inference version and any `ROBOFLOW_API_EXTRA_HEADERS`, such as the batch-processing auth token) plus the bearer token, and a configured `Authorization` header wins over the bearer token built from a placeholder key. It also redacts `api_key` and `service_secret` from the URL in upload and send errors, and its block documentation now describes the `cooldown_seconds` rate limit. Request bodies are unchanged.
- Keypoint Visualization (`roboflow_core/keypoint_visualization@v1`) no longer
  fails the run when its `edges` name a keypoint that no instance has, as when
  a model left out every keypoint, or the last keypoints of a skeleton, in every
  instance. Edges to such a keypoint are skipped like edges to any missing
  keypoint. Its `edges` description now says keypoints are numbered from 1, as
  supervision requires; `keypoint_schema` edges in the Gemini v6 and OpenAI v7
  `keypoint-detection` task stay 0-based, and their descriptions say so. The
  block also draws the `edges` each run gets: its cached annotator kept the
  first run's edges, so edges from a runtime input that changed between runs
  were ignored.
- Mistral Large 4 now defaults to low reasoning and supports medium and high; saved workflows using none send low instead of disabling unsupported reasoning. OpenRouter errors retain upstream messages from metadata.raw on direct and managed-key paths.

## `0.2.16`

Bundled execution engine: `1.17.2`.

### Changed

- Pillow 13 is required on Python 3.11 and newer (`pillow>=13.0.0,<14.0.0`), so
  installs pick up its security fixes. Python 3.10 keeps `pillow>=12.3.0,<13.0.0`,
  because Pillow 13 does not support it.
- Requires `inference-models>=0.39.9rc1` and `inference-sdk>=1.8.5rc1`, the first
  releases that allow Pillow 13.
- Python 3.10 is deprecated and planned for removal in inference 1.10.0. It stays
  on Pillow 12.3, which lacks the Pillow 13 security fixes; move to Python 3.11 or
  newer.
- Camera Focus v2 reduces CPU zebra-overlay allocations with byte-sized stripe
  generation, a bounded mask cache, and lookup-table blending. Output pixels,
  exposure thresholds, and focus scores are unchanged.

### Added

- Google Gemini v6 (`roboflow_core/google_gemini@v6`) and OpenAI v7 (`roboflow_core/open_ai@v7`) gain an optional `reference_examples` input for `object-detection`: up to 10 labeled example images, each `{"image": ..., "annotations": [{"class", "x", "y", "width", "height"}]}` in pixels of that image, the Roboflow prediction format. The examples go before the image to label in every request, so the model sees what each class looks like and how tightly it is boxed. Gemini gets the example images with their boxes and labels drawn on them. Pillow's default font only draws ASCII, so when a label is outside printable ASCII the boxes show numbers and the request text maps them to the labels. OpenAI gets up to 3 crops per label, grouped by label (the output labels, so `output_classes` when set). Example images load one at a time, like a workflow image input with `prevent_local_images_loading` on, whatever the engine sets: the host's URL policy applies and local file paths are refused. Each image is released once rendered, so only the boxed images or crops stay in memory. The rendered examples are kept per process and shared by every instance of both blocks: up to 8 example sets and 32 MB, each for 15 minutes from when it is built. So a host that runs several execution engines, such as one per thread, fetches and renders an example set once instead of once per engine, and a run after those 15 minutes sees what the URLs serve then. Only identical examples and labels share an entry, examples with an in-memory image render on every call, and a request for examples that are being rendered waits for that build. The manifest schema describes the examples and their limit. A selector can provide the whole list, but selectors inside an example are refused. Other tasks reject the input. Without it the requests are unchanged.
- OpenAI Decisions block (`roboflow_core/open_ai_decisions@v1`): asks OpenAI's Decisions API (`POST /v1/decisions`, GPT-6 Luna) typed questions about each image and returns probabilities instead of generated text.
  - `classification` asks one `choice` question over `classes` and `multi-label-classification` one `predicate` per class. Both decode into the classification `predictions` of `roboflow_core/open_ai@v7`, with OpenAI's probabilities as the confidences; a multi-label class is in `predicted_classes` from probability 0.5. `questions` sends the given `predicate`, `choice` and `score` questions, and `predictions` is `None`.
  - `answers` holds OpenAI's answers in question order, next to `error_status` (a refused question or answers that cannot be decoded), `inference_id`, `input_tokens` and `output_tokens`. The optional `prompt` goes with each image as context for every question.
  - An `rf_key:` key goes through Roboflow's `apiproxy/openai/decisions` route; an OpenAI key calls `client.decisions.create`, with prompt caching off since each request carries a different image.
- Databricks SQL Image Source block (`roboflow_core/databricks_sql_image_source@v1`): reads selected columns from a Databricks SQL table or view and emits Workflow images (`images`), optional column-based `image_names`, explicitly selected non-binary `metadata`, and bounded per-row `errors`. The block has no image input and produces batch outputs for downstream blocks such as Roboflow Dataset Upload. Operator guide: `docs/workflows/databricks_sql_image_source.md`.
  - Query interface: `catalog`, `schema_name`, `table`, image/name columns and explicit metadata columns feed a fixed SELECT with native identifier and LIMIT parameters. Arbitrary SQL is not accepted; customers can define filters and joins in Databricks views. Credentials are `server_hostname`, `http_path` and `access_token` (reference a Workflow input or secret); `max_rows`, `timeout_seconds` and `skip_undecodable` control the run.
  - Metadata validation: rows exceeding string, nesting, collection or row-byte limits are skipped and reported through bounded `errors` diagnostics, including when every row is rejected. Accepted metadata is preserved without truncation or deep-container stringification. Success and error outputs use aligned null positions so image consumers skip rejected rows and a separate branch can report errors.
  - Optional dependency: `roboflow-workflows[databricks]` (`databricks-sql-connector==4.8.0`). Every Roboflow inference server image (`docker/` and `inference_server/docker/`) installs the extra; the block is registered only when the supported connector is installed.
  - Rollout switch `DATABRICKS_SQL_IMAGE_SOURCE_ENABLED` (engine configuration `databricks_sql_image_source_enabled`): unset, the host resolves it to false on the hosted platform (`GCP_SERVERLESS` / `LAMBDA`) and true elsewhere; an explicit value wins. Disabled or connector unavailable: the block is not listed, a Workflow referencing it is rejected at compile time with the reason, and no connection is attempted. Read at startup (redeploy to change).
  - Destination policy: only Databricks workspace hosts (`*.cloud.databricks.com`, `*.gcp.databricks.com`, `*.azuredatabricks.net`, whole-string validation) and SQL warehouse paths (cluster paths self-hosted only); the host must resolve to global addresses unless `ALLOW_DATABRICKS_WORKFLOWS_SOURCE_TO_NON_GLOBAL_ADDRESSES=true` on a self-hosted server. The connector's Thrift transport retains the validated address for its lifetime, with the hostname kept for TLS verification and `Host`. Redirects (including relative redirects), proxies, HTTP, disabled verification, CloudFetch result links and secondary connector clients are refused.
  - Process isolation: each invocation uses a disposable subprocess so connector hooks cannot affect unrelated clients. A reusable trusted-worker supervisor checks JSON size before serialization, manages deadlines and bounded cleanup, and allows integration-specific validation of temporary outputs before loading. This is not an OS sandbox or a hard process-memory limit.
  - Bounds, per invocation and configurable: `DATABRICKS_SQL_IMAGE_SOURCE_MAX_RUN_BYTES` (1 GiB covering encoded bytes, decoded pixels, names, metadata and row diagnostics), `DATABRICKS_SQL_IMAGE_SOURCE_MAX_IMAGE_BYTES` (32 MiB) and `DATABRICKS_SQL_IMAGE_SOURCE_MAX_IMAGE_PIXELS` (25 MP). JPEG and PNG are the only accepted formats; other formats, including WebP, are rejected before decoder construction. Image budgets are reserved before decoding, and decoded shapes are checked again. HTTP/Thrift byte and structure limits bound response parsing; compressed HTTP and Arrow/LZ4 results are refused. Inline result chunks are requested at 8 rows / twice the image byte limit, with a server-side row limit.
  - Deadlines: `timeout_seconds` starts before isolated worker launch, with a server-side `STATEMENT_TIMEOUT`, bounded retries and a 35 s child cleanup allowance. Deadline interrupts wait for pending query cancellation before cursor/session teardown, within that allowance. Cancellation is best effort; parent output loading checks the deadline between bounded operations.
  - Validation tooling: local transport fixtures and a protected live-warehouse runner exercise connection, result-validation, failure and recovery scenarios. The live runner creates temporary fixture views using a separate setup credential; staging acceptance remains separate.

### Fixed

- Workflows' standalone image codec now reports non-ASCII base64 payloads as
  `WorkflowImageLoadError` instead of allowing a raw `ValueError` to escape.
- `roboflow_core/embedding_model@v1` no longer crashes in remote step execution. The block passed `api_key_transport` to the `InferenceHTTPClient` constructor, which does not accept it, so every remote run raised `TypeError` before sending a request. The transport now goes through `InferenceConfiguration`, and the request reaches `POST /infer/embeddings` with `WORKFLOWS_REMOTE_API_KEY_TRANSPORT` applied. Hosted serverless does not expose that route, so remote runs against it still fail, now on the HTTP call.
- Large inline reference images use chunked content fingerprints for cache keys,
  avoiding a full JSON copy of their image data on every warm lookup. Image
  contents, metadata, annotations, label order and provider still determine reuse.
- Reference-example cache waits expire 60 seconds after a build starts, allowing
  later calls to retry a stalled download. Expired builds cannot overwrite a
  newer result. The cache does not cancel the original synchronous download.
  Its retained-string byte budget now includes Unicode storage and Python
  string headers.

### Execution engine

- A Workflow that references a block this server knows but does not offer (an optional dependency is missing, or a runtime switch disables it) now fails to compile with `WorkflowDefinitionError` naming the block, the step and the reason, instead of the generic unknown-type validation error. Behaviour for every other definition is unchanged.

## `0.2.15.post2`

Bundled execution engine: `1.17.1`.

### Added

- Gemini 4 Carbon in the Google Gemini v6 block (`roboflow_core/google_gemini@v6`), including instance segmentation and the `xhigh` and `max` thinking levels.
- Gemini 4 Hydrogen (`gemini-4-hydrogen`) in the Google Gemini v6 block (`roboflow_core/google_gemini@v6`), including instance segmentation and the `low`, `medium`, `high`, `xhigh` and `max` thinking levels.

## `0.2.15.post1`

Bundled execution engine: `1.17.1`.

### Added

- Add Claude Fable 5.2 to the Anthropic Claude v5 model options.
- Add Muse Ember to the Meta VLM v3 model options.

## `0.2.15`

Bundled execution engine: `1.17.1`.

### Execution engine

- **Inner Workflow literal bindings keep their type.** A literal bound in an
  Inner Workflow step's `parameter_bindings` (for example `0.3`, `true`, a list
  or an object) now reaches the child workflow's steps with that type when the
  child references the input as a whole `$inputs.<name>` value. Inlining used
  to stringify every binding, so a child boolean input bound to `true` became
  `"True"` and a number became `"0.3"`, which differed from the same value
  supplied through the child's `default_value`. A literal embedded in a larger
  string (`"prefix-$inputs.x"`) is still interpolated as text. Compilation now
  rejects a non-string literal bound to a child output selector with
  `InnerWorkflowInvalidStepEntryError` instead of producing an invalid selector
  later. Workflows that worked around the cast by converting inside the child
  keep working; no migration is needed.

### Breaking

- Require `openai>=3.32.0,<4.0.0` (it was `>=1.17.0,<2.0.0`). 3.32 is the first release whose `client.decisions.create` accepts `prompt_cache_options`. Environments that cap `openai` below 3, as the current litellm, crewai and llama-index-llms-openai releases do, can no longer install `roboflow-workflows` alongside them.
  - openai 3 replaced HTTPX with HTTPX2. The blocks that call models through the SDK (OpenAI, OpenAI-Compatible, and the OpenRouter- and xAI-based blocks) now verify TLS certificates against the operating-system trust store instead of `certifi`; `SSL_CERT_FILE` and `SSL_CERT_DIR` still apply.
  - The OpenAI-Compatible block builds its client with `DefaultHttpx2Client` and parses base URLs with `httpx2.URL`. It still refuses redirects, and its redirect test intercepts the HTTPX2 transport.
  - Migration: install `roboflow-workflows` in an environment that allows `openai` 3, and on a host that verified TLS through a patched `certifi` bundle, point `SSL_CERT_FILE` at that bundle.

### Added

- OpenAI block (`open_ai@v7`): add GPT-6.1 Terra (`gpt-6.1-terra`) with
  `none` through `max` reasoning effort and the existing structured absolute-pixel
  detection prompt.
- Add Muse Spark Open to `meta_vlm@v3` via OpenRouter, with minimal, low,
  medium, high, and xhigh reasoning and the existing normalized 0–1000
  detection format.

- SAM 3 Interactive (`roboflow_core/sam3_interactive@v1`): optional `output_format`, `polygons` (default, output unchanged) or `rle`, with the same values as SAM 3 v3. With `rle` the block asks SAM 3 for RLE masks on every execution path and returns one prediction per prompt that keeps the model's mask in `rle_mask` (decoded into `mask` for downstream blocks), declared as `rle_instance_segmentation_prediction` first, so serialized outputs carry `rle_mask` instead of polygon `points`. A server that answers polygons anyway has them rasterised into the prompt's mask. The tensor-native variant already carried RLE masks; with `rle` it declares and serializes them as RLE, and, like the NumPy block, keeps one mask per prompt for a polygon answer, drops empty masks and reports COCO box extents (a one-pixel mask is a 1x1 box). `ModelsProvider.run_sam2_segmentation` gains `format`, which the block sends only for `rle`.
- Vision Events (`roboflow_core/roboflow_vision_events@v1`) and Vision Event Bundle (`roboflow_core/vision_event_bundle@v1`) blocks gain an optional `value_base_units` input: what the event is worth, in base units of the use case's currency (e.g. cents for USD). The currency always comes from the use case. The value is sent as `valueBaseUnits` to the Vision Events API and in the bundle `payload.json`, and as `value_base_units` to the local event store. A typed value or workflow input must be a whole number (`true`/`false` are rejected). A value from another step is rounded to whole base units; one that is not a finite number or falls outside ±10,000,000,000 is dropped with a warning and the event is still recorded. Left empty, the use case's default value applies. `operator_feedback` events never carry a value, so the blocks omit it for them.

### Changed

- Remove duplicated model lists and counts from `meta_vlm@v3` descriptions;
  available models are defined by the registry-backed dropdown.

### Fixed

- `roboflow_core/asset_library_attributes@v1` normalizes metadata keys before sending them: characters outside `[A-Za-z0-9_.]` become `_`, and a leading `.` gets a `_` prefix. If two keys of one image normalize to the same key (for example `traffic light` and `traffic_light`), the block raises an error instead of letting one value overwrite the other. Before, one invalid key (for example a class name with a space) made the API reject every attribute for that image.

- Root-coordinate recovery (`sv_detections_to_root_coordinates`, applied to workflow outputs by default) re-encodes `rle_mask` from the re-anchored dense masks. A block that ran on a crop and returns RLE with dense masks, such as SAM 3 v3 with `output_format: rle`, used to serialize root-coordinate boxes next to an RLE still sized and placed in the crop. RLE-only predictions (`mask=None`) are unchanged, as in `scale_sv_detections`.

- Video-state blocks now accept an image from a step output as well as from a Workflow input, so they keep working inside an embedded `roboflow_core/inner_workflow@v1` whose `image` is bound to a parent step (for example a preprocessing block). Inlining replaces the child's `$inputs.image` with that step selector, and the merged definition used to fail with `Could not parse workflow definition` even though each Workflow compiled on its own. Affected blocks: `time_in_zone@v2`/`@v3`, `velocity@v1`, `line_counter@v2`, `path_deviation_analytics@v2`, `detection_event_log@v1`, `byte_tracker@v2`, `cache_get@v1`, `cache_set@v1`, `delta_filter@v1` and `rate_limiter@v1` (`video_reference_image`). The blocks read `video_metadata` from the image, which step outputs built with `WorkflowImageData.copy_and_replace` keep, so per-video state is unchanged.
- Absolute and relative static crops (`absolute_static_crop@v1`, `relative_statoic_crop@v1`) now give a crop the same `video_identifier` on every frame (`<video> | crop: <block>:<x_min>,<y_min>,<x_max>,<y_max>`). They used to append the per-frame crop ID, so a stateful block fed by a static crop (Cache Get/Set, trackers, analytics) saw each frame as a new video: the cache missed on every frame and state kept growing with one namespace per frame. Crop `parent_id` values are still unique per frame. `WorkflowImageData.create_crop` and `create_crop_from_tensor` take an optional `video_crop_identifier` for this; other callers are unchanged.
- Camera Calibration (`camera-calibration@v1`) keeps the input image's video metadata and root-ancestor metadata on its output. It used to drop them, so a rate limiter using the calibrated frame as `video_reference_image` saw every frame at time zero and suppressed its downstream steps after the first frame.

## `0.2.14`

Bundled execution engine: `1.17.0`.

### Changed

- Security maintenance release, no block or engine change. The Workflows lockfile is refreshed for three advisories in transitive dependencies: `certifi` 2026.7.22 -> 2026.10.23 (GHSA-6q48-6c7w-9gw2, bundled emSign root CAs whose intermediate CA keys were compromised), `GitPython` 3.1.62 -> 3.2.1 (GHSA-83vg-56qc-22m7, remote code execution through a submodule `.git` path) and `setuptools` 84.0.0 -> 84.2.1 (GHSA-xmj3-9gf7-h52w, Windows path escape during legacy wheel installation). Declared dependency ranges are unchanged.

## `0.2.13`

Bundled execution engine: `1.17.0`.

### Changed

- Require the stable `inference-models>=0.39.5` and `inference-sdk>=1.8.1`
  releases, and refresh the Workflows lockfile to match these minimum versions.

### Execution engine

- Update the engine compatibility version to `1.17.0` and align the integration
  and hosted-platform version assertions with the published `0.2.13rc1` package.

- Workflow syntax errors no longer repeat the raw input of the step that failed
  validation. The rendered `pydantic` error (the `inner_error_message` of an HTTP
  `WorkflowSyntaxError` response, and the traceback the server logs) used to
  include each failing step's literal field values, secrets such as a `password`
  or credentials in a URL included. The same holds wherever a block manifest is
  validated directly, such as the input and output discovery behind
  `/workflows/describe_interface`: `WorkflowBlockManifest` now sets
  `hide_input_in_errors`, and every block inherits it. Error messages, locations
  and `blocks_errors` are unchanged.
- When a block fails to initialise during compilation, the blocks initialised
  before it are closed (each failure to close is logged) before the error is
  raised, instead of keeping their threads or connections until garbage
  collection.
- `ExecutionEngine.close()` releases what the workflow's blocks hold between runs:
  it calls `close()` on every initialised block that defines one (for example the
  background connections of the OPC UA Reader, MQTT Reader and Kafka Consumer). A
  block that fails to close is logged and does not stop the others; repeated calls
  are safe. `streamvision` calls it when an `InferencePipeline` is joined, so a
  stopped pipeline that is still referenced no longer keeps those connections
  until it is garbage collected.

### Added

- OPC UA Reader enterprise block (`roboflow_enterprise/opc_reader@v1`): subscribes to one variable on an OPC UA server and returns its latest `value` on every run, with `is_new`, `error_status` and `error_message`. The variable is located like in the OPC UA Writer (`hierarchical` browse path or `direct` string NodeId, which also covers the Roboflow edge OPC UA server's `Folder.Tag` string NodeIds; pass its namespace by URI, since the index differs between servers).
  - The first run connects, reads the value and creates an OPC UA subscription (`publishing_interval_ms`, default 100); later runs return the latest pushed value from memory and never wait for the server, so the block suits 30-60 fps video. Only the first run waits, up to `timeout` (at most 60 s), and it settles only once the subscription has delivered its initial value. `publishing_interval_ms` is bounded to 10–60000.
  - While the connection is down, runs repeat the last value with `error_status` set and the block reconnects and re-subscribes in the background with exponential backoff; the outage is logged once at its start and once on recovery. A value whose OPC UA quality is not Good is returned with `error_status` set and the status name. A crashed server is reported after up to `timeout` plus about 2 s (about 4 s with the defaults): the OPC UA client's 1 s watchdog, its request timeout, and the block's 1 s subscription check. A server that keeps dropping sessions or subscriptions is re-approached with exponential backoff (0.5 s doubling to 10 s), which only starts over once a connection has stayed up for 10 s.
  - Credentials go in `user_name` and `password` (a `url` containing `user:password@` is rejected, since the `url` field is not masked in the editor like `password`; use a secret selector for `password` to keep it out of the workflow definition). A `url` that does not validate is never echoed: errors use fixed messages, and logs show only the scheme, host and port. Rejected credentials are reported and not retried, and the block's thread then ends; an unknown namespace or node is retried every 10 s; a server at its session limit is retried after the OPC UA Writer's jittered session-exhaustion backoff. Sessions request the writer's 60 s session timeout (`OPC_SESSION_TIMEOUT_SECONDS`) and are closed when the pipeline running the workflow is joined after it ends, when the block is closed or garbage collected, or when the interpreter exits.
  - Each block instance holds its own session, separate from the OPC UA Writer's pool. Over the HTTP API every request builds a fresh instance, so each request opens a session, reads the current value and closes it. Not available on the Roboflow hosted platform.

### Fixed

- OPC UA Reader waits for the subscription's final server-revised publishing interval when awaiting its initial notification, including a second revision during `ModifySubscription`, so a server that revises the interval upward does not cause repeated reconnects before the first value arrives. The first workflow run still returns within its configured `timeout` while the subscription continues waiting in the background.
- Buffer block outputs retain their per-frame list contents when later frames update the buffer, including batched workflows and padded histories.
- `DetectionsPropertyExtract` reads Supervision tracker IDs from their native field, so `tracker_id` extraction works on tracked detections in NumPy mode. Properties that live alongside each detection (`tracker_id`, `time_in_zone`, Bounding Rectangle `width` and the other non built-in properties) return an empty list on empty detections in both NumPy and tensor modes instead of raising. Requesting such a property on nonempty detections that do not carry it now raises an operation error naming the property and asking for the upstream block that supplies it; NumPy mode previously raised a bare `KeyError`, and tensor mode now uses the same message.
- Detections Stitch (`roboflow_core/detections_stitch@v1`) with `overlap_filtering_strategy` set to `none` no longer encodes masks as compact masks and decodes them again: every mask survives, so each crop's masks are copied straight into the single dense output array (only each mask's bounding box is written). Outputs are unchanged. Measured with `supervision` 0.30.6, median block latency against the compact-mask stitch: 300 masks from twelve 640x640 crops onto 1920x1012 19 ms -> 12 ms; 48 salt-and-pepper masks from four 256x256 crops onto 640x480 14 ms -> 0.7 ms; 24 masks from four 100x100 crops onto 300x200 0.5 ms -> 0.2 ms. Peak memory stays at the size of the output. Crops whose masks already arrive as `CompactMask` are decoded one crop at a time on every filtering strategy, instead of all up front.

## `0.2.12`

Bundled execution engine: `1.16.1`.

### Changed

- `aiohttp~=3.14.4`: requires the aiohttp release that fixes GHSA-2g87-pp6c-29x5 (unbounded memory/CPU use) and GHSA-5wr8-gcqf-gqf3 (no initial request/header timeout). aiohttp reached the package only through `inference-sdk` and `twilio`, which still allow 3.14.3.

## `0.2.11`

Bundled execution engine: `1.16.1`.

### Added

- Anomaly Detection Model block (`roboflow_core/anomaly_detection_model@v1`): runs a PatchCore or FoundAD model trained on a Roboflow anomaly detection project (served on the classification route). Outputs the classification-style `predictions` (plus `anomaly_score`, `anomaly_threshold`, `anomaly_scale`, `is_anomalous`), the raw `anomaly_score`, the `anomaly_threshold` in effect, the `anomaly_decision_threshold` (the raw score at which the anomalous confidence equals `confidence`), the `is_anomalous` verdict and the `anomaly_map` (a float32 `numpy_array` at the network input resolution; `None` when `include_anomaly_map` is off). `confidence` (default 0.5, the calibrated decision) is the anomalous confidence an image must reach; `anomaly_threshold` overrides the threshold saved with the model and re-decides with the same rule. `ModelsProvider.run_classification` gains `include_anomaly_map`.
- Anomaly Heatmap Visualization block (`roboflow_core/anomaly_heatmap_visualization@v1`): stretches an anomaly map onto its image (bilinear) and blends it as a heatmap on a ramp anchored at its `anomaly_threshold` input, meant to be wired to the model block's `anomaly_decision_threshold`: `t = max(v, 0) / (max(v, 0) + anchor)`; an anchor at or below zero saturates every positive value. `color_map` is the Roboflow app's ramp (`ROBOFLOW`) or an OpenCV map (`JET`, `TURBO`, `INFERNO`, `VIRIDIS`, `HOT`); `opacity` and `copy_image` as the other visualization blocks.
- `roboflow_workflows.http_contract` (`describe`, `entities`, `errors`) — the HTTP surface `inference-server` imports to expose workflow routes.

### Changed

- `inference-sdk>=1.8.0`: the hosted (API v0) request carries `include_anomaly_map` from 1.8.0, which the Anomaly Detection Model block needs in REMOTE execution. The anomaly blocks need `inference-models` 0.39.5 (`anomaly_scale`).

## `0.2.10`

Bundled execution engine: `1.16.1`.

### Fixed

- Dataset upload v1 (`roboflow_core/roboflow_dataset_upload@v1`) compiles again. Its `images` field listed `image` as the first validation alias, so the JSON schema named the property `image` while the manifest attribute is `images`; compilation raised `BlockInterfaceError` and `/describe_interface` raised `AttributeError`. The alias order is now `images`, `image`: both keys still validate, and the block schema lists `images`, as dataset upload v2 does.

## `0.2.9`

### Execution engine

- Prevent supporting metadata and workflow validation-model caches from retaining dynamically generated custom Python manifests after their compiled workflows are evicted. Static manifest caching and compiled-workflow reuse are preserved; no workflow changes are required.
- Workflows with custom Python blocks executed locally are cached again after compilation (as before 1.6.1), fixing per-request memory growth and the throughput drop on HTTP hosts; module-level state of a local custom Python block is again shared across requests that use the same definition in one process. Modal execution and unresolved inner-workflow references still compile per request.
- The compilation cache no longer raises `KeyError` when evicting a key that was cached twice.

### Added

- The nine Roboflow platform blocks are core blocks of this package again: dataset upload v1 and v2, custom metadata, model monitoring inference aggregator, vision events, vision event bundle, asset library attributes, visual search and visual search classifier. They live in `core_steps.sinks.roboflow` and `core_steps.integrations.roboflow`, so a standalone install now lists 248 blocks. Inference 1.6.1 to 1.7.2 shipped them as the `inference.roboflow_workflows_plugin` plugin; that plugin is now an empty compatibility stub.
- `RoboflowPlatformClient` gains the operations these blocks call: `get_roboflow_workspace`, `add_custom_metadata`, `register_image_at_roboflow`, `annotate_image_at_roboflow`, `update_image_metadata_at_roboflow`, `batch_update_image_metadata_at_roboflow`, `search_project_images_at_roboflow`, `send_inference_results_to_model_monitoring`, `get_device_id`, `get_server_version` and `get_system_info`. The offline client refuses the API operations. A host can register a fallback client for these blocks with `set_platform_blocks_client_factory`, used when a block gets no client, the offline client, or a client that does not implement these operations itself.
- Vision events sends its cloud image upload and event request only through a client that implements these operations. With the offline client it returns `error_status` with the offline refusal and sends nothing; writing to a local event store is unaffected.

### Changed

- `/workflows/blocks/describe` lists these blocks under their names from before the plugin, `inference.core.workflows.core_steps.{sinks,integrations}.roboflow.…`, and in their original positions within the core list, instead of `inference.roboflow_workflows_plugin.…` at the end.
- A disable pattern on the canonical module path, such as `roboflow_workflows.core_steps.sinks`, now also disables these blocks, like any other core block. Patterns written against either historic path keep matching the same blocks.
- OpenAI v7: optional `service_tier` (`auto`, `default`, `flex`, `priority`, `ultrafast`), sent with direct OpenAI requests and forwarded to the Roboflow proxy for `rf_key:` keys. Unset keeps OpenAI's default tier.
- `PlatformClient.register_image_at_roboflow` takes an optional `annotation_follows`
  (default `False`). Dataset Upload `@v1` sets it when an annotation upload follows,
  so a host that retries uploads can fail an upload whose retry reports a duplicate
  instead of silently dropping the annotation.


## `0.2.8`

Bundled execution engine: `1.16.1`.

### Added

- Google Gemini v6: Argon-only instance segmentation with normalized YX polygons, detached components, holes, and RLE mask output.

## `0.2.7`

Bundled execution engine: `1.16.1`.

### Added

- Meta block (`roboflow_core/meta_vlm@v3`): Muse Wonder (`meta/muse-wonder` via OpenRouter), reasoning levels `minimal` through `xhigh`, with the same flat 0-1000 `named_0_1000` detection decoding as the Spark models.

### Changed

- Meta block (`roboflow_core/meta_vlm@v3`) defaults `model_version` to Muse Wonder instead of Muse Spark 1.3. Workflows that omit `model_version` now call Muse Wonder.

## `0.2.6`

Bundled execution engine: `1.16.1`.

### Execution engine

- `VideoMetadata` carries an optional `total_frames`: the frame count of the
  source video file, or `None` for live streams, files that don't report it,
  realtime WebRTC uploads, and after a source restart or initial seek.
  Blocks can compute playback progress as `frame_number / total_frames` (e.g. a
  timeline overlay). Image inputs may include it under `video_metadata`.

### Changed

- V-JEPA streaming samples accept frames up to 50 ms after the requested source index, capped at half a sample interval. Predictions use the intended sample clock. Larger gaps skip affected windows with an error.
- Action Recognition Model rejects missing samples only when the model declares that it requires regular sampling. Cosmos retains its previous behavior for FPS-limited streams.
- Action Recognition Model uses explicit confidence and observed-duration capabilities for each model family.
- Inference hosts can set `VJEPA2_1_ENABLED=False` to block V-JEPA loading through the Action Recognition Model block before weights load.
- Action-recognition response schemas retain frame indices, class fields, and optional confidence for HTTP clients and Workflows.
- Action Recognition Model ignores confidence overrides for unscored models, including Cosmos, instead of rejecting them.
- Action Recognition Model keeps streaming sample counts and span durations within the model's recorded window at fractional source frame rates.
- Action Recognition Model applies an optional model-owned frame transform before buffering. V-JEPA retains resized RGB uint8 frames; Cosmos keeps its existing resize behavior.
- Action Recognition Model accepts `confidence="best"` for model-eval thresholds and `"default"` for the package default, like detection blocks. Numeric overrides and unscored Cosmos behavior stay unchanged.
- Instance segmentation `@v1`–`@v4` preserve image-resolution masks when using
  the local `inference_models` backend. Non-tensor local legacy execution
  continues to honor `mask_decode_mode` and `tradeoff_factor` when
  `USE_INFERENCE_MODELS=False`.
  Remote calls always request `accurate` / `1.0`, since the local backend setting
  does not identify the remote server. Remote legacy workflows that previously
  requested fast/tradeoff masks now receive accurate masks. `@v4` retains its
  RLE response format.
- The new instance-segmentation `@v5` block is deferred to a separate PR together
  with reduced-grid Supervision conversion and downstream block support.
  **Full tensor support will come in a separate PR.** Existing tensor variants
  remain pinned to `accurate` / `1.0`.

### Added

- Optional `original_image` and `mask_metadata` on instance-segmentation response
  DTOs retain the input dimensions and output-to-input coordinate mapping for
  opted-in HTTP responses. Response `image`, boxes, polygons and RLE masks all
  use the selected mask grid. Existing workflow blocks do not opt in and retain
  their image-space contract. The `image` field continues to accept a single image
  descriptor or a list for multi-image responses.

- `ModelsConfiguration.use_inference_models`, defaulting to `True`. Hosts using
  the legacy backend must set it to `False` to retain non-tensor local legacy
  decoding.
  The server sets it from `inference.core.env.USE_INFERENCE_MODELS`.

- MQTT Writer v2 (`roboflow_enterprise/mqtt_writer_sink@v2`): v1 plus an optional `fire_and_forget` (default `False`) and outage hardening; v1 is unchanged.
  - With `fire_and_forget` a run queues the message and returns without waiting for the send or the broker's acknowledgement, and after the first run it never waits for a reconnect, so a disconnected broker no longer stalls each frame by up to `timeout`. If the first connection attempt fails, the client is kept and retries in the background instead of reconnecting synchronously on every frame. Success means queued, not delivered.
  - While the broker is disconnected a QoS 0 message is dropped and a QoS 1/2 message is queued and sent after reconnect, both reported with `error_status` set; these repeating failures are logged when they start or change and once on recovery, not on every run.
  - The step declares the `fire_and_forget_hides_persistence_failures` and `connection_and_state_rebuilt_per_request` restrictions when the switch is on (over the HTTP API every request builds a fresh block, so each request is a first run and a message still queued when the request ends is dropped), and reports a selector-driven switch as unknown.
  - In either mode the block refuses a new publish once 1000 QoS 1/2 messages await acknowledgement or 1000 packets wait to be sent (paho buffers both without limit by default), and reports it as a queue-full error; after a reconnect up to about 2000 packets can be buffered briefly. The limits count messages, not bytes.
  - The background reconnect backs off exponentially: the first retry waits half of `timeout` (at least 0.1 s), each further one doubles that, up to twice `timeout` (at least 1 s), plus the time each attempt takes, so a tiny `timeout` cannot retry a dead broker in a busy loop.
  - Selector-supplied `retain`, `fail_fast` and `fire_and_forget` are coerced the way the manifest validates them (for example `"false"` is False; v1 treats any non-empty string as True), and so are `port` and `qos` (for example `"1883.0"`, which v1 rejects); booleans are still rejected as a port or QoS.
  - While the broker stays unreachable or keeps answering "unavailable", the background reconnect loop logs the first failure as an error and later attempts at debug level until a connection succeeds, instead of an error about once per second.
  - Closing the block (when a pipeline stops) is bounded even when it races a background reconnect: a connection the broker accepts after the close began is disconnected at once, and the close never waits for acknowledgements or for the broker; messages not yet acknowledged are dropped, though packets already queued may still be sent before the disconnect. A close during an in-flight reconnect first waits for that connection attempt (TCP bounded by `timeout`, a TLS handshake by the 15 s keepalive, DNS by the OS resolver).

### Fixed

- Action Recognition Model preserves repeated samples when V-JEPA requests a higher sampling rate than the source FPS. Complete low-FPS streams run inference while genuinely missing source frames still invalidate affected windows.
- SAM3 v1/v2/v3 remote SDK execution, with NumPy or tensor predictions, now honors `WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS` across the input batch while sending one image per HTTP request. Each concurrency-sized group is converted before dispatching the next, bounding response buffering and stopping later groups after an HTTP failure. Results retain input order, formats and class mapping; empty batches issue no requests. Local execution and the inference-proxy transport are unchanged.
- Tracker blocks log the missing-FPS fallback only when creating a tracker for a video, including tensor variants.

## `0.2.4-post1`

Bundled execution engine: `1.16.1`.

### Added

- Anthropic Claude block (`anthropic_claude@v5`): `claude-haiku-5-5` model option.
- Mistral AI block (`roboflow_core/mistral_vlm@v1`): runs Mistral Large 4 (`mistralai/mistral-large-4-0`) via OpenRouter with the vlm-exam request contract (image-first user message, reasoning off by default with a `high` option, `max_tokens` unset by default) and in-block decoding of detections and classifications.
- VLM detection box format `xyxy_0_999`: `box_2d` integers normalized to 0-999, Mistral's documented grounding convention. Used by the Mistral AI block and selectable as `detection_format` on the OpenRouter block (`openrouter@v3`).
- The shared OpenRouter executor accepts `max_tokens=None`: the direct path omits the parameter so the provider default applies, the Roboflow-proxied path sends the proxy ceiling (16384) because the proxy requires the field and otherwise applies a 500-token default.

## `0.2.4`

Bundled execution engine: `1.16.1`.

### Added

- Embedding Model (`roboflow_core/embedding_model@v1`): extract feature vectors
  before the final linear layer or logits before Softmax/Sigmoid from existing
  single-label and multi-label ResNet, ViT and DINOv3 classifiers, including
  pretrained ResNet aliases. List and tensor variants return embeddings compatible
  with Cosine Similarity and metadata identifying their embedding space.
- Local tensor-mode Embedding Model execution retains materialized tensor images
  and embedding tensors through the model-provider boundary. Remote responses and
  final JSON outputs remain serialized vectors.
- Anthropic Claude block (`anthropic_claude@v5`): `claude-sonnet-5-5` model option.
- OpenAI block (`open_ai@v7`): `gpt-6.1-sol` model option (`low`-`max` reasoning effort; object detection and instance segmentation reuse the GPT-6 prompts).

### Changed

- Carries forward the `0.2.2` model catalog: Anthropic Claude v5 lists `claude-opus-5-5` (Claude Opus 5.5, 128000 max output tokens) and the temperature warning names Opus 5.x; OpenAI v7 lists `gpt-6-sol` and `gpt-6-luna` (reasoning effort `none` through `max`, structured absolute detection prompts).
- `prototypes.platform_errors`: `RoboflowAPINotAuthorizedError`, `RoboflowAPINotNotFoundError`, `RoboflowAPITimeoutError` and `RoboflowAPIConnectionError`, for hosts to raise and translate platform request failures. Names and bases match the `inference` server classes, which now re-export them; `RoboflowAPINotAuthorizedError` is not a `RoboflowAPIForbiddenError`.
- Requires `supervision>=0.30.6,<0.31.0` (was `>=0.29.0,<0.30.0`). `supervision` 0.30 depends on `av`, `pydeprecate` and `defusedxml`, so installing this package now installs them too.
- Time in Zone (`v1`, `v2`, `v3`, tensor variants included) follows `supervision` 0.30 and rounds a detection's anchor to the nearest pixel instead of rounding it up. A detection whose anchor lies within one pixel of a zone edge can change zone membership: an anchor at `x=10.4` was outside a zone ending at `x=10` and is now inside.
- Detections Stitch with `overlap_filtering_strategy` set to `nmm` follows `supervision` 0.30 and compares instance segmentation masks at their own resolution instead of scaled to 640 pixels. Which detections merge can change where the scaled masks used to land on the other side of the IoU threshold. With NumPy data the merge is slower on large frames, because that time is spent inside `supervision`: 200 masks on a 3840x2160 frame took about 29 s with `supervision` 0.30.6 and about 1 s with 0.29.1 on the same CPU. With tensor data the block counts overlaps only where mask bounding boxes intersect and takes about as long as before.
- Predictions whose polygon has fewer than 3 points are dropped before `supervision` parses the response, in model blocks, OCR blocks and detections passed as workflow inputs. The result is unchanged: the prediction is left out and the others keep their masks. `supervision` 0.30 on its own would keep it as a box and remove the masks of every detection in the response.

### Fixed

- Detections Stitch (`roboflow_core/detections_stitch@v1`): segmentation masks are stitched as crop-scoped compact masks (`supervision.CompactMask`) and only the detections that survive overlap filtering are materialised at reference resolution. Previously every crop mask was first re-allocated as a full-size dense array, merged, then filtered, which needed about `N x H x W` bytes before any filtering: a 1080p frame sliced 12 ways with ~25 masks per slice took ~3 GiB inside this block and OOM-killed an 8 GiB video worker. Outputs keep the same boxes, order and dense masks, with one numerical correction: mask IoU is now computed from exact pixel counts instead of `float32` arithmetic, so a pair whose IoU equals `iou_threshold` is decided by the documented comparison. With `nms`, IoU equal to the threshold no longer suppresses (30 of 100 pixels at `0.3` used to round to `0.30000001` and drop a detection); with `nmm`, IoU equal to the threshold now merges (70 of 100 pixels at `0.7` used to round to `0.69999999` and keep both). A mix of crops with and without masks now raises a clear `ValueError` instead of failing inside `Detections.merge`.

- CLIP v1 and CLIP Comparison v1/v2 blocks, including tensor variants, now report
  a model's text-context-length validation error as `RuntimeInputError`, allowing
  workflow HTTP requests to return 400 instead of 500. Other model input errors
  retain their existing handling.

- Inner Workflow block no longer imports `fastapi`, which only the `enterprise` extra installs; its `background_tasks` argument is typed with `BackgroundTaskScheduler`. `roboflow_workflows.execution_engine.core` now imports without `fastapi`.

### Execution engine

- Dependency preloading distinguishes classification, feature-vector and logits
  registrations for the same model ID, including runtime-selected IDs, and verifies
  the corresponding capability-specific cache entries. Existing workflows need
  no migration.

## `0.2.3`

Bundled execution engine: `1.16.0`.

### Fixed

- Blur Visualization: instance segmentation predictions are now blurred in the shape of each mask, as the block's description always said, instead of as a rectangle covering the bounding box. The blur also covers mask pixels that reach past the box. Predictions without masks (object detection, keypoints) are blurred exactly as before. Masks can leave thin edges such as hair or fingers uncovered where the box used to hide them; set the new `padding` to widen the blur.
- Keypoint Visualization draws partial skeletons at their true joints. Keypoints below the model's confidence threshold are left out of predictions and the rest were padded at the end, so every keypoint after a missing one shifted position: bones joined the wrong joints, and a frame where nobody had all 17 COCO keypoints drew no bones at all. Keypoints are now placed by their keypoint class id, and COCO skeletons that are missing trailing joints are still recognised. Keypoints without class ids, or with ids that are negative or too large for the keypoint slot or padding limits, are drawn as before. The tensor-native path (`ENABLE_TENSOR_DATA_REPRESENTATION`) places keypoints the same way when they are rebuilt from a remotely executed model step, a rollup or a dynamic block, so both representations render alike.
- MQTT Writer: a broker that refuses the connection (bad user name or password, not authorised, unacceptable protocol version) is now reported in the outputs with the broker's reason, and the client stops reconnecting instead of retrying the same credentials about once a second, which tripped brokers' authentication rate limiting. The refusal is reported as soon as the broker answers rather than after `timeout`, and every later run repeats it without touching the broker; fix the configuration and restart the pipeline. A broker answering "unavailable" keeps retrying in the background.
- MQTT Reader: declares its workload - external requests and messages buffered between runs, no dependent models or projects - and gives its two restrictions stable codes (`unavailable_on_hosted_platform`, `connection_and_state_rebuilt_per_request`) in both the editor and the actual declaration. Runtime behaviour and the editor payload are unchanged.
- SAM2 video, SAM3 video and action recognition blocks, tensor variants included, now declare a hard restriction against remote step execution. This matches how they already behave at runtime; execution is unchanged.
- Preserve image dimensions and parent lineage when Template Matching returns no detections.
- `actual_restrictions_of()` / `get_actual_restrictions()`: every entry is validated and rebuilt from its validated projection, with axes as new lists of enum members in authored order, configuration as a new `dict` (or `None`), and the authored note kept. A malformed declaration, or an exception while evaluating the host view, yields only a sanitized `declaration_failed` problem with no exception text or values; previously the host view could raise, for example on a configuration given as a list of pairs. The `RuntimeRestriction` constructor and `to_dict()` are unchanged. The `discover_dependent_resources()` annotation now admits `Discovery[DependentResource]`.
- `EngineConfiguration` validates `custom_python_execution_mode`: only the exact values `local` and `modal` are accepted, and any other value raises `WorkflowEnvironmentConfigurationError` at construction. Previously an unknown value was silently treated as local execution. `modal` stays valid when local custom Python is disabled. The inference server still strips, lowercases and validates the value before building the configuration, so servers are unaffected.
- LMM (`roboflow_core/lmm@v1`) and LMM for classification (`roboflow_core/lmm_for_classification@v1`) no longer declare `hosted_endpoint_disabled_by_flag` for `LMM_ENABLED`, in either the actual or the editor restrictions. Both blocks call OpenAI directly and never reach a Roboflow LMM endpoint, so that flag does not gate them. Runtime behaviour is unchanged.
- SAM3 (`roboflow_core/sam3@v1`, `@v2`, `@v3`, numpy and tensor): a missing (`null`) `model_id` that the step would use is reported as an incomplete resource declaration with an `invalid_resource_identifier` problem, instead of a complete empty one, so the workload model inventory is incomplete too. Runtime behaviour is unchanged.
- BoT-SORT tracker (`roboflow_core/trackers_botsort@v1`, numpy and tensor): the editor restrictions (`get_restrictions()`) now include the stateful-video and still-image caveats, matching SORT, OC-SORT and ByteTrack. Actual workload restrictions are unchanged.
- Continue If (`roboflow_core/continue_if@v1`): a positive `stop_delay` keeps grace-period state in the block instance, so the workload report declares `cooldown_timer_resets_on_stateless_http` (soft; hosted serverless and dedicated deployment; any step execution mode). The default `stop_delay=0` declares nothing. A selector-fed value declares the caveat conservatively and marks restrictions incomplete. The editor view always shows the cooldown caveat, because it cannot see `stop_delay`. Field validation and runtime behaviour are unchanged.
- Camera Focus v1 and Contours v1 declare `visualization` next to `image_analysis`. Camera Focus v2 declares `visualization` when `show_zebra_warnings`, `show_hud`, `show_focus_peaking` or `show_center_marker` is enabled, or `grid_overlay` is not the string `"None"`; with all four flags off and `grid_overlay: "None"` (no grid) it declares only `image_analysis`.
- PostgreSQL sink (`roboflow_core/postgresql_sink@v1`): declares the hard `unavailable_on_hosted_platform` restriction (target runtime `hosted_serverless`) for every `fire_and_forget` value, including an unresolved selector, and in the editor `get_restrictions()`. This matches the existing runtime guard; database and runtime behaviour are unchanged. The conditional fire-and-forget caveat is unchanged.
- Microsoft SQL Server sink (`roboflow_core/microsoft_sql_server_sink@v1`), Event Writer (`roboflow_enterprise/event_writer_sink@v1`) and OPC UA Writer (`roboflow_enterprise/opc_writer_sink@v1`): a literal `fire_and_forget: true` (the default) now declares the soft `fire_and_forget_hides_persistence_failures` restriction for `inference_pipeline`; `false` omits it; a selector makes restrictions incomplete with an `unresolved_selector` problem. OPC UA Writer keeps its cooldown caveat in every case. Editor restrictions and runtime behaviour are unchanged.

### Added

- Blur Visualization `padding`: blurs extra pixels around each detection, growing bounding boxes on every side and segmentation masks outward. Defaults to `0`, which keeps the previous coverage.
- MQTT Reader enterprise block (`roboflow_enterprise/mqtt_reader@v1`): subscribes to an MQTT topic and returns one message per run as raw text and parsed JSON, with `read_mode` selecting the newest message (`latest`) or the next unread one (`sequential`). Retained messages are returned on the first run; the subscription is restored after a reconnect, and a 15 s keepalive reports a silently lost broker within about 25 s. Live subscriptions need an `InferencePipeline`; over the HTTP API each request only sees retained messages. A broker that refuses the connection (bad user name or password, not authorised, rejected client id) is reported with the broker's reason as soon as it answers, and the client stops reconnecting; a broker answering "unavailable" keeps retrying. After the first subscription a run never waits for the broker: while the connection is down, runs return the last message with `error_status` set instead of an empty message, buffered messages first; the outage is logged once at its start and once at recovery.
- Persistent sessions for the MQTT Reader: an optional `client_id` (unique per broker, for example the pipeline name from a workflow input) connects with that id and a non-clean session, so the broker keeps the subscription and queues QoS 1/2 messages while the block is away and delivers the backlog when the same id reconnects, after a pipeline or process restart included. Requires `qos` 1 or 2 (a run with `client_id` and `qos` 0 reports an error); the publisher must also publish at QoS 1 or higher. Meant for `InferencePipeline`s; `sequential` works through the backlog one message per run. Left empty, the behaviour is unchanged.
- TLS for the MQTT Reader and MQTT Writer: an `encryption` dropdown (`none`, default, or `tls`) encrypts the connection and verifies the broker's certificate against the system trust store; `ca_certificate_path` (shown for TLS only) points at a PEM bundle for a private CA and requires `ALLOW_WORKFLOW_BLOCKS_ACCESSING_LOCAL_STORAGE=True`. The port is not switched automatically and verification cannot be disabled.
- Operator policy for the MQTT Reader and MQTT Writer broker address: `MQTT_WORKFLOWS_BLOCKS_WHITELISTED_HOSTS` (comma-separated `host[:port]` allowlist, no DNS) and `MQTT_WORKFLOWS_BLOCKS_ALLOW_USER_PROVIDED_HOST` (default `True`; when `False` the workflow's host and port are ignored and the first allowlist entry is used). Defaults preserve existing behaviour.

### Changed

- Widened `zxing-cpp` from `~=2.2.0` to `>=2.2.0,<=2.3.0` so installs can pick 2.3.0: 2.2.0 ships no Python 3.13 wheels, so installs on 3.13 compiled it from source.

### Execution engine

- Add compile-time workload introspection with graph structure, dimensionality, model usage, resources and conditional restrictions. Each entity `type` carries its contract version (e.g. `workflow_introspection_v1`); there is no separate `schema_version`.
- Report unresolved resource identities explicitly and include streaming-video models without changing how they load.
- Align static and actual restriction codes, and correct stateful-block and industrial-sink caveats without changing the editor payload's serialization shape. Declaration corrections listed under Fixed change which editor entries some blocks list.
- **Run-scoped thread pool for executor-less runs** — runs that receive no
  host-provided executor (standalone `roboflow-workflows`, SDK and embedded
  usage) now reuse one run-scoped thread pool across step waves instead of
  constructing a `ThreadPoolExecutor` per wave, lowering latency on multi-wave
  chains; host-provided executors and scheduling are unchanged. No migration
  is needed.
- Reject cyclic saved inner-workflow references during resolution with a composition
  error instead of `RecursionError`. Enforce nesting depth and total inner-workflow
  count limits during reference expansion, before fetching or expanding children
  beyond those limits. Valid repeated references and remote dispatch are unchanged;
  no migration is required.
- Workload introspection now enforces the requested engine version as a minimum,
  like `ExecutionEngine.init`. A newer requested minor or patch version than the
  installed engine raises `NotSupportedExecutionEngineError` before compilation,
  inner-workflow fetches or model metadata lookups. Supported requests are unchanged.
- The duplicate dynamic block warning now names the skipped and the retained
  definitions by position (for example
  `steps[2].workflow_definition.dynamic_blocks_definitions[1]`) instead of logging
  the request-provided `block_type`. Which definition is kept is unchanged.

---

## `0.2.2`

Bundled execution engine: `1.15.2`.

### Added
- OpenAI block (`open_ai@v7`): `gpt-6-sol` and `gpt-6-luna` model options.
- Anthropic Claude block (`anthropic_claude@v5`): `claude-opus-5-5` model option.

---

## `0.2.1`

### Fixed

- Expose native Qwen 3.8 VL 27B in Qwen VLM blocks v2–v4, including model discovery and thinking support.
- SpaceXAI object detection encodes PNG at compression level 9. OpenCV's default compression put large frames over xAI's 25MB upload limit.

### Added

- SpaceXAI block (`spacexai@v3`): `grok-4.7` model option with `low`/`medium`/`high`/`xhigh` reasoning effort. Detection reuses the Grok 4.5/4.6 prompt.

---

## `0.2.0`

### Added

- Python 3.13 support (`requires-python` is now `>=3.10,<3.14`).
- OpenAI v7 detection and instance-segmentation accept optional `output_classes`, keeping visual
  prompts in `classes` while constraining and decoding model output with stable labels.
---

## `0.1.2`

### Fixed

- Webhook sink: SSRF hardening (destination validation, DNS pinning, redirect and proxy refusal) now applies only when `ALLOW_WEBHOOK_WORKFLOWS_SINK_TO_NON_GLOBAL_ADDRESSES=false`. The default restores the previous plain `requests` transport, so environment `HTTP_PROXY` / `HTTPS_PROXY` work again.

---

## `0.1.1`

### Fixed

- Accept Python string class names from NumPy object arrays in detection-property expressions, avoiding `.item()` errors after custom Python blocks.

### Added

- Kafka Consumer and Kafka Producer enterprise blocks; `confluent-kafka` and `aws-msk-iam-sasl-signer-python` join the `enterprise` extra.

### Changed

- Dropped unused dependencies: `opencv-contrib-python`, `requests-toolbelt`, and test extras `pytest-asyncio`, `pytest-timeout`, `aioresponses`.

---

## `0.1.0`

- Initial release: Workflows execution engine and block library extracted from `inference`.
