# Current RF-DETR Inference-Path Optimization Integration

Read the shared
[Inference-Path Optimization Architecture](../inference-path-optimization-architecture.md)
first. This document maps that reusable architecture to RF-DETR object detection
on TensorRT, Torch and ONNX. The diagrams below show the TensorRT implementation;
Torch/ONNX use the same selection and readiness contracts through `backend_path.py`
and `backend_stages.py`, preserving their own forward and postprocessing callbacks.
Instance segmentation TensorRT supports the same preprocessing selector and
`execution_plan` configuration. Its engine, scheduler and mask postprocessing
remain the existing segmentation implementations. Explicit non-base IDs for
those stages are rejected; `auto` resolves to their existing base behavior.

For segmentation, an omitted plan keeps preprocessing on `base`, unless
`INFERENCE_MODELS_RFDETR_PREPROCESSOR` explicitly selects another implementation.
The legacy `INFERENCE_MODELS_RFDETR_TRITON_PREPROC_ENABLED=True` now selects
`triton-universal-v1` when the newer preprocessor environment variable is absent;
its supported uint8 stretch contract is retained while batching and tensor inputs
use the reusable universal runtime. An explicit plan overrides both environment
settings. Pass `RFDetrExecutionPlan(preprocessor_id="triton-universal-v1",
postprocessor_id="base", allow_compatibility_fallback=False,
allow_runtime_failure_fallback=False)` for an attributable strict selection.

Uint8 inputs use the PIL-exact fixed-point resize, including CUDA uint8 inputs
without the legacy CPU round trip. Segmentation opts into a 3x256 FP32 lookup
of the exact CPU torchvision byte conversion and normalization results in the
existing vertical kernel. This avoids changing floating-point rounding through
algebraic fusion. Tables are cached under the runtime lock and their CUDA
lifetimes are recorded on the consuming stream. Object detection and legacy
callers retain the default fused normalization arithmetic. Floating tensors are eligible only when
already FP32 on the model device, preserving reference resize dtype and device.
Other float inputs, custom image sizes, incompatible transforms and heterogeneous
batches follow the existing selector fallback chain when permitted, or raise in
strict mode. Unknown runtime errors propagate; only classified recoverable
failures enter runtime fallback when both fallback flags permit it.

Segmentation exposes `preprocessor_implementation_id`, typed
`preprocessor_implementation_metadata`, and thread-local
`last_preprocessor_selection` (`requested_id`, `effective_id`, `fallback_reason`,
`input_kind`). `pre_process()` returns ready output by default. With
`independent_stage_execution=False`, pass its exact returned tensor to the same
model's `forward()` or `forward_async()`; readiness is tracked by tensor identity
and consumed under the engine lock. CUDA sources must be ready on the caller's
current stream; preprocessing waits on it and records source lifetimes. The
engine stream records the prepared tensor's lifetime. The universal runtime owns
its existing staging/scratch lock and per-call output allocation.

All three backend loaders accept the canonical `execution_plan` argument as a
typed `RFDetrExecutionPlan` or its serialized mapping. Torch checkpoint loading
uses the same contract. The deprecated `rfdetr_execution_plan` alias warns and
cannot accompany a non-`None` canonical argument; explicit plans override the
environment and retain their fallback policies.

All backends share preprocessing choices. `auto` prefers `triton-universal-v1`,
then `pillow-simd-v1`, then `base`; explicit choices remain supported. The same
order forms Triton's declared fallback chain. Every candidate reached is checked
for static/dependency, model, request and runtime compatibility before execution.
Pillow-SIMD remains optional and declares numerical differences; incompatible
architectures or missing native installations skip it without preventing `base`.
Its installation smoke check is documented in `docker/scripts/verify_pillow_simd.py`.

Each model owns a `PreprocessorSelector`. It caches static/dependency and model
eligibility (including rejection), constructing fallback stages lazily. Metadata
is checked before native construction. The cache assumes the registry, dependency
snapshot, target and model configuration stay fixed; changing them requires a new
selector. Request inputs, overrides, streams and runtime-failure state are never
cached. Warm dispatch checks only request compatibility and current failure state,
without repeating the selected stage's request check during runtime resolution.

Request fallback is not sticky: each request starts from the model-selected
primary. Recorded runtime failures are checked afresh, allowing an implementation
to skip a failed input path while retaining other supported paths. Traversal
validates every fallback, detects cycles and respects the execution plan's separate
compatibility and runtime-failure fallback flags. Reasons remain visible in
runtime selection metadata. Postprocessor resolution is unchanged.

Torch/ONNX register only `base` for the four non-preprocessing stages. In composed
CUDA execution, preprocessing records readiness for the exact returned tensor;
the backend consumer stream waits on it and records allocator ownership. Public
standalone preprocessing synchronizes before returning. CPU paths require no CUDA
stream. Per-request image-size overrides unsupported by Triton use a compatible
fallback and remain visible in runtime selection metadata.

The TensorRT semantic forward pass remains protected and is not a selectable
implementation.

## Model initialization and selection

```mermaid
flowchart TD
    load["AutoModel.from_pretrained(...)"] --> init["RFDetrForObjectDetectionTRT.__init__"]
    init --> explicit{"Explicit RFDetrExecutionPlan?"}
    explicit -->|yes| use_plan["Use plan<br/>do not read selection environment"]
    explicit -->|no| precedence["Resolve each stage<br/>environment → auto"]
    use_plan --> requested["Requested RFDetrExecutionPlan"]
    precedence --> requested

    requested --> build["Register metadata + lazy factories<br/>(device)"]

    subgraph preprocessors["Preprocessor implementations"]
        pre_base["base"]
        pre_simd["pillow-simd-v1"]
        pre_triton["triton-universal-v1"]
    end

    subgraph postprocessors["Postprocessor implementations"]
        post_base["base"]
        post_triton["triton-fused-v1"]
    end

    subgraph base_stages["Other stage implementations"]
        buffer_base["buffer strategy: base"]
        scheduler_base["scheduler: base"]
        plugin_base["engine plugin: base"]
    end

    pre_base --> build
    pre_simd --> build
    pre_triton --> build
    post_base --> build
    post_triton --> build
    buffer_base --> build
    scheduler_base --> build
    plugin_base --> build

    build --> resolve["Resolve static target + dependencies<br/>with ExecutionContext"]
    resolve --> construct["Construct only effective stages"]
    construct --> store["Store resolved plan"]
    store --> metadata["Expose optimization_runtime_metadata"]
```

Environment management remains available for clients that cannot pass new model
arguments:

| Variable | Stage | Example value |
|---|---|---|
| `INFERENCE_MODELS_RFDETR_PREPROCESSOR` | preprocessing | `triton-universal-v1` |
| `INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_PIXELS` | Triton preprocessing | `35389440` |
| `INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_DIMENSION` | Triton preprocessing | `8192` |
| `INFERENCE_MODELS_RFDETR_TRITON_PREPROC_MAX_SOURCE_SHAPES` | Triton preprocessing | `4` |
| `INFERENCE_MODELS_RFDETR_POSTPROCESSOR` | postprocessing | `triton-fused-v1` |

An explicit plan has the clearest provenance and takes precedence over environment
variables. Environment values are read only when no plan is supplied. When neither an
explicit plan nor environment overrides are present, RF-DETR requests `auto` for
preprocessing and postprocessing. The registry applies the model-path priority lists
described below and selects `base` when none of their optimized candidates are
compatible.

Triton availability is reported once in the model-level `ExecutionContext`. The
registry checks it before constructing either Triton implementation, so an unavailable
optional dependency cannot fail while the catalog is being assembled. Request-time
selection remains responsible for concrete input constraints, not installed packages.

## Per-request execution

For `triton-universal-v1`, stretch inputs may carry dataset-version resize
dimensions: the reference path still performs a single resize to the network size.
Auto-orient metadata is also compatible because image decoding handles EXIF
orientation before the pixel preprocessor receives arrays or tensors. Model-level
checks still reject enabled crop, contrast, and grayscale transforms, so request
flags disabling those already-inactive operations are harmless and retain Triton.
Non-stretch resize modes, unsupported input contracts, source-size limits, and
runtime failures continue to use the existing compatibility/fallback policy.

```mermaid
flowchart TD
    inputs["Image inputs<br/>NumPy or torch.Tensor<br/>CPU or CUDA"]
    invocation{"Invocation"}
    pre_request["PreprocessRequest + ExecutionContext"]
    pre_selected{"Selected Preprocessor<br/>compatible with request?"}
    pre_base["base / pillow-simd-v1<br/>synchronize before return"]
    pre_triton["Triton universal<br/>record CUDA ready event"]
    buffer["Selected BufferStrategy<br/>preserve or prepare storage"]
    boundary{"independent_stage_execution?<br/>default: true"}
    independent["Synchronize producer<br/>do not register readiness"]
    readiness["Selected Scheduler<br/>associate readiness with exact tensor"]
    wait["Selected Scheduler<br/>wait on inference stream"]
    engine_plugin["Selected EngineAdjacentPlugin"]
    forward["Protected TensorRT forward"]
    outputs["Boxes + logits on CUDA"]
    post_request["PostprocessRequest + ExecutionContext"]
    post_selected{"Selected Postprocessor"}
    post_base["Base PyTorch path"]
    post_triton["Fused Triton path"]
    detections["list[Detections]"]

    inputs --> invocation --> pre_request --> pre_selected
    pre_selected -->|base or declared fallback| pre_base
    pre_selected -->|compatible triton-universal-v1| pre_triton
    pre_base --> buffer --> boundary
    pre_triton --> buffer
    invocation -.->|public pre_process: true| boundary
    invocation -.->|composed infer: false| boundary
    boundary -->|true| independent --> forward
    boundary -->|false| readiness
    readiness --> wait --> engine_plugin --> forward --> outputs --> post_request --> post_selected
    post_selected -->|base| post_base
    post_selected -->|triton-fused-v1| post_triton
    post_base --> detections
    post_triton --> detections
```

The base buffer strategy currently operates only at the preprocessing-to-engine
boundary. Its `EngineInputBuffer` contract preserves the exact preprocessing tensor,
framework ownership, and readiness event without a copy. It is not yet a full-path
buffer-lifecycle contract: an implementation that also owns engine outputs or
postprocessing buffers would require extending the RF-DETR `BufferStrategy` protocol
rather than being only a registry substitution.

The base scheduler owns
`PreprocessReadinessTracker`, which remains deliberately separate from tensors. It uses
the exact tensor identity and a weak reference to transfer an optional CUDA readiness
event from preprocessing to the TensorRT consumer without adding dynamic attributes to
framework tensors.

The scheduler protocol currently coordinates the RF-DETR preprocessing, TensorRT
engine, and postprocessing boundaries exposed by the model's public methods. It is not
yet a whole-request pipeline contract: a scheduler that owns cross-request pipelining,
buffer-slot acquisition, or additional model-path boundaries may require extending the
RF-DETR `ExecutionScheduler` protocol rather than being only a registry substitution.

Public `pre_process()` calls default to `independent_stage_execution=True`: they
synchronize their producer before returning and do not add a tracker entry. Composed
`model(...)` and `infer()` calls explicitly pass `False`, allowing preprocessing to
return asynchronously after associating its CUDA event with the exact output tensor.
`forward()` always checks for such an entry and waits on its event when present; an
independently prepared ready tensor has no entry and proceeds normally.

The inference-server object-detection adapter composes the stages itself instead of
calling the model's `infer()`. It inspects the loaded model's explicit `pre_process()`
parameters once during initialization and passes `independent_stage_execution=False`
only when that parameter is declared. Models that merely accept generic `**kwargs` do
not receive the control.

```python
model = AutoModel.from_pretrained(
    "rfdetr-small",
    backend="trt",
)
preprocessed, metadata = model.pre_process(image)
raw_predictions = model.forward(preprocessed)
detections = model.post_process(raw_predictions, metadata)
```

This is an invocation-boundary policy rather than an implementation choice, so it is
not part of `InferenceExecutionPlan`. Safe standalone behavior is the public default;
the composed inference path opts into the optimized asynchronous handoff internally.

The base scheduler reuses preprocessing, inference, and postprocessing streams. Events
express the GPU dependency at the consumer boundary. The base engine plugin delegates
to the existing TensorRT helper on the scheduler-provided stream, so the protected
TensorRT forward does not need to know which preprocessor produced its input.

## RF-DETR files and responsibilities

| Path | Responsibility |
|---|---|
| `models/optimization/contracts.py` | Reusable metadata, compatibility, runtime context, and base stage protocol |
| `models/optimization/execution_plan.py` | Reusable immutable execution-plan representation |
| `models/optimization/fallback_warnings.py` | Thread-safe per-model de-duplication of request fallback warnings |
| `models/optimization/ids.py` | Conventional `base` and `auto` implementation IDs |
| `models/optimization/registry.py` | Lazy construction, static compatibility fallback, and conservative automatic resolution |
| `models/optimization/torch_readiness.py` | Generic one-shot state handoff tied to exact tensor identity |
| `models/rfdetr/optimization/contracts.py` | RF-DETR requests, results, and stage-specific protocols |
| `models/rfdetr/optimization/ids.py` | Stable implementation IDs and environment-variable names |
| `models/rfdetr/optimization/execution_plan.py` | RF-DETR environment resolution and five-stage plan defaults |
| `models/rfdetr/optimization/catalog.py` | Read-only metadata catalogs and registry construction |
| `models/rfdetr/optimization/readiness.py` | RF-DETR readiness payload and shared-tracker adapter |
| `models/rfdetr/optimization/preprocessors/` | One module per preprocessing choice |
| `models/rfdetr/optimization/buffer_strategies/` | Intermediate storage ownership and readiness preservation |
| `models/rfdetr/optimization/schedulers/` | Stream reuse, event dependencies, and request coordination |
| `models/rfdetr/optimization/postprocessors/` | One module per postprocessing choice |
| `models/rfdetr/optimization/engine_plugins/` | TensorRT engine-boundary implementations |
| `models/rfdetr/rfdetr_object_detection_trt.py` | Plan integration and request-stage orchestration |

## Current boundaries

- All five execution-plan stages resolve through the registry and expose typed metadata.
- Preprocessing and postprocessing have optimized alternatives. Buffer strategy,
  scheduler, and engine plugin currently provide real `base` implementations that
  preserve the original storage, stream/event, and TensorRT-boundary behavior.
- The current buffer-strategy protocol covers engine inputs only; broader ownership or
  reuse across engine outputs and postprocessing requires a contract extension.
- `auto` resolves those base-only categories to `base`; an unknown explicit ID raises a
  registry error listing the available implementations.
- Preprocessing `auto` prefers `triton-universal-v1`, then `pillow-simd-v1`;
  postprocessing `auto` prefers `triton-fused-v1`. Each stage uses `base` when no listed
  candidate is compatible.
- Validation records remain informational provenance and do not participate in
  compatibility or `auto` resolution.
- Static target, dependency, and model incompatibilities resolve the stored plan
  through the implementation's declared fallback. Request-only incompatibilities use
  the fallback for that request.
- Fallback decisions are logged and carried with preprocessing readiness metadata;
  execution failures still propagate.
- Target-device profiling and output-snapshot parity checks remain required before an
  optimized choice is promoted for automatic selection.

## Runtime selection observability

`optimization_runtime_metadata` is the production-facing source of truth for the
resolved execution path. It exposes the canonical `InferenceExecutionPlan`, model-time
selection resolutions, the latest request-time resolution for each stage, and bounded
implementation metadata. Selection snapshots are retained as immutable objects and
serialized only when the property is read; repeated requests do not append history or
re-store an unchanged thread-local selection.

Profiling uses the same `InferenceExecutionPlan` as production. Its boundary validator
requires explicit IDs for all five stages, rejects `auto`, and requires both fallback
flags to be false. An incompatible implementation or recoverable stage failure therefore
fails the profiling workload instead of silently measuring a fallback. A future
production log exporter should read this property after initialization and when a plan
or fallback changes, rather than logging every request.
