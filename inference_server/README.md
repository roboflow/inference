# inference-server

HTTP server for model inference. Wraps `inference-model-manager` with FastAPI endpoints.

The experimental JetPack 6.2 image uses the production server's Python 3.12
CUDA runtime. Build it from the repository root with
`docker buildx build --platform linux/arm64 -f inference_server/docker/Dockerfile.jetson.6.2.0 .`.
JetPack 6.0 users need to upgrade to JetPack 6.2 for new builds.

## Install

Requires Python 3.11–3.14. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install uv

# For development: install inference-models and inference-model-manager editable first
# uv pip install -e "../inference_models"
# uv pip install -e "../inference_model_manager"

# CPU (torch + ONNX)
uv pip install -e ".[torch-cpu,onnx-cpu]"

# CUDA 12.4
uv pip install -e ".[torch-cu124,onnx-cu12]"
```

Extras cascade through `inference-model-manager` to `inference-models`. The
`otel` extra installs the OpenTelemetry packages behind `OTEL_TRACING_ENABLED`.

## Quick start

```bash
python -m inference_server.app
```

Models load on first request via a direct in-process `ModelManager`.

## Run in Docker

Build from the **repo root** (the Dockerfile COPYs `inference_models`, `inference_model_manager`, `inference_server`, `workflows`):

```bash
docker build -f inference_server/docker/Dockerfile.cpu -t inference-server:cpu .
```

Run:

```bash
docker run --rm -it \
  -p 9001:9001 \
  inference-server:cpu
```

```bash
curl -X POST "http://localhost:9001/v2/models/infer?model_id=yolov8n-640" \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: image/jpeg" \
  --data-binary @image.jpg
```

Model parameters can also be passed as query parameters or multipart text
fields; they are converted to the type `GET /v2/models/interface` declares.
Booleans accept `true`/`false`/`1`/`0`/`yes`/`no` (any case); list parameters take one
value per repeated key (`?classes=cat&classes=dog`), and a single value becomes
a one-element list. Nested lists and objects need a JSON body. Where a model
accepts `confidence=best` or `confidence=default`, those pass through; any other
confidence must be a number. A value that does
not match its declared type is answered with 400 `INVALID_PARAM`.

`GET /v2/models/interface?model_id=...` lists the actions `/v2/models/infer`
serves for the model. When the model's family cannot be known without loading
it, the list is every action of its task type and the response carries
`"actions_scope": "task_type"`; loading the model narrows the list to its own
actions. The field is omitted when the list is already the model's own.

## Extension points

`inference-server` and `inference-model-manager` resolve additional
implementations via entry points, so a separate package can extend either
without a code change here:

| Entry-point group | Resolves | Selected via |
|---|---|---|
| `inference_server.gateway` | Alternative `resolve_gateway()` targets | `INFERENCE_GATEWAY` env var |
| `inference_model_manager.backends` | Alternative `ModelManager.load(backend=...)` implementations | `backend=` kwarg |
| `inference_model_manager.decoders` | Alternative image decoders | decoder name |

## Environment variables

Settings are also read from a `.env` file in the working directory (in the CPU, GPU and Jetson 6.2.0 images `/app/.env`, as in the legacy images); a variable set in the process environment, under its legacy or its new name, beats the same setting in `.env`, which beats the legacy defaults of `legacy_env.py`; `ROBOFLOW_API_KEY` beats `API_KEY` wherever each is set, as on the legacy server. Limits: relative paths in `.env` (for example `MODEL_CACHE_DIR=./cache`) resolve against `/app/inference_server`, not `/app`, and the Jetson 5.1.1 image does not read `/app/.env`.

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `0.0.0.0` | HTTP bind address (`__main__` dev runner) |
| `PORT` | `9001` | HTTP port (`__main__` dev runner) |
| `NUM_WORKERS` | `1` | uvicorn worker processes (`__main__` dev runner) |
| `ENABLE_PROMETHEUS` | `true` | Serves Prometheus metrics at `/metrics` |
| `PROMETHEUS_MULTIPROC_DIR` | | Folder where every uvicorn worker writes its Prometheus metrics, so `/metrics` adds them up. Use it only for this server, and empty it before the workers start. `docker/entrypoint/run_uvicorn.sh` does both, and creates a new folder per launch when `NUM_WORKERS` > 1 |
| `MAX_CONCURRENT_INFERENCE_REQUESTS` | `0` | Requests each uvicorn worker executes at once; the excess waits in a queue. `0` turns the limit off. With Prometheus on, `/metrics` adds `inference_concurrency_limit`, `inference_requests_in_flight` and `inference_requests_queued` (summed over live workers), `inference_request_queue_wait_seconds{outcome}` and `inference_requests_rejected_total{reason}`. `outcome` is `acquired`, `rejected` or `cancelled` (the server task was cancelled while waiting; a client disconnect while queued is not detected and ends as `acquired`) |
| `CONCURRENT_INFERENCE_REQUESTS_QUEUE_TIMEOUT` | `30` | Seconds a request waits for a slot before a 503; `0` rejects at once when every slot is busy |
| `INFERENCE_GATEWAY` | `direct` | Gateway resolved by `gateway_resolver.resolve_gateway()` |
| `INFERENCE_PRELOAD_MODELS` | | Comma-separated model IDs loaded unpinned at server startup, two at a time; an entry may carry its own key as `model_id:api_key`. `/readiness` and `/v2/server/ready` report not-ready until the startup loads have finished, whether or not these unpinned loads succeeded |
| `PINNED_MODELS` | | Comma-separated model IDs loaded at startup like `INFERENCE_PRELOAD_MODELS` but pinned against eviction; same `model_id:api_key` form; a failed pinned load is retried every 15 s within `PINNED_PRELOAD_MAX_WAIT_S` while both readiness routes stay not-ready |
| `PINNED_PRELOAD_MAX_WAIT_S` | `300.0` | Hard cap in seconds on how long startup waits for each `PINNED_MODELS` load, retries included; every attempt's wait is cut to the remaining budget. Afterwards the failure is logged and the server reports ready without that model, and a later on-demand load of it is still pinned; a load still running in the model manager continues in the background and the model is served once it finishes. Keep it below the deployment's startup probe window |
| `PRELOAD_HF_IDS` | | Comma-separated OWLv2 Hugging Face IDs loaded unpinned at startup as `owlv2/<name>` (the part after the last `/`); readiness does not wait for them |
| `INFERENCE_DECODER` | `imagecodecs` | Image decoder of the serving workers. `imagecodecs` is CPU decode and matches the legacy server's predictions; `nvjpeg` is opt-in GPU decode and currently changes predictions relative to the legacy server, so parity-gated deployments must not set it |
| `INFERENCE_LOAD_WAIT_S` | `10.0` | Seconds `ensure_loaded()` waits before reporting a load timeout |
| `INFERENCE_INFER_TIMEOUT_S` | `30.0` (with `VLLM_PROXY_ENABLED`: `max(30.0, VLLM_REQUEST_TIMEOUT_S)`) | Per-request inference timeout |
| `INFERENCE_MAX_BODY_BYTES` | `100MB` | Max request body / aggregate URL-image size |
| `INFERENCE_MAX_IMAGES_PER_REQUEST` | `32` | Max images per request (body, multipart, or `?image=<url>` params) |
| `INFERENCE_MAX_CONCURRENT_IMAGES_PER_REQUEST` | `8` | Max images of one request processed concurrently; `0` unbounded |
| `WHITELISTED_DESTINATIONS_FOR_URL_INPUT` | unset | Comma-separated hosts; when set, `?image=<url>` and URL image inputs may fetch only these hosts. On the v2 routes the non-global address check does not apply to them; the legacy routes keep that check unless `ALLOW_URL_TO_NON_GLOBAL_ADDRESSES` is set |
| `INFERENCE_DECODE_MAX_MEGAPIXELS` | `512.0` | Decompression-bomb ceiling: images above this many megapixels are refused before or after decode; `0` disables this ceiling. The legacy routes also apply Pillow's own pixel limit (`Image.MAX_IMAGE_PIXELS`) when they read an encoded image, and `0` does not lift it |
| `API_BASE_URL` | `https://api.roboflow.com` | Roboflow API for auth |
| `AUTH_CACHE_TTL_S` | `3600` | Seconds a key the Roboflow API accepted stays cached per server process; a revoked key keeps working on a server for up to this long. It governs the shared validation cache only: the hosted serverless middleware adds its own cache of accepted keys, keyed by the key itself with a fixed 3600 s lifetime, so a revoked key can keep working there for up to this long plus 3600 s |
| `AUTH_CACHE_FAIL_TTL_S` | `60` | Seconds a key the Roboflow API rejected (401, 402, 403, 404 or 423) stays cached, so repeated requests with an invalid key do not call the API again; API outages and every other answer than 200 are never cached and get 502 |
| `AUTH_CACHE_MAX_SIZE` | `10000` | Max cached keys in the shared validation cache (stored as hashes; the limit is applied before an insert, so it can hold one additional entry); on overflow expired entries go first, then those expiring soonest, whether the key is valid or not |
| `ENABLE_CONTROL_PLANE_ROUTES` | `false` | Enables model list/load/unload and server info/metrics routes; they accept any valid key without workspace scoping |
| `INFERENCE_MAX_ACTIVE_MODELS` | `8` | Max concurrently loaded models (direct gateway); LRU drain-unload on overflow, `<=0` unbounded |
| `INFERENCE_MEMORY_FREE_THRESHOLD` | `0` | Free-VRAM fraction below which loads evict LRU models first; `0` off |
| `INFERENCE_UNSERVED_MODEL_GRACE_S` | `30.0` | Seconds a freshly loaded model is spared from LRU eviction until its first request runs (models with a queued first request, plus the newest model not yet requested); `0` off. Keep it longer than the expected client retry interval |
| `INFERENCE_MAX_INFLIGHT_PER_MODEL` | `0` | Max concurrent in-flight requests per model (excess waits without holding a worker thread); set e.g. `4` when slow models (e.g. VLMs) share the pool with fast ones; `0` off |
| `INFERENCE_DIRECT_MAX_WORKERS` | `8` | Threads in the pool shared by all direct-backend models; with the in-flight cap off, slow models (e.g. VLMs) can hold every thread |
| `PRELOAD_API_KEY` | `ROBOFLOW_API_KEY` | API key for `INFERENCE_PRELOAD_MODELS`, `PINNED_MODELS` and `PRELOAD_HF_IDS` startup loads when an entry carries no key of its own |
| `MAX_INFERENCE_MODELS_CACHE_SIZE_MB` | `-1` | Disk cache watchdog size cap; `-1` off |
| `INFERENCE_MODELS_CACHE_WATCHDOG_INTERVAL_MINUTES` | `60` | Disk cache watchdog interval |
| `ENABLE_CUDA_MEMORY_RECLAMATION_WATCHDOG` | `false` | Periodic CUDA cache reclamation daemon |
| `CUDA_MEMORY_RECLAMATION_WATCHDOG_INTERVAL_SECONDS` | `300` | Reclamation interval |

## Refused model requests

A 503 that refuses a model request can carry an `X-Inference-Refusal` header
with the reason. The status, body and `Retry-After` do not depend on it.

| Value | Meaning | What to do |
|-------|---------|------------|
| `no_room` | No room for the model: every loaded model that could be evicted is busy | Retry later, or send the request to another server |
| `load_timeout` | The server stopped waiting for the model to load; the load keeps running | Retry on the same server |

A 503 without the header has no reason code; its body may still explain it, as
it does when the server is at its concurrent request limit.

## Legacy and Workflows routes

`inference-server` also serves the legacy `roboflow-inference-server` HTTP
surface (`/model/*`, `/infer/*`, `/{workspace}/{model}` catch-all, and, when
the optional `workflows` extra is installed, `/workflows/*`). Install it with:

```bash
uv pip install -e ".[torch-cpu,onnx-cpu,workflows]"
```

`workflows` pulls in `roboflow-workflows`. Without it, `inference-server`
still runs (the legacy inference routes work), but the `/workflows/*` routes
are dropped at startup instead of registered.

| Variable | Default | Description |
|----------|---------|-------------|
| `LEGACY_ROUTES_ENABLED` | `true` | Enables the legacy model routes; workflows routes depend only on the installed `workflows` extra and `DISABLE_WORKFLOW_ENDPOINTS` |
| `LEGACY_ROUTE_ENABLED` | `true` | Enables the legacy catch-all model-inference route |
| `LEGACY_CONTROL_PLANE_ROUTES_ENABLED` | `true` | Enables `/model/*`, `/clear_cache`, `/start/*`; like the legacy server, these accept any caller with no per-workspace scoping — set to `false` on multi-tenant deployments |
| `DISABLE_WORKFLOW_ENDPOINTS` | `false` | Drops the `/workflows/*` routes even when `roboflow-workflows` is installed |
| `INFERENCE_LEGACY_LOAD_TIMEOUT_S` | `300.0` | Seconds a legacy route waits for a model to finish loading before returning 503 |
| `OFFLINE_MODE` | `false` | Skip the Roboflow registry auth/stat call and derive task type from the loaded model instead |
| `ALLOW_URL_INPUT` | `true` | Allow images to be fetched from a URL |
| `ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM` | `false` | Allow images to be loaded from a local path |
| `ALLOW_ORIGINS` | `*` | Comma-separated CORS origins |
| `CORRELATION_ID_HEADER` | `X-Request-ID` | Request header read as the correlation id and echoed on every response; generated when absent. Honoured only with `API_LOGGING_ENABLED=true`; otherwise the header is always `X-Request-ID`, like the legacy server's library defaults |
| `API_LOGGING_ENABLED` | `false` | When `true`, the correlation id comes from `CORRELATION_ID_HEADER` and any non-empty value is accepted, and application logs are one JSON object per line carrying `CORRELATION_ID_LOG_KEY`, `execution_id`, `trace_id` and `span_id` when present; when `false`, it comes from `X-Request-ID`, a value that is not a version 4 UUID is replaced, and logs are plain lines |
| `LOG_LEVEL` | `WARNING` | Level of the `inference_server` logger; uvicorn's own loggers keep uvicorn's defaults |
| `STRUCTURED_API_LOGGING` | `false` | With `API_LOGGING_ENABLED=true`, replaces uvicorn's access line with one JSON object per response logged at `INFO` through the application logger (`method`, `path`, `status`, `duration_ms`, the correlation key and the legacy `processing_time`, `model_*`, `workflow_id`, `workspace_id`, `execution_id` and `trace_id` fields read from the response headers); health paths log at `DEBUG` |
| `CORRELATION_ID_LOG_KEY` | `request_id` | JSON log field carrying the correlation id with `API_LOGGING_ENABLED=true` |
| `OTEL_TRACING_ENABLED` | `false` | OpenTelemetry tracing: FastAPI and `requests` instrumentation, OTLP span export, `X-Trace-Id` on every response and `X-Force-Trace: true` to sample one request. Needs the `otel` extra; forced off under `OFFLINE_MODE` |
| `OTEL_SERVICE_NAME` | `inference-server` | `service.name` resource attribute; `service.instance.id` is `INFERENCE_SERVER_ID` or a per-process id |
| `OTEL_EXPORTER_PROTOCOL` | `grpc` | `grpc` or `http` OTLP transport |
| `OTEL_EXPORTER_ENDPOINT` | `localhost:4317` | OTLP collector `host:port` for spans |
| `OTEL_SAMPLING_RATE` | `1.0` | Root span sampling ratio; parent decisions are honoured |
| `OTEL_TRACE_EXPORT_INTERVAL_MS` | `5000` | Span batch export interval |
| `OTEL_METRICS_ENABLED` | `true` | With tracing enabled, exports the model load, inference, API-call and error metrics over OTLP; forced off under `OFFLINE_MODE` |
| `OTEL_METRIC_EXPORTER_ENDPOINT` | `OTEL_EXPORTER_ENDPOINT` | OTLP collector `host:port` for metrics when it differs from the span collector |
| `OTEL_METRIC_EXPORT_INTERVAL_MS` | `10000` | Metric export interval |
| `HTTP_API_SHARED_WORKFLOWS_THREAD_POOL_WORKERS` | `16` | Thread-pool size backing workflow execution |
| `WORKFLOWS_MAX_CONCURRENT_STEPS` | `8` | Max concurrent steps per workflow run |
| `LANDING_DIR` | `<checkout>/inference/landing/out` | Directory of the exported legacy landing page served at `/`; the Docker images set it to `/app/landing` |
| `ENABLE_DASHBOARD` | `false` | Serves `/dashboard.html` instead of 404 |
| `ENABLE_BUILDER` | `false` | Mounts the Workflow Builder at `/build` |
| `BUILDER_ORIGIN` | `https://app.roboflow.com`, or `https://app.roboflow.one` when `PROJECT=roboflow-staging` | Origin allowed to call `/build/api/*` and `/workflows/*` from the browser |

`/` serves the legacy landing page from `LANDING_DIR`; its dashboard tab calls
`/metrics`, `/logs`, and `/inference_pipelines`. `/logs` answers with the recent
log records when `ENABLE_IN_MEMORY_LOGS=true` and 404 otherwise; `/metrics`
answers when `ENABLE_PROMETHEUS=true`; `/inference_pipelines/*` is served when
`ENABLE_STREAM_API=true` (see below) and answers 404 otherwise.

`/build` serves the Workflow Builder; local workflows are stored under
`MODEL_CACHE_DIR/workflow/local` and run through `/workflows/run` with
workspace `local`; the model picker lists models loaded in the model manager,
models present in the `inference_models` cache (`INFERENCE_HOME/models-cache`),
and cached foundation models.

Authentication differs by surface: the `/v2/models` and `/v2/server` routes keep
Bearer-token auth plus `ENABLE_CONTROL_PLANE_ROUTES` gating, and their Bearer check
answers 400 when the request also carries an `api_key` query parameter with a
different value; other paths under
`/v2/`, such as those of a project or workspace named `v2`, are legacy routes.
Legacy routes instead take an API key
from, in order, the `api_key` query parameter, the `Authorization: Bearer`
header, the request body, then the `API_KEY` / `ROBOFLOW_API_KEY` env vars,
and are authorised per model by the Roboflow registry rather than by a single
workspace check. On the local `/sam3/embed_image`, `/sam3/concept_segment` and
`/sam3/visual_segment` routes the body key is not used for model access or for
loading weights: access is checked with the query or header key, and weights
load with it or the env key. With `MODELS_CACHE_AUTH_ENABLED` off, a model that
is already loaded keeps the order above for its check, and core `sam3/` ids are
checked with the load key.

A few legacy behaviours are not (yet) available here:

- Inference pipelines, including `/inference_pipelines/initialise_webrtc`,
  are served when `ENABLE_STREAM_API=true`. With one worker the application
  lifespan owns the stream manager. With multiple workers the launcher
  starts one shared manager in the parent process.
- `POST /initialise_webrtc_worker` is served when `WEBRTC_WORKER_ENABLED=true`
  (default `false`; legacy defaults to `true`) and `roboflow-workflows` is
  installed. With the route enabled the server does not start without
  `streamvision`, and starting a worker needs the `modal` package (without it
  the route answers 500); the `streams` extra installs both. Workers
  run only as functions of a Modal application that is already deployed; this
  server never deploys it. The route answers 501 unless both
  `WEBRTC_MODAL_TOKEN_ID` and `WEBRTC_MODAL_TOKEN_SECRET` are set, and 503 when
  the application named by `WEBRTC_MODAL_APP_NAME` is not deployed. A failure
  reported by the worker answers the legacy status code:
  `WebRTCConfigurationError`, `WorkflowSyntaxError` and `WorkflowError` carry the
  worker's message with credentials redacted, while every other reported failure
  answers a fixed message and the worker's message is only logged. With the route
  enabled, the server refuses to start when `WEBRTC_MODAL_USAGE_QUOTA_ENABLED`,
  `WEBRTC_WORKSPACE_STREAM_QUOTA_ENABLED` or `WEBRTC_MODAL_ENFORCE_REGION` is on:
  those features are not ported. The heartbeat routes
  (`/webrtc/session/heartbeat`, `/webrtc/session/heartbeat/end`) are not ported.
- Several routes and parameters that legacy accepted now return 501 instead
  of the real behaviour: `/sam3_3d/infer`; `/sam3/embed_image` with
  `SAM3_EXEC_MODE=remote` (concept and visual segmentation are proxied to the
  Roboflow API); `format=binary` on the SAM/SAM2/SAM3 segmentation routes is not implemented (embedding routes still return binary).
- `/infer/embeddings` serves CLIP from the registration the `/clip/*` routes
  use, so `X-Model-Id` and the `/model/registry` row read `clip/<version>`;
  legacy loads a separate `clip/<version>:capabilities=image_embeddings`
  instance. The `roboflow_core/embedding_model@v1` Workflow block embeds
  classifiers and the pretrained embedding models (DINOv2, DINOv3, SigLIP2), but
  not CLIP. Pretrained embedding models sent to another inference route are
  refused like any model of another task, not with legacy's 501 pointing to
  `/infer/embeddings`. On `/v2/models/infer` their `embed_images` answers
  `roboflow-image-embeddings-v1`, the vectors with the manager's
  `embedding_info`. `/v2/models/interface` lists only `embed_images` for
  them, loaded or not. A loaded
  CLIP model also lists `embed_images_with_info`, the model-manager action
  `/infer/embeddings` uses; `/v2/models/infer` does not serve it.
- With `SAM3_EXEC_MODE=local`, the default, the legacy and Workflows routes
  serve `sam3/sam3_interactive` and `sam3/sam3_final` from one loaded model,
  `sam3/sam3_final`; legacy loads each id on its own. Usage rows, `X-Model-Id`
  and `/model/registry` keep the requested id. With `OFFLINE_MODE`, a cache
  that holds only `sam3/sam3_interactive` is not used: `/sam3/embed_image` and
  `/sam3/visual_segment` answer 500 until `sam3/sam3_final` is cached. A
  `MODELS_AUTO_NEGOTIATION_OVERRIDES` entry for either id applies to both, and
  different parameters for the two stop startup. The `/v2` routes still load
  `sam3/sam3_interactive` separately.
- `/infer/action_recognition` answers without `confidence_threshold` and
  `per_class_confidence_thresholds`, which the legacy response carries.
- Prediction visualization (`format=image`, `visualize_predictions`) uses the
  class colours the model manager reports, else the legacy default palette; the
  per-model colour mapping is not fetched from the Roboflow API.
- Usage reporting is ported for the legacy model routes (`/infer/*`, the core
  model routes and `/{dataset_id}/{version_id}`) and the workflow run routes
  (`/workflows/run`, `/infer/workflows`, `/{workspace_name}/workflows/{workflow_id}`,
  `/infer/workflows/{workspace_name}/{workflow_id}`): one `request` row per
  request, carrying the models it invoked and, for runs whose request body
  carries a workflow specification, the steps of that specification, is posted
  to `TELEMETRY_API_USAGE_ENDPOINT_URL`;
  the per-model, `workflows` and `workflow_block` rows of the legacy server are
  not sent, and stream routes report nothing yet. Unlike the legacy server,
  `inference_server` still records error rows for requests whose API key was
  refused with HTTP 401 `OAuthException` and re-queues 401 usage responses
  (`usage/request_hook.py`, `usage/delivery.py`; tracked in `INF-1982`). Other
  telemetry side effects of the legacy server are not ported. Active learning is ported for
  `/infer/object_detection`, `/infer/instance_segmentation`,
  `/infer/classification` and `/{dataset_id}/{version_id}`; it needs the
  `workflows` extra and `ACTIVE_LEARNING_ENABLED=false` turns it off. The periodic pingback to
  `METRICS_URL` is ported for inferences served through the legacy routes and
  Workflows steps; `METRICS_ENABLED=false` turns it off.

## Running the legacy integration suite against this image

The black-box suite in `tests/inference/integration_tests/` reaches the server only through `BASE_URL` and `PORT`, so it runs unchanged against `inference_server`. In CI pick `server-image: new` when dispatching `INTEGRATION TESTS - Inference Server CPU x86` or `Code Quality & Regression Tests - NVIDIA T4`. Locally, from the repository root:

```bash
docker build -t roboflow/inference-server-experimental:test -f inference_server/docker/Dockerfile.cpu .
PORT=9101 USE_INFERENCE_MODELS=true INFERENCE_SERVER_REPO=inference-server-experimental make start_test_docker_cpu
export API_KEY=... asl_instance_segmentation_API_KEY=... asl_poly_instance_seg_API_KEY=... bccd_favz3_API_KEY=... \
  bccd_i4nym_API_KEY=... cats_and_dogs_smnpl_API_KEY=... coins_xaz9i_API_KEY=... melee_API_KEY=... yolonas_test_API_KEY=...
USE_INFERENCE_MODELS=true PORT=9101 SKIP_LMM_TEST=True \
  python -m pytest tests/inference/integration_tests --ignore=tests/inference/integration_tests/test_video_processing_endpoints.py
make stop_test_docker
```

The nine key variables are the ones the CI workflows pass (`tests/inference/integration_tests/README.md` explains the `<project_slug>_API_KEY` convention). `USE_INFERENCE_MODELS=true` on the client side selects the `*_inference_models.json` expectation files. `test_video_processing_endpoints.py` targets `/inference_pipelines/*`, which this server serves only with `ENABLE_STREAM_API=true`. Failures elsewhere are parity findings; do not regenerate the expectation files from this server.

## Self-hosted Workflows V2 preview

Use matching source checkouts of the server and `roboflow-workflows` with
`roboflow_workflows.v2` available. Enable `ENABLE_WORKFLOWS_V2=true` before
starting the server. Keep workflow routes enabled. Lambda and GCP serverless
deployments exclude this preview. With the flag off, existing routes keep their
original behavior.

Inline `POST /workflows/run` and saved `POST /{workspace_name}/workflows/{workflow_id}`
requests select V2 from the resolved specification's `"version": "2.0"`.
The corresponding `/infer/workflows` aliases also work. The existing API returns the same
`outputs` row structure for both engines. Detection boxes use center coordinates
and dimensions. Instance masks use COCO RLE. Classifications, keypoints, images
and crop relationships use V1 fields. The server converts native results only
for requested fields. Standalone V2 sessions keep their native result objects.

Validation and interface discovery compile passive graphs and active video
graphs without opening a camera or loading model weights.

### Inspect workload before execution

POST a workflow in `specification` to `/workflows/describe_workload` or use
`/{workspace_name}/workflows/{workflow_id}/describe_workload` for a saved
definition. Both routes require a key in the body or Bearer header. They
dispatch by definition version. Fetching the saved definition and resolving
Roboflow model metadata can contact Roboflow. Discovery never runs a block,
loads weights, starts a camera or sends a sink request.

Both engines return `nodes`, `edges`, `steps` and `summary`. Read
`summary.models.items` for unique model references, referring steps,
dimensionality counts and metadata status. An unavailable metadata lookup
retains the reference. Runtime selectors remain in step resources. Check
`complete` and `unknown_reasons` before using any inventory for planning.
For example, Google Vision OCR selects a vendor feature whose underlying
model identity is unknown.

V2 keeps the `workflow_introspection_v2` discriminator and native `report`.
The report identifies the selected implementation, constructor resources,
operations, restrictions and source dependencies. Handler plans have separate
reports under `report.handlers`. The top-level steps and model inventory
include handlers with scoped identifiers. V2 also represents source,
operator, nested boundary, event, handler and output group vertices. Graph
edges describe connectivity. Conditional work may never run.

For V2, input dimensionality is the greatest depth among the invocation
and its data bindings. Output dimensionality is the greatest output depth,
falling back to the invocation depth for steps without ports. Use
`describe_interface` for individual port axes. These counts describe the
graph and cannot predict the number of model calls.

### Discover Workflows V2

The HTTP API defaults to V1. Select engine `2.0` or `2.0.0` for discovery.
Use `"version": "2.0"` in workflow definitions. The server also accepts
`"2.0.0"` at the request boundary and normalizes it before compilation.

When migrating a V1 graph, check each block version in the V2 catalogue.
The [model migration table](../workflows/V2_RUNTIME.md#moving-model-workflows-from-v1)
covers renamed inputs, threshold modes, mask formats and clip sources.

| V1 configuration | V2 migration |
|---|---|
| Single-label classification with `confidence_mode: "custom"` and `custom_confidence` | Use a numeric `confidence`. The default threshold is 0.5. |
| Dynamic Crop v2 outputs `source_image` and `source_prediction` | The V2 catalogue offers Dynamic Crop v1 with `crops` and crop-relative `predictions`. Keep the original selectors for source data and check batch alignment. |
| Pixel Color Count v2 on grayscale inputs | Pixel Color Count v1 requires three RGB channels. Convert the input before running it. |
| Trackers on a source reporting no frame rate | The fallback is 30 fps. Set `frame_rate` explicitly when the source runs at a different rate. |

```bash
url=http://localhost:9001/workflows
curl -fsS --compressed "$url/definition/schema?execution_engine_version=2.0" \
  | python -c 'import json, sys; json.dump(json.load(sys.stdin)["schema"], sys.stdout, indent=2)' \
  > workflows_v2.schema.json
curl -fsS --compressed "$url/blocks/describe" -H 'Content-Type: application/json' \
  -d '{"execution_engine_version":"2.0"}' > workflows_v2.catalogue.json
```

The GET endpoint returns a self-contained Draft 2020-12 JSON Schema in
`schema`. The native catalogue previously in this field is now returned
directly by POST. Its `catalogue_version` evolves independently of
`engine_version`. It includes selector grammar, kinds, aliases, parameter
schemas, metadata, sources, operators and candidate connections. Each block's
`resources_satisfied` indicates whether at least one implementation has all
required bindings. Inspect `missing_required_resources` on each implementation
to identify missing bindings. Video sources require both the stream API and
V2 video. The pipeline binds camera references from its video configuration.

For a configured step, POST its manifest to
`/workflows/blocks/dynamic_outputs?execution_engine_version=2.0` to resolve
ports by name. POST the whole graph to `/workflows/validate` to check selector
references, kind compatibility and batch lineage. A successful response is
`{"status":"ok"}`. POST the graph under `specification` with the usual API key
to `/workflows/describe_interface` for resolved `step_outputs`, `connections`,
`output_groups` and compiler warnings alongside the V1 interface fields.
Wire hints and schemas are included for kinds known to the V1 registry.

The compiler resolves block types directly from this catalogue. A declaration
does not guarantee that the host provides all required resources, optional
dependencies, credentials or model actions. The HTTP API can serialize only
results supported by the existing wire format. Requests can disable sink
effects with `disable_sinks`. Submitted dynamic code, recording, retrospective
execution, explicit model packages and V2 debug/profiling remain unsupported.
A request or video session owns its model adapters.
The configured gateway owns model weights, authorization and eviction. V2
submits the whole inference operation once post-processing options are known.
Tensor transfers across steps may use host memory. The built-in gateway is
`direct`. An installed enterprise gateway can provide `mmp`.

### Optional V2 services

The HTTP and video catalogues both apply the server's block denylist.
Saved child workflows resolve with the caller's credential and share the
parent's nesting limits. The gateway supports detection, classification,
segmentation, action recognition, embeddings, OCR (including PP-OCR) and
selected vision-language models. Interactive embedding sessions and stateful
SAM video tracking are unavailable through the gateway.

The following options default to off. Restart the server after changing them.

* `ENABLE_WORKFLOWS_V2_EXTERNAL_SERVICES=true` permits outbound calls from
  supported platform, OCR, chat, notification and webhook blocks. Enable it
  only for trusted workflows. Private webhook destinations require an explicit
  `ALLOW_WEBHOOK_WORKFLOWS_SINK_TO_NON_GLOBAL_ADDRESSES=true`.
  Offline mode overrides this switch. Email and SMS
  require managed providers. Vision Events supports cloud delivery only.
  Visual search also requires URL inputs. Local file output separately
  requires local storage access and a configured write directory.
* `ENABLE_WORKFLOWS_V2_ENTERPRISE=true` with `LOAD_ENTERPRISE_BLOCKS=true`
  loads the installed `workflows_enterprise` catalogue. PostgreSQL also
  requires external services, `psycopg` and an active address policy
  (for example `ALLOW_POSTGRESQL_WORKFLOWS_SINK_TO_NON_GLOBAL_ADDRESSES=false`).
  Other industrial integrations without host resources remain unavailable.
* `ENABLE_WORKFLOWS_V2_PLUGINS=true` activates implementations from the
  installed `workflows_plugins` package for the filtered catalogue. Install
  a matching package before enabling each extension.

### Video with either engine

Install matching server, Workflows and Streamvision sources including the
`webrtc` and `workflows` extras. For an enterprise server, also use the matching
`rf-serving` launcher. On a trusted, access-controlled server set

```bash
export ENABLE_WORKFLOWS_V2=true ENABLE_STREAM_API=true
export ENABLE_WORKFLOWS_V2_VIDEO=true
```

Use the existing SDK with an image-based V2 definition or a saved workflow.

```python
response = client.start_inference_pipeline_with_workflow(
    video_reference="rtsp://relay:8554/entrance",
    workflow_specification=specification,
    image_input_name="image",
    results_buffer_size=2,
    max_fps=5,
)
pipeline_id = response["context"]["pipeline_id"]
try:
    result = client.consume_inference_pipeline_result(pipeline_id=pipeline_id)
    # A poll before the first frame returns empty outputs and frame metadata.
finally:
    client.terminate_inference_pipeline(pipeline_id=pipeline_id)
```

The `/inference_pipelines` routes retain their list, initialise,
initialise_webrtc, status, pause, resume, consume and terminate commands.
Keep the manager socket private. Pipeline control uses the existing pipeline
ID and access policy. Configure access to the API accordingly.

V1 runs on InferencePipeline. V2 maps the configured image input to a native
source and groups outputs by frame. A list of camera references creates a
stream set. A definition that already has one video source and one output
group may also run. The request's validated references and camera settings
take precedence over source settings in the definition. A WebRTC session
uses its incoming track. Reserve the output name `manager_frame` for the
adapter. Per-frame metadata travels on the image. Use static parameters for
other inputs. Separate metadata selectors, per-frame parameter lists and
multiple independent output groups are outside this preview.

V2 retains the definition's decoder, timeouts and member failure policies.
Automatic decoding probes hardware for tensor consumers independently of
the V1 tensor setting. Explicit hardware decoders require a compatible host.
For files, V2 rejects `WAIT` because scheduling can discard frames downstream.
Choose `DROP_OLDEST` for live-style processing or V1 with `WAIT` and `LAZY`
when every frame matters.

The V2 session controls acquisition, frame scheduling and shutdown. Pause
mutes capture while preserving the session. The bounded result buffer retains
native outputs. Choose a small `results_buffer_size` for dense masks or large
images. The consume endpoint converts requested fields on demand. WebRTC also
materializes the selected preview and data outputs during delivery.

Use `python -m inference_server.app` or the integrated enterprise launcher.
With multiple HTTP workers the launcher owns a single stream manager. Each
pipeline has its own process. Direct video loads models in that process.
V2 video inherits the host's `INFERENCE_GATEWAY`. To override placement for
V2 video alone, set `WORKFLOWS_V2_VIDEO_GATEWAY=direct` or use `mmp` with a
running enterprise manager for shared model placement.

For supported fire-and-forget sinks, each V2 pipeline has its own queue of
up to 64 pending or running effects. `workflows_thread_pool_workers` controls
its workers (default 4). A full queue reports an error to the step. Shutdown
cancels queued work by default. Set `cancel_thread_pool_tasks_on_exit=false`
to allow up to two seconds for delivery. Running calls can still finish.

See the [live HTTP and load suites](tests/server-workflows-integration-tests/README.md).
