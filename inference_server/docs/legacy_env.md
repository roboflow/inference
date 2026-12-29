# Legacy environment audit

Every environment variable name the legacy `inference` server reads, classified
against the names the new packages read. The mapping that results lives in one
module, `inference_server/inference_server/legacy_env.py`: a derived-defaults
step for the region-dependent legacy defaults (`ROBOFLOW_SERVICE_URLS`,
`DERIVED_URL_DEFAULTS`), `LEGACY_ENV_ALIASES` (legacy name -> new name),
`LEGACY_FLAG_ALIASES` (legacy boolean name -> new name, propagated only when
true) and `LEGACY_DEFAULTS` (new-stack name -> legacy default), applied in that
order after the `.env` file of the working directory is loaded without replacing
set variables, as the legacy server loads it. `apply_legacy_env()` writes
`os.environ` only and runs before any configuration module of
`inference_server`, `inference_model_manager`, `inference_models`,
`roboflow_workflows` or `streamvision` is imported. The aliases are applied to
the process environment once before the load and again after it, so a setting
in the process environment under either name beats the same setting in `.env`,
which beats every default above; `API_KEY` is copied only after the load, so
`ROBOFLOW_API_KEY` wins from either source as on the legacy server.

Categories:

- **(a) shared** - the new stack reads the name under the same spelling with the
  same default. Nothing to do; the name stays where it is.
- **(b) alias** - the new stack reads the setting under another name. One row in
  `LEGACY_ENV_ALIASES`.
- **(c) default** - same spelling, different default. One row in `LEGACY_DEFAULTS`
  carrying the `inference/core/env.py` default, so self-hosted defaults equal
  legacy defaults. Hosted pools override through infra env, never through the
  module. One exception has no row: `WEBRTC_WORKER_ENABLED` is `True` by default
  on the legacy server and `False` on the new one, where the route it turns on is
  opt-in; it is listed under (a) with the other settings of that route.
- **(d) legacy-only** - no new-stack behaviour reads it. Listed with a reason;
  never aliased, never defaulted.

## Method

Legacy side (all names as string literals):

```
grep -oh '"[A-Z][A-Z_0-9]*"' \
  inference/core/env.py \
  inference/models/vllm_proxy/config.py \
  inference/usage_tracking/config.py \
  inference/core/interfaces/streams_configuration.py \
  inference/core/interfaces/workflows_configuration.py \
  docker/config/cpu_http.py docker/config/gpu_http.py | sort -u
```

382 literals. `inference/usage_tracking/config.py` declares its names through
pydantic-settings with `env_prefix="telemetry_"`, so its seven `TELEMETRY_*` names
are added by hand (they are not string literals).

New side (the five configuration modules named by the task):

```
grep -oh '"[A-Z][A-Z_0-9]*"' \
  inference_server/inference_server/configuration.py \
  inference_server/inference_server/workflows/host.py \
  inference_model_manager/inference_model_manager/configuration.py \
  inference_models/inference_models/configuration.py \
  stream_vision/streamvision/stream/configuration.py | sort -u
```

316 literals. A second sweep over every `os.getenv` / `os.environ` read in the
five packages (`inference_server`, `inference_model_manager`, `inference_models`,
`workflows/roboflow_workflows`, `stream_vision/streamvision`) catches names read
outside a configuration module; it moves six legacy names from "not read" to (a):
`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `YOLO_OFFLINE`
(`inference_models/_offline.py:140-142`), `MODAL_WEB_ENDPOINT_URL`,
`MODAL_WS_ENDPOINT_URL`
(`roboflow_workflows/execution_engine/v1/dynamic_blocks/modal_executor.py:553,1216,1220`)
and `WORKFLOWS_PLUGINS`
(`roboflow_workflows/execution_engine/introspection/blocks_loader.py:44,606`).

Literals that are not environment names and are excluded from every table:
`L2CS` (a model version string, `env.py:253`), `WARNING` / `INFO` (log-level
defaults), `O_NOFOLLOW` (an `os` flag in `host.py`), and the commented-out
`SAM3_BPE_PATH`, `SAM3_CHECKPOINT_PATH`, `SAM3_REPO_PATH` (`env.py:917-918,920`).

Default comparison for every shared name was done by reading both definitions;
the line references below are the evidence.

## (b) Alias rows - `LEGACY_ENV_ALIASES`

| legacy name | new name | legacy evidence | new evidence | why they are the same setting |
|---|---|---|---|---|
| `MAX_ACTIVE_MODELS` | `INFERENCE_MAX_ACTIVE_MODELS` | `env.py:735` (`int`, default 8); consumed as the `WithFixedSizeCache(max_size=...)` LRU cap in `docker/config/cpu_http.py:54`, `gpu_http.py:54` | `inference_model_manager/configuration.py:51-53` (default 8): max concurrently loaded models, LRU drain-unload | Same LRU cap on loaded models, same default. |
| `PRELOAD_MODELS` | `INFERENCE_PRELOAD_MODELS` | `env.py:1394-1396` (comma list, default unset); loaded at startup in `inference/core/interfaces/http/http_api.py:3186-3284` | `inference_server/configuration.py:246,264-277` (`preload_model_ids()`, comma list); loaded unpinned in `app.py:121-181,346-356` | Same comma-separated startup preload list. Legacy also merges `PINNED_MODELS` into the preload set (`http_api.py:3231-3233`); the new server does the same, see (a). |
| `MEMORY_FREE_THRESHOLD` | `INFERENCE_MEMORY_FREE_THRESHOLD` | `env.py:1480-1482` (`float`, default 0.0, 0 disables); compared as `free_memory / total_memory < MEMORY_FREE_THRESHOLD` in `inference/core/managers/decorators/fixed_size_cache.py:326-328,335-337` | `inference_model_manager/configuration.py:57-59` (default 0.0, 0 disables); compared as `free / total < threshold` in `model_manager.py:66-83` | Same fraction-of-free-GPU-memory threshold that triggers eviction before a load, same units, same default. |
| `API_KEY` | `ROBOFLOW_API_KEY` | `env.py:222-223`: `API_KEY = os.getenv("ROBOFLOW_API_KEY") or os.getenv("API_KEY")`, so `API_KEY` is a legacy synonym of `ROBOFLOW_API_KEY` with lower precedence | `inference_server/configuration.py:403-405` and `workflows/host.py:389` already read both; `inference_models/configuration.py:58` reads only `ROBOFLOW_API_KEY`, and `inference_models/models/auto_loaders/core.py:250-254` / `weights_providers/roboflow.py:265-266` fall back to it when a load carries no key | The alias copies `API_KEY` into `ROBOFLOW_API_KEY` only when the latter is unset, which is exactly the legacy precedence, and lets `inference_models` see the key. `inference_server` behaviour is unchanged (both spellings were already read). |
| `LEGACY_MMP_LOAD_WAIT_S` | `INFERENCE_LEGACY_LOAD_TIMEOUT_S` | Historical: read by the removed legacy MMP adapter (default 600); the legacy server no longer reads it. Kept as an alias for migrating adapter deployments. | `inference_server/configuration.py:367-369` (default 300.0); the legacy-route load deadline in `legacy/bridge.py:874` and the pinned load timeout in `bridge.py:937` | Same budget: how long a legacy route blocks waiting for a load. Defaults differ (600 vs 300) but the names differ too, so this is an alias row, not a default row. |
| `LEGACY_MMP_INFER_TIMEOUT_S` | `INFERENCE_INFER_TIMEOUT_S` | Historical: read by the removed legacy MMP adapter (default 300); the legacy server no longer reads it. Kept as an alias for migrating adapter deployments. | `inference_server/configuration.py:109-116` (default 30.0); the per-inference `asyncio.wait_for` timeout in `gateway.py:884`, also part of the legacy sync budget in `legacy/bridge.py:1781` | Same budget: how long one inference may run before the request fails. Defaults differ (300 vs 30) but the names differ too. |

### Flag alias rows - `LEGACY_FLAG_ALIASES`

A flag alias propagates only when the legacy value parses as true under the
legacy `str2bool` set (`true`, `1`, `yes`, `y`, `t`, case-insensitive), and then
writes the literal string `True`. A false or unparseable legacy value leaves the
new name unset.

| legacy name | new name | legacy evidence | new evidence | why a flag alias |
|---|---|---|---|---|
| `RUNS_ON_JETSON` | `RUNNING_ON_JETSON` | `env.py:1286-1288`: `str2bool(os.getenv("RUNS_ON_JETSON", os.getenv("RUNNING_ON_JETSON", "False")))` | `inference_models/configuration.py:106`; parsed with `str2bool` in `runtime_introspection/core.py:202-203`, but tested by raw-string truthiness in `models/glm_ocr/glm_ocr_hf.py:33` and `models/cosmos3/cosmos3_reasoner_hf.py:69` | Two spellings of the same Jetson flag. A verbatim copy of `RUNS_ON_JETSON=False` would be truthy for the two raw-string consumers, so only a true value propagates. Shipped Jetson images already set `RUNNING_ON_JETSON=True` (`docker/dockerfiles/Dockerfile.onnx.jetson.6.2.0:862`, `7.2.0:630`, `5.1.1:181`). |

### Derived defaults - `ROBOFLOW_SERVICE_URLS` / `DERIVED_URL_DEFAULTS`

Legacy resolves these defaults from the region and environment
(`inference/core/utils/regions.py:33-54` matrix, `:60-72` region, `:75-90`
environment); the new packages read fixed defaults, so a staging or EU
deployment that relied on the derivation would silently point at the us/prod
hosts. The step runs first, before the alias rows, and only fills names that are
unset.

| name | inputs | derivation |
|---|---|---|
| `ROBOFLOW_ENVIRONMENT` | `PROJECT` | Set only when `ROBOFLOW_ENVIRONMENT` is unset and `PROJECT` is set: `prod` for `roboflow-platform`, `staging` for any other project (`regions.py:83-90`). `inference_models/configuration.py:69-93` reads it for `ROBOFLOW_API_HOST`. |
| `API_BASE_URL` | `ROBOFLOW_REGION`, `ROBOFLOW_ENVIRONMENT` / `PROJECT` | `api` column of the matrix below (`env.py:195-198`); read by `inference_server/configuration.py:170`. |
| `BUILDER_ORIGIN` | `ROBOFLOW_REGION`, `ROBOFLOW_ENVIRONMENT` / `PROJECT` | `app` column of the matrix below (`env.py:850-853`); read by `inference_server/configuration.py:233-240`. |
| `ROBOFLOW_API_HOST` | `API_BASE_URL` (explicit or derived above) | Set from `API_BASE_URL` when unset, without a log line. Legacy fetches model weights from `API_BASE_URL` (`inference/core/roboflow_api.py:738`); `inference_models` fetches them from `ROBOFLOW_API_HOST` (`weights_providers/roboflow.py:335`, default from `ROBOFLOW_REGION` x `ROBOFLOW_ENVIRONMENT` in `configuration.py:85-93`). An explicit `ROBOFLOW_API_HOST` wins. |

Region is `ROBOFLOW_REGION` stripped and lower-cased, default `us`; an unknown
region falls back to `us` (`regions.py:65-72`). Environment is
`ROBOFLOW_ENVIRONMENT` when set (`prod` only when it equals `prod`, else
`staging`), otherwise derived from `PROJECT`, otherwise `prod`.

| region | environment | `api` (`API_BASE_URL`) | `app` (`BUILDER_ORIGIN`) |
|---|---|---|---|
| `us` | `prod` | `https://api.roboflow.com` | `https://app.roboflow.com` |
| `us` | `staging` | `https://api.roboflow.one` | `https://app.roboflow.one` |
| `eu` | `prod` | `https://api.roboflow.eu` | `https://app.roboflow.eu` |
| `eu` | `staging` | `https://api.roboflow-eu.one` | `https://app.roboflow-eu.one` |

## (c) Default rows - `LEGACY_DEFAULTS`

| name | legacy default | new default | legacy evidence | new evidence | consumer in the new server |
|---|---|---|---|---|---|
| `ALLOW_URL_TO_NON_GLOBAL_ADDRESSES` | `True` | `False` | `env.py:81-87` (default True "to preserve the legacy behaviour") | `inference_server/configuration.py:151-153` | `framework/input_parsers/url_fetch.py:268-270,302-304` |
| `MAX_IMAGE_URL_REDIRECTS` | `30` | `3` | `env.py:77-80` ("30 mirrors the historical `requests` default") | `inference_server/configuration.py:154` | `framework/input_parsers/url_fetch.py:71` |
| `ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM` | `True` | `False` | `env.py:1366-1368` | `inference_server/configuration.py:364-366` | `workflows/host.py:1443` |

All three are permissive legacy defaults on the input boundary. The rows exist
because the plan requires self-hosted defaults to equal legacy defaults; hosted
pools that want the stricter value set it in infra env.

### Seed entries not carried

The task seed listed `INFERENCE_MAX_IMAGES_PER_REQUEST: "0"` and
`INFERENCE_INFER_TIMEOUT_S: "0"`. Neither name exists in `inference/core/env.py`,
so neither is a default row under the ruling (same spelling, different default).
`INFERENCE_MAX_IMAGES_PER_REQUEST=0` would be safe (`image_limits.py:20-21` treats
`limit > 0` as the only enforcing case) but removes a request-count guard legacy
never had, which is an infra-env decision. `INFERENCE_INFER_TIMEOUT_S=0` is not
"unbounded": `gateway.py:884` passes it straight to `asyncio.wait_for`, so every
inference would time out immediately. Legacy parity for these two is recorded
under "New-stack-only names" below.

## Infra table (rows (b) and (c))

Pool values come from the hosting summary (plan section 2.1). `unset` means the
summary gives no value for that pool. The summary lists the cpu-direct env as the
GPU-pool env plus additions, so cpu-direct inherits the GPU-pool values; the vLLM
pool summary lists only `VLLM_PROXY_ENABLED`, `VLLM_BASE_URL` and
`HTTP_API_THREADPOOL_WORKERS`, and the dedicated deployments list nothing.

| legacy name | new name | legacy default | new default | value on GPU pools | cpu-direct | vLLM pools | dedicated |
|---|---|---|---|---|---|---|---|
| `MAX_ACTIVE_MODELS` | `INFERENCE_MAX_ACTIVE_MODELS` | `8` | `8` | `70` | `70` | `unset` | `unset` |
| `PRELOAD_MODELS` | `INFERENCE_PRELOAD_MODELS` | unset | unset | set on the LMM pool only (value not in the summary) | `unset` | `unset` | `unset` |
| `MEMORY_FREE_THRESHOLD` | `INFERENCE_MEMORY_FREE_THRESHOLD` | `0.0` | `0.0` | `unset` | `unset` | `unset` | `unset` |
| `API_KEY` | `ROBOFLOW_API_KEY` | unset | unset | `unset` | `unset` | `unset` | `unset` |
| `API_BASE_URL` | same | region x environment matrix | `https://api.roboflow.com` (module derives the matrix value) | `unset` | `unset` | `unset` | `unset` |
| `BUILDER_ORIGIN` | same | region x environment matrix | `PROJECT`-only, us hosts (module derives the matrix value) | `unset` | `unset` | `unset` | `unset` |
| `ROBOFLOW_ENVIRONMENT` | same (derived from `PROJECT`) | `prod` unless `PROJECT` differs from `roboflow-platform` | `prod` (`inference_models/configuration.py:69`) | `unset` | `unset` | `unset` | `unset` |
| `ROBOFLOW_API_HOST` | same (filled from `API_BASE_URL`) | not a legacy name | region x environment matrix (`inference_models/configuration.py:85-93`) | `unset` | `unset` | `unset` | `unset` |
| `RUNS_ON_JETSON` | `RUNNING_ON_JETSON` (flag alias) | `False` | unset (treated as not Jetson) | `unset` | `unset` | `unset` | `unset` |
| `LEGACY_MMP_LOAD_WAIT_S` | `INFERENCE_LEGACY_LOAD_TIMEOUT_S` | `600` | `300.0` | `unset` | `unset` | `unset` | `unset` |
| `LEGACY_MMP_INFER_TIMEOUT_S` | `INFERENCE_INFER_TIMEOUT_S` | `300` | `30.0` | `unset` | `unset` | `unset` | `unset` |
| `ALLOW_URL_TO_NON_GLOBAL_ADDRESSES` | same | `True` | `False` (module ships `True`) | `unset` | `unset` | `unset` | `unset` |
| `MAX_IMAGE_URL_REDIRECTS` | same | `30` | `3` (module ships `30`) | `unset` | `unset` | `unset` | `unset` |
| `ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM` | same | `True` | `False` (module ships `True`) | `unset` | `unset` | `unset` | `unset` |

`PINNED_MODELS` and `PRELOAD_HF_IDS` are read under the same spelling, see (a).
Hosted names from the summary that are legacy-only today and therefore need an
infra decision rather than a mapping:
`MODELS_CACHE_AUTH_ENABLED`,
`ENABLE_PROMETHEUS`, the `WEBRTC_*` names of the (d) table,
`VLLM_PROXY_ENABLED`. Each is in the (d) table. `WEBRTC_WORKER_ENABLED` is read,
but a pool that relied on its legacy default has to set it.

## (a) Shared names

Read under the same spelling with the same default. `env.py:N` is the legacy
definition; the last column is the new reader.

### Read by `inference_server/configuration.py`

| name | legacy | new | default |
|---|---|---|---|
| `ALLOW_URL_INPUT` | `env.py:49` | `configuration.py:363` (also `inference_models/configuration.py:217`) | `True` |
| `WHITELISTED_DESTINATIONS_FOR_URL_INPUT` | `env.py:54-56` | `configuration.py:141-143` (also `inference_models/configuration.py:225-227`) | unset |
| `BLACKLISTED_DESTINATIONS_FOR_URL_INPUT` | `env.py:61-63` | `configuration.py:145-147` (also `inference_models/configuration.py:233-235`) | unset |
| `ALLOW_API_KEY_FROM_HEADERS` | `env.py:229` | `configuration.py:314-316`; when off, the legacy-compatible, Workflow and builder routes ignore the Bearer header key (`legacy/common.py`); hosted authorization (`hosted/common.py`) applies the same rule outside `/v2/`; `/v2/...` routes always read the header | `True` |
| `ALLOW_NON_HTTPS_URL_INPUT` | `env.py:50` | `configuration.py:155-157` (also `inference_models/configuration.py:218-220`); applied on legacy-compatible routes and workflow image inputs (`legacy/common.py`) and on `/v2` image URLs (`framework/input_parsers/url_fetch.py`) | `False` |
| `ALLOW_URL_INPUT_WITHOUT_FQDN` | `env.py:51-53` | `configuration.py:158-160` (also `inference_models/configuration.py:221-223`); applied on legacy-compatible routes and workflow image inputs (`legacy/common.py`) and on `/v2` image URLs (`framework/input_parsers/url_fetch.py`) | `False` |
| `VALIDATE_IMAGE_URL_REDIRECTS` | `env.py:74-76` | `configuration.py:161-163`; on legacy-compatible routes and workflow image inputs redirect targets are checked against the URL rules only when it is on (`legacy/common.py`); `/v2` checks every redirect target regardless | `False` |
| `ALLOW_ORIGINS` | `env.py:191` | `configuration.py:402` | `*` |
| `API_BASE_URL` | `env.py:195-198` | `configuration.py:170` | `https://api.roboflow.com` for the us/prod case; the module derives the other cases, see note 1 |
| `ROBOFLOW_API_EXTRA_HEADERS` | `env.py:216` | `configuration.py:669`; `platform_http.py` (`build_platform_service_headers`): sent on the weights downloads of model loads of the default gateway and on model metadata lookups | unset |
| `ROBOFLOW_API_KEY` | `env.py:222-223` | `configuration.py:310,403-405`; `inference_models/configuration.py:58` | unset |
| `API_KEY` | `env.py:222-223` | `configuration.py:403-405`; `host.py:389` | unset; also aliased for `inference_models`, see (b) |
| `CLIP_VERSION_ID` | `env.py:239` | `configuration.py:384`; `host.py:325` | `ViT-B-16` |
| `PERCEPTION_ENCODER_VERSION_ID` | `env.py:245-247` | `configuration.py:385-387` | `PE-Core-L14-336` |
| `OWLV2_VERSION_ID` | `env.py:260` | `configuration.py:395` | `owlv2-large-patch14-ensemble` |
| `CLIP_MAX_BATCH_SIZE` | `env.py:293` | `configuration.py:379` | `8` |
| `SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE` | `env.py:296-298` | `configuration.py:381-383` | `0`: no limit, as is any value `<= 0`; the limit applies only under `GCP_SERVERLESS` |
| `CLASS_AGNOSTIC_NMS` | `env.py:301-305` | `configuration.py:396`; `streamvision/stream/configuration.py:29,34` | `False` |
| `CORE_MODELS_ENABLED` | `env.py:313` | `configuration.py:410` | `True` |
| `CORE_MODEL_CLIP_ENABLED` | `env.py:316` | `configuration.py:411` | `True` |
| `CORE_MODEL_PE_ENABLED` | `env.py:319` | `configuration.py:412`; `host.py:332-334` | `True` |
| `CORE_MODEL_PRETRAINED_IMAGE_EMBEDDINGS_ENABLED` | `env.py:323-325` | `configuration.py:413-415`; when off, `dinov2/small`, `dinov3/vits16` and `siglip2/base-patch16-224` answer 500 `Service misconfiguration.` on the legacy-compatible routes and Workflow steps, as legacy answers a model type it has no class for (`legacy/bridge.py:503-508`); `PRELOAD_MODELS` is not gated | `True` |
| `CORE_MODEL_SAM_ENABLED` | `env.py:328` | `configuration.py:416` | `True` |
| `CORE_MODEL_SAM2_ENABLED` | `env.py:329` | `configuration.py:417`; `host.py:326-328` | `True` |
| `CORE_MODEL_SAM3_ENABLED` | `env.py:330` | `configuration.py:418`; `host.py:329-331` | `True` |
| `CORE_MODEL_OWLV2_ENABLED` | `env.py:332` | `configuration.py:419-421` | `False` |
| `SAM3_MAX_PROMPT_BATCH_SIZE` | `env.py:335` | `configuration.py:390-392` | `16` |
| `SAM3_EXEC_MODE` | `env.py:336-341` | `configuration.py:459`; `host.py:123` | `local` |
| `SAM3_FINE_TUNED_MODELS_ENABLED` | `env.py:345-348` | `configuration.py:460-462` | `True` unless `SAM3_EXEC_MODE=remote` |
| `CORE_MODEL_GAZE_ENABLED` | `env.py:355` | `configuration.py:422`; `host.py:335-337`; with `CORE_MODELS_ENABLED`, a `gaze/...` model id answers 410 `FeatureDeprecatedError` on the legacy-compatible routes, after the id checks and, under cache auth, the access check; `/infer/embeddings` answers 501, a Workflow model step fails with `FeatureDeprecatedError` (410), `/start` keeps its registry answer; with either flag off it answers 500 `Service misconfiguration.` (`legacy/bridge.py`) | `True` |
| `CORE_MODEL_DOCTR_ENABLED` | `env.py:367` | `configuration.py:423-425` | `True` |
| `CORE_MODEL_EASYOCR_ENABLED` | `env.py:370` | `configuration.py:426-428` | `True` |
| `CORE_MODEL_TROCR_ENABLED` | `env.py:373` | `configuration.py:429-431` | `True` |
| `CORE_MODEL_PPOCR_ENABLED` | `env.py:376` | `configuration.py:432-434` | `True` |
| `CORE_MODEL_GROUNDINGDINO_ENABLED` | `env.py:379-381` | `configuration.py:435-437` | `True` |
| `LMM_ENABLED` | `env.py:383` | `configuration.py:441`; `host.py:321` | `False` |
| `DEPTH_ESTIMATION_ENABLED` | `env.py:397` | `configuration.py:443-445`; `host.py:348-350` | `True` |
| `ACTION_RECOGNITION_ENABLED` | `env.py:398` | `configuration.py:447-449` | `True` |
| `MAX_VIDEO_DOWNLOAD_SIZE_MB` | `env.py:431` | `configuration.py:450-452`; largest clip an action-recognition request may pull from a URL or carry as base64 (`legacy/video.py`); `-1` removes the cap | `512` |
| `VIDEO_DOWNLOAD_TIMEOUT_SECONDS` | `env.py:435-437` | `configuration.py:453-455`; wait for the connection and then for each chunk of a clip pulled from a URL (`legacy/video.py`); `-1` removes it | `60` |
| `MAX_VIDEO_DURATION_SECONDS` | `env.py:441` | `configuration.py:456-458`; longest clip one action-recognition request classifies (`legacy/video.py`); `-1` removes the limit | `600` |
| `ACTION_RECOGNITION_PROCESSING_TIMEOUT_SECONDS` | `env.py:442-444` | `legacy/action_recognition.py:44-46`; processing budget of one action-recognition request, counted from before the clip is fetched and checked between steps (before each window and model call, and per frame while decoding or recounting); a request found past it answers 504, while a running download, frame read or model call is not interrupted. Must be positive and finite | `600` |
| `MAX_ACTION_RECOGNITION_CANDIDATES` | `env.py:445-447` | `legacy/action_recognition.py:47-49`; most unmerged candidate spans one request with `include_candidates` may collect; past it the request answers 413 without partial results | `250000` |
| `MAX_ACTION_RECOGNITION_RESPONSE_BYTES` | `env.py:448-450` | `legacy/action_recognition.py:50-52`; largest serialised action-recognition response; past it the request answers 413 without partial results | `67108864` |
| `MOONDREAM2_ENABLED` | `env.py:402` | `configuration.py:442`; `host.py:347` | `True` |
| `SAM3_3D_OBJECTS_ENABLED` | `env.py:408` | `configuration.py:446`; `host.py:339-341` | `False` |
| `CORE_MODEL_YOLO_WORLD_ENABLED` | `env.py:413-415` | `configuration.py:438-440` | `True` |
| `GET_MODEL_REGISTRY_ENABLED` | `env.py:677` | `configuration.py:407-409` | `True` |
| `LEGACY_ROUTE_ENABLED` | `env.py:693` | `configuration.py:317-319` | `True` |
| `SECURE_GATEWAY` | `env.py:699-702` | `configuration.py:666` and `host.py` (both the normalised `inference_models/configuration.py:96-98` value); the hosted workspace lookup of `auth.py` follows it for the dedicated and serverless paths only | unset |
| `MODEL_CACHE_DIR` | `env.py:822` | `configuration.py:667`; `inference_models/configuration.py:111-113` | `/tmp/cache` |
| `ENABLE_BUILDER` | `env.py:844` | `configuration.py:232`; `workflows/router.py` honours `air_gapped` on `/workflows/blocks/describe` only when it is set | `False` |
| `BUILDER_ORIGIN` | `env.py:850-853` | `configuration.py:233-240` | `https://app.roboflow.com` for the us/prod case; the module derives the other cases, see note 1 |
| `ENABLE_DASHBOARD` | `env.py:868` | `configuration.py:227` | `False` |
| `NUM_WORKERS` | `env.py:871` | `configuration.py:207` | `1` |
| `API_LOGGING_ENABLED` | `env.py:680` | `configuration.py:209`; `middlewares/correlation_id.py`: selects `CORRELATION_ID_HEADER` and accepts any non-empty id when true, `X-Request-ID` and version 4 UUID-only ids when false, like the legacy correlation library defaults; `logging_config.py`: JSON application logs when true | `False` |
| `STRUCTURED_API_LOGGING` | `env.py:684` | `configuration.py:214`; `logging_config.py`: with `API_LOGGING_ENABLED`, the structured access log middleware replaces uvicorn's access line, health paths at `DEBUG`, like the legacy `structured_access_log` middleware | `False` |
| `CORRELATION_ID_LOG_KEY` | `env.py:690` | `configuration.py:215`; `logging_config.py`: JSON field of the correlation id | `request_id` |
| `CORRELATION_ID_HEADER` | `env.py:687` | `configuration.py:208`; `middlewares/correlation_id.py`, honoured only with `API_LOGGING_ENABLED=true` | `X-Request-ID` |
| `PORT` | `env.py:879` | `configuration.py:205`; `app.py:795` | `9001` |
| `SAM_VERSION_ID` | `env.py:915` | `configuration.py:388` | `vit_h` |
| `SAM2_VERSION_ID` | `env.py:916` | `configuration.py:389` | `hiera_large` |
| `DISABLE_SAM3_LOGITS_CACHE` | `env.py:929` | `configuration.py:472-474` | `False` |
| `DISABLE_SAM2_LOGITS_CACHE` | `env.py:912` | `configuration.py:475-477`; `legacy/translation.py`: gates the SAM2 logits cache | `False` |
| `SAM3_MAX_DETECTIONS` | `env.py:924` | `configuration.py:478`; `legacy/translation.py`: sent as `max_detections` with every SAM3 text-prompt segmentation | `-1` |
| `MAX_DETECTIONS` | `env.py:750-752` | `configuration.py:401`; `legacy/translation.py`: sent as `max_detections` (with `iou_threshold` `0.3`) with every `/owlv2/infer` request; also the stream default above | `300` |
| `EASYOCR_VERSION_ID` | `env.py:932` | `configuration.py:393` | `english_g2` |
| `INFERENCE_SERVER_ID` | `env.py:935` | `configuration.py:406`; `server_identity.py`: `/info` `uuid`; when unset it is generated once per process as in legacy (six random characters plus `-JETSON-<serial>` or `-GPU-<index>`, `UNKNOWN` on failure; GPU is detected through torch, not pynvml) | unset |
| `DISABLE_WORKFLOW_ENDPOINTS` | `env.py:1067` | `configuration.py:323-325` | `False` |
| `WORKFLOWS_MAX_CONCURRENT_STEPS` | `env.py:1128` | `configuration.py:479-481` | `8` |
| `ENABLE_WORKFLOWS_PROFILING` | `env.py:1330` | `configuration.py:497-499` | `False` |
| `WORKFLOWS_PROFILER_BUFFER_SIZE` | `env.py:1331` | `configuration.py:500-502` | `64` |
| `WORKFLOWS_BLOCK_CLOSE_DEADLINE_SECONDS` | `env.py:1334-1336` | `configuration.py`; `streams/configuration.py`: seconds a workflow pipeline gives blocks to finish in-flight work (the Video Clip Recorder muxing and uploading pending clips) between `prepare_close()` and `close()` when it ends | `30.0` |
| `WORKFLOWS_PROFILING_DIRECTORY` | `env.py:1337-1339` | `configuration.py:509-511`; directory where a stream pipeline writes its Workflow profiler trace | `./inference_profiling` |
| `WORKFLOWS_DEFINITION_CACHE_EXPIRY` | `env.py:1340-1342` | `configuration.py:512-514` | `900` |
| `USE_FILE_CACHE_FOR_WORKFLOWS_DEFINITIONS` | `env.py:1343-1345` | `configuration.py`; `workflows/host.py`, `workflows/definition_cache.py`: a saved Workflow definition fetched from the platform is written under `{MODEL_CACHE_DIR}/workflow/<workspace>/` in the legacy layout and served from there when the platform cannot be reached (connection error, timeout, HTTP 5xx answer, offline mode); forced on in offline mode, where the file cache is the only source | `True` |
| `SINGLE_TENANT_WORKFLOW_CACHE` | `env.py:1346-1348` | `configuration.py`; `workflows/definition_cache.py`: `True` keeps definition files in the `.canonical-v2` namespace without a tenant fingerprint and reads the pre-namespace `<workspace>/<workflow>.json` files, and drops the tenant fingerprint from the Redis or in-memory definition key, so any API key reuses an entry; forced on in offline mode, which also reads `.tenanted-v2` entries written online | `False` |
| `ALLOW_WORKFLOWS_FONTS_DOWNLOAD` | `env.py:1371-1373` | `configuration.py:531-533` | `True` |
| `ROBOFLOW_INTERNAL_SERVICE_SECRET` | `env.py:1378` | `configuration.py:671`; `platform_http.py` (`build_platform_service_headers`): sent as `X-Roboflow-Internal-Service-Secret` on the weights downloads of model loads of the default gateway, of the SAM2 and SAM3 video blocks and on model metadata lookups; `usage/delivery.py`: sent in the same header on usage reports that go straight to `API_BASE_URL` | unset |
| `ROBOFLOW_INTERNAL_SERVICE_SECRET_SECONDARY` | `env.py:1380-1382` | `configuration.py`; `hosted/serverless_context.py`: optional secondary value; the `X-Internal-Remote-Exec-Req` request header is accepted when it equals `ROBOFLOW_INTERNAL_SERVICE_SECRET` or this value; never sent as this server's own credential; the server does not start when this is set and `ROBOFLOW_INTERNAL_SERVICE_SECRET` is not. To change a value without rejecting calls between servers (each server sends its primary): first set the new value here on every server, then make the new value the primary and move the old value here, then remove the old value from here | unset |
| `ROBOFLOW_INTERNAL_SERVICE_NAME` | `env.py:1388` | `configuration.py:670` | unset |
| `ROBOFLOW_SERVICE_SECRET` | `env.py:899` | `configuration.py`; `hosted/common.py`, `legacy/router.py`, `usage/request_hook.py`: a request with `countinference=false` and a `service_secret` equal to it is served and its usage row is `billable: false`; `/{dataset_id}/{version_id}` answers 500 `Service misconfiguration.` to `countinference=false` without a matching secret, every other route ignores the flag and bills the request | unset |
| `ROBOFLOW_SERVICE_SECRET_SECONDARY` | `env.py:901` | `configuration.py`; `hosted/common.py`: optional secondary value; a `service_secret` is accepted when it equals `ROBOFLOW_SERVICE_SECRET` or this value; never sent as this server's own credential (nested remote calls of an accepted request carry `ROBOFLOW_SERVICE_SECRET`), but a value presented by a caller may be passed on in its usage row; the server does not start when this is set and `ROBOFLOW_SERVICE_SECRET` is not. To change a value without rejecting calls between servers (each server sends its primary): first set the new value here on every server, then make the new value the primary and move the old value here, then remove the old value from here | unset |
| `ENFORCE_CREDITS_VERIFICATION` | `env.py:669-671` | `configuration.py`; `framework/model_stat.py`: model metadata lookups send `x-enforce-credits-verification: true` unless the request is `countinference=false` with a matching `ROBOFLOW_SERVICE_SECRET`, read from the query as the routes' typed boolean parameter on every deployment (on `/v2` routes from the JSON body first, then the query); the lookups of workflow steps always send it; `workflows/host.py` (`build_weights_provider_headers`): the weights downloads of the SAM2 and SAM3 video blocks send it too; the weights downloads of model loads of the default gateway do not (a load carries no request) | `False` |
| `EXECUTION_ID_HEADER` | `inference_sdk/config.py:190` | `configuration.py:210`; `middlewares/correlation_id.py`, `hosted/serverless_context.py`: under `GCP_SERVERLESS` names the request header that carries the execution id (a generated `<time_ns>_<4 hex>` when absent or empty) and the response header that echoes it | `execution_id` |
| `WORKFLOWS_REMOTE_EXECUTION_TIME_FORWARDING` | `env.py:673-675` | `configuration.py:698-700`; `hosted/serverless_context.py`: under `GCP_SERVERLESS`, `False` stops the `X-Remote-Processing-Time` and `X-Remote-Processing-Times` response headers | `True` |
| `MODELS_CACHE_AUTH_CACHE_TTL` | `env.py:787` | `configuration.py:678-680` (`WORKSPACE_CACHE_TTL_S`); sizes the api_key to workspace lookup cache, not the model-access cache, which is sized by `INFERENCE_MODEL_STAT_CACHE_TTL_S` | `900` |
| `MODELS_CACHE_AUTH_CACHE_MAX_SIZE` | `env.py:790-792` | `configuration.py:681-683` (`WORKSPACE_CACHE_MAX_SIZE`); sizes the api_key to workspace lookup cache, not the model-access cache, which is sized by `INFERENCE_MODEL_STAT_CACHE_SIZE` | `100000000` |
| `PRELOAD_API_KEY` | `env.py:1402` | `configuration.py:182-184,259-261`; `app.py:360` | unset; see note 2 |
| `PINNED_MODELS` | `env.py:1407-1409` | `configuration.py:247,280-291`; loaded pinned in `app.py:121-181,347-356` | unset |
| `PRELOAD_HF_IDS` | `env.py:282` | `configuration.py:251,294-302`; loaded as `owlv2/<name>` in `hf_preload.py:27-56`, started by `app.py:348,357-365` | unset |
| `CONFIDENCE_LOWER_BOUND_OOM_PREVENTION` | `env.py:1533-1535` | `configuration.py:376-378` | `0.01` |
| `MAX_CONCURRENT_INFERENCE_REQUESTS` | `env.py:1129-1131` | `configuration.py:488-490`; `app.py` adds the limiter only when `>0` | `0` |
| `CONCURRENT_INFERENCE_REQUESTS_QUEUE_TIMEOUT` | `env.py:1132-1134` | `configuration.py:491-493`; used by the limiter in `app.py` | `30` |
| `HTTP_API_SHARED_WORKFLOWS_THREAD_POOL_WORKERS` | `env.py:1710-1712` | `configuration.py:482-484` | `16` |
| `HTTP_API_SHARED_WORKFLOWS_THREAD_POOL_ENABLED` | `env.py:1707-1709` | `configuration.py:485-487`; `app.py` lifespan: `False` creates no shared pool and the workflow routes pass `executor=None`, as legacy does | `True` |
| `HTTP_API_THREADPOOL_WORKERS` | `env.py:1716` | `configuration.py:494-496`; `app.py` lifespan: when set, resizes the anyio default thread limiter and logs one line; a non-positive or non-integer value stops startup | unset (anyio default left untouched) |
| `OFFLINE_MODE` | `env.py:507` (owned by `inference_models._offline`) | `configuration.py:331`; `host.py:72`; `inference_models/configuration.py:119-121`. Legacy recorded no usage and sent nothing offline; the new server records and queues usage rows as online and sends them whenever the platform answers, so a deployment that goes online later delivers what it queued | `False` |
| `LOG_LEVEL` | `env.py:732` | `configuration.py:213`; `logging_config.py`: level of the `inference_server` logger, like legacy's `inference` logger; uvicorn's loggers keep uvicorn's defaults; `inference_models` reads it separately, see its table | `WARNING` |
| `OTEL_TRACING_ENABLED` | `env.py:795` | `configuration.py:346,355-357` (forced off under `OFFLINE_MODE`); `telemetry.py` | `False` |
| `OTEL_SERVICE_NAME` | `env.py:796` | `configuration.py:347`; `telemetry.py` | `inference-server` |
| `OTEL_EXPORTER_PROTOCOL` | `env.py:797` | `configuration.py:348`; `telemetry.py` | `grpc` |
| `OTEL_EXPORTER_ENDPOINT` | `env.py:798` | `configuration.py:349`; `telemetry.py` | `localhost:4317` |
| `OTEL_SAMPLING_RATE` | `env.py:799` | `configuration.py:350`; `telemetry.py` | `1.0` |
| `OTEL_TRACE_EXPORT_INTERVAL_MS` | `env.py:800` | `configuration.py:351-353`; `telemetry.py` | `5000` |
| `OTEL_METRICS_ENABLED` | `env.py:801` | `configuration.py:354,355-357` (forced off under `OFFLINE_MODE`); `telemetry.py` | `True` |
| `OTEL_METRIC_EXPORTER_ENDPOINT` | `env.py:805` | `configuration.py:358`; `telemetry.py` (falls back to `OTEL_EXPORTER_ENDPOINT`) | unset |
| `OTEL_METRIC_EXPORT_INTERVAL_MS` | `env.py:806-808` | `configuration.py:359-361`; `telemetry.py` | `10000` |
| `DOCKER_SOCKET_PATH` | `env.py:1328` | `configuration.py:750`; `ops/router.py`: `GET /device/stats` reads this container's statistics from the Docker socket at this path and answers the legacy 404 hint when it is unset | unset |
| `SECURE_GATEWAY_HEALTH_ENDPOINT_ENABLED` | `env.py:720-722` | `configuration.py:751-753`; `ops/router.py`: registers `GET /secure-gateway/health` outside `LAMBDA` / `GCP_SERVERLESS` | `False` |
| `SECURE_GATEWAY_HEALTH_CHECK_TIMEOUT` | `env.py:727-729` | `configuration.py:754-756`; `ops/secure_gateway.py`: timeout in seconds of the gateway probe | `5` |
| `ROBOFLOW_API_VERIFY_SSL` | `env.py:1477` | `configuration.py:757`; `ops/secure_gateway.py`: `False` disables certificate verification for the secure gateway probe, `platform_http._platform_request` and the direct platform calls in `workflows/host.py`, and logs one warning at startup; the aiohttp workspace lookups of `auth.py`, as in legacy, and the platform calls made inside the model packages always verify | `True` |
| `NOTEBOOK_ENABLED` | `env.py:856` | `configuration.py:758`; `ops/router.py`: `GET /notebook/start` starts JupyterLab; the server images do not include JupyterLab, so the route answers an error until it is installed in the environment | `False` |
| `NOTEBOOK_PORT` | `env.py:862` | `configuration.py:759`; `ops/notebook.py` | `9002` |
| `NOTEBOOK_PASSWORD` | `env.py:859` | `configuration.py:760`; `ops/notebook.py`: JupyterLab token and password, passed as single arguments | legacy `roboflow`; new: unset, and then a random token is generated once per process and returned by `GET /notebook/start` (redirect URL and `browserless` answer). Limitation: with `NUM_WORKERS` above 1 and no password set every worker process has its own token, so a worker that did not start JupyterLab reports a token JupyterLab does not accept; set `NOTEBOOK_PASSWORD` explicitly in that case |
| `ENABLE_IN_MEMORY_LOGS` | `env.py:865` | `configuration.py:761`; `ops/memory_logs.py`: keeps the last 1000 log records for `GET /logs`, with the values of key-bearing parameters (`api_key`, `token`, `password`, ...) removed before a record is stored | `False` |
| `METRICS_ENABLED` | `env.py:811-813` | `configuration.py`; `pingback.py`: `False` stops the periodic post to `METRICS_URL` and the recording of inferences for it; forced off under `LAMBDA`, `GCP_SERVERLESS` and offline mode | `True` |
| `METRICS_INTERVAL` | `env.py:816` | `configuration.py`; `pingback.py`: seconds between posts, and the window of inferences each post carries; recorded inferences are kept for twice this long | `60` |
| `METRICS_URL` | `env.py:819` | `configuration.py`; `pingback.py`: destination of the post, routed through `SECURE_GATEWAY` when set | `{API_BASE_URL}/inference-stats` |
| `TINY_CACHE` | `env.py:290` | `configuration.py`; `pingback.py`: `True` records the condensed item (request fields `api_key`, `confidence`, `model_id`, `model_type`, `source`, `source_info`; per prediction `class` and `confidence`); `False` records the full request and response as JSON without their `image` fields (removed when recorded, not when the report is built), unless the item exceeds 8192 values, 128 Ki characters of strings or 256 KiB of JSON, or a response is not a response entity or holds a non-finite number, in which case the condensed item is recorded; strings of the full item are not truncated | `True` |
| `TAGS` | `env.py:945` | `configuration.py`; `pingback.py`: comma-separated list posted as `tags` | empty |
| `METRICS_COLLECTOR_BASE_URL` | `env.py:210-213` | `configuration.py`: base of the usage endpoint default | `API_BASE_URL` |
| `API_PROXY_BASE_URL` | `env.py:199` | `configuration.py:171`; `workflows/host.py`: base of the platform requests whose endpoint is under `apiproxy/` or `api-proxy/` | `API_BASE_URL` |
| `TELEMETRY_API_USAGE_ENDPOINT_URL` | `usage_tracking/config.py:18` | `configuration.py`; `usage/collector.py`: destination of usage rows, routed through `SECURE_GATEWAY` when set; certificates are verified unless the requested host is `localhost` or `127.0.0.1`. `usage/request_hook.py` records one `request` row per request of the legacy model and workflow routes (`/infer/*`, the core model routes, `/{dataset_id}/{version_id}`, `/workflows/run` and `/{workspace_name}/workflows/{workflow_id}`); `usage/rows.py` records the legacy nested rows of the request: a `model` row per model call served by this server (route calls and local workflow steps, with the model-side duration and megapixel buckets), a `workflows` row per workflow run and a `workflow_block` row per custom Python block run, all inheriting the request's key, billing opt-out, source tags and execution session; remote workflow steps are recorded by the server that runs them, and an authenticated opt-out and the request's `source` and `source_info` tags are handed to the SDK for them (an inherited `source_info` adds `source_info_origin=context` on query-string calls, not in v1 task payloads). A stream pipeline records the same `workflows`, `model` and `workflow_block` rows per run. `POST /v2/models/infer` records the same `request` row, and one `model` row per invocation of the model handler, both attributed to the `Authorization` Bearer key and the `model_id` query parameter and non-billable when the request opts out with `countinference=false` and a valid `service_secret` in its JSON body or query; a request rejected by validation or by the model load before the handler runs records no `model` row. The `model` row counts one frame per image, takes its labels from the registry lookup that authorised the request and from the loaded models' metadata (one `stats()` call shared by all requests fills it for every loaded model for `INFERENCE_LEGACY_ROUTE_METADATA_TTL_S`, like the legacy routes; labels already cached are used at once, even when expired, while that call renews them; a request whose model has no cached labels waits for the call after the handler returns, at most 0.25 s; a new call starts only when none is running and 5 s have passed since the last one ended; a request cancelled while it waits is recorded with the cached labels), buckets the frames by the model's fixed input size when it has one, by each image's size when the model's labels say it has none, and in the `unknown` bucket while its labels are not known, and reports the round-trip duration. Nothing else under `/v2/*` is recorded. Offline mode records as online (legacy recorded nothing). A request that raises or is not answered with HTTP 200 is logged at DEBUG level with the error class name or the status only, never above; the rows stay queued | `{METRICS_COLLECTOR_BASE_URL}/usage/inference` |
| `TELEMETRY_FLUSH_INTERVAL` | `usage_tracking/config.py:22,28` | `configuration.py`; `usage/collector.py`: seconds between two moves of aggregated usage rows to the queue, and between two send attempts; after a send pass answered only with failures the next pass of the sender thread waits this interval doubled per consecutive such pass, up to 5 minutes, and an accepted request resets it (legacy retried every interval); legacy rejects a value outside 10..300, the new server clamps it into that range | `10` |
| `TELEMETRY_USE_PERSISTENT_QUEUE` | `usage_tracking/config.py:23` | `configuration.py`; `usage/collector.py`: `True` queues usage rows in `{MODEL_CACHE_DIR}/usage.db` with API keys stored as hashes; a process takes from the file only the rows of the API keys it has served and leaves the others for a process that serves them (legacy posted them with the hash as the key); rows left in the file for 30 days are deleted, one warning line naming the count; `False`, `LAMBDA` or `GCP_SERVERLESS` queue them in memory | `True` |
| `TELEMETRY_QUEUE_SIZE` | `usage_tracking/config.py:24,29` | `configuration.py`; `usage/collector.py`: slots of the in-memory usage queue; a full queue is merged into one slot, nothing is dropped; legacy rejects a value outside 10..10000, the new server clamps it into that range | `10` |
| `REDIS_HOST` | `env.py:885` | `configuration.py`; `workflows/redis_cache.py`: when set, the Workflows cache handed to blocks and the active learning middleware is this Redis, with the legacy key, value and lock encoding; unreachable at startup or without the `redis` package, the in-memory cache is used after one error line. `usage/collector.py`: under `LAMBDA` or `GCP_SERVERLESS`, usage rows are written to this Redis for an external reader instead of being sent; needs the `redis` package, without it rows are queued in memory and sent by the server | unset |
| `REDIS_PORT` | `env.py:888` | `configuration.py`; `usage/queues.py`, `workflows/redis_cache.py` | `6379` |
| `REDIS_SSL` | `env.py:889` | `configuration.py`; `usage/queues.py`, `workflows/redis_cache.py` | `False` |
| `REDIS_TIMEOUT` | `env.py:890` | `configuration.py`; `usage/queues.py`, `workflows/redis_cache.py`: socket and connect timeout in seconds | `2.0` |
| `ACTIVE_LEARNING_ENABLED` | `env.py:979-981` | `configuration.py:337-339`; forced off in offline mode; `legacy/active_learning_registration.py` (`start`): when on and `roboflow-workflows` is installed, inferences on `/infer/object_detection`, `/infer/instance_segmentation`, `/infer/classification` and `/{dataset_id}/{version_id}` are registered on a bounded worker pool, in the background, or before the response when `LAMBDA` or `GCP_SERVERLESS` is set | `True` |
| `ACTIVE_LEARNING_TAGS` | `env.py:982` | `configuration.py:340-343`; `active_learning/core.py` (`collect_tags`): comma-separated tags put on every registered image, split without trimming | unset |
| `TRANSIENT_ROBOFLOW_API_ERRORS` | `env.py:1443-1447` | `configuration.py:733-735`; `workflows/host.py`: a saved Workflow definition fetch (the saved Workflow routes, inner workflows fetched by id, pipeline initialisation) answered with one of these comma-separated statuses is tried again before the file cache and the error mapping apply, for statuses 400 to 599 only, as legacy; `hosted/serverless_auth.py`: a serverless usage check answered with a listed status is tried again, except 401 and 402, which are never retried; `workflows/host.py`: an image upload and an annotation upload to a dataset (`register_image_at_roboflow`, `annotate_image_at_roboflow`) answered with a listed status are tried again as well | empty |
| `TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES` | `env.py:1451-1453` | `configuration.py:736-738`; `workflows/host.py`, `hosted/serverless_auth.py`: tries per request, the first one included; a truncated definition answer is tried again up to this many times regardless of the other two names; a value of 0 or below means one try, where legacy retried without end; the image and annotation uploads count their tries the same way, and an upload answer that is cut short is not tried again | `3` |
| `TRANSIENT_ROBOFLOW_API_ERRORS_RETRY_INTERVAL` | `env.py:1454-1456` | `configuration.py:739-741`; `workflows/host.py`: the definition fetch and the image and annotation uploads wait a random time of up to this many seconds between tries, as legacy; `hosted/serverless_auth.py` waits the full interval | `1` |
| `RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API` | `env.py:1448-1450` | `configuration.py:742-744`; `workflows/host.py`: connection failures and timeouts of the definition fetch and of the image and annotation uploads are tried again; `hosted/serverless_auth.py`: a usage-check transport failure it answers with 503 (any failure but a timeout) is tried again, a timeout answers 504 at once; `inference_models` uses `API_CALLS_MAX_TRIES` / `IDEMPOTENT_API_REQUEST_CODES_TO_RETRY` with different semantics | `False` |

### Read by `build_workflows_configuration` (`inference_server/workflows/host.py`)

| name | legacy | new | default |
|---|---|---|---|
| `PROJECT` | `env.py:42` | `host.py:136`; `configuration.py:237,626` | `roboflow-platform` |
| `ALLOW_POSTGRESQL_WORKFLOWS_SINK_TO_NON_GLOBAL_ADDRESSES` | `env.py:97-99` | `host.py:186-188` | `True` |
| `DATABRICKS_SQL_IMAGE_SOURCE_ENABLED` | `env.py` | `host.py` | `not (GCP_SERVERLESS or LAMBDA)` |
| `ALLOW_DATABRICKS_WORKFLOWS_SOURCE_TO_NON_GLOBAL_ADDRESSES` | `env.py` | `host.py` | `False` |
| `DATABRICKS_SQL_IMAGE_SOURCE_MAX_RUN_BYTES` | `env.py` | `host.py` | `1073741824` |
| `DATABRICKS_SQL_IMAGE_SOURCE_MAX_IMAGE_BYTES` | `env.py` | `host.py` | `33554432` |
| `DATABRICKS_SQL_IMAGE_SOURCE_MAX_IMAGE_PIXELS` | `env.py` | `host.py` | `25000000` |
| `ALLOW_WEBHOOK_WORKFLOWS_SINK_TO_NON_GLOBAL_ADDRESSES` | `env.py:103-105` | `host.py:183-185` | `True` |
| `POSTGRESQL_WORKFLOWS_SINK_BLACKLISTED_ADDRESSES` | `env.py:110-112` | `host.py:208-210` | unset |
| `POSTGRESQL_WORKFLOWS_SINK_WHITELISTED_ADDRESSES` | `env.py:122-124` | `host.py:211-213` | unset |
| `KAFKA_WORKFLOWS_SINKS_ALLOW_USER_PROVIDED_BOOTSTRAP_SERVERS` | `env.py:136-138` | `host.py:214-217` | `True` |
| `KAFKA_WORKFLOWS_SINKS_WHITELISTED_BOOTSTRAP_SERVERS` | `env.py:150-152` | `host.py:218-220` | unset |
| `COSMOS3_ENABLED` | `env.py:385` | `host.py:351` | `True` |
| `QWEN_2_5_ENABLED` | `env.py:389` | `host.py:343` | `True` |
| `QWEN_3_ENABLED` | `env.py:391` | `host.py:344` | `True` |
| `QWEN_3_5_ENABLED` | `env.py:393` | `host.py:345` | `True` |
| `SMOLVLM2_ENABLED` | `env.py:400` | `host.py:346` | `True` |
| `FLORENCE2_ENABLED` | `env.py:406` | `host.py:342` | `True` |
| `GLM_OCR_ENABLED` | `env.py:410` | `host.py:352` | `True` |
| `INFERENCE_DEBUG_OUTPUT_DIR` | `env.py:831` | `host.py:394` | unset |
| `LOCAL_INFERENCE_API_URL` | `env.py:1025` | `host.py:241-243` | `http://127.0.0.1:9001` |
| `HOSTED_DETECT_URL` | `env.py:1026-1033` | `host.py:244-251` | by `PROJECT`, identical matrix |
| `HOSTED_INSTANCE_SEGMENTATION_URL` | `env.py:1034-1041` | `host.py:260-267` | by `PROJECT`, identical matrix |
| `HOSTED_SEMANTIC_SEGMENTATION_URL` | `env.py:1042-1049` | `host.py:268-275` | by `PROJECT`, identical matrix |
| `HOSTED_CLASSIFICATION_URL` | `env.py:1050-1057` | `host.py:252-259` | by `PROJECT`, identical matrix |
| `HOSTED_CORE_MODEL_URL` | `env.py:1058-1065` | `host.py:276-283` | by `PROJECT`, identical matrix |
| `WORKFLOWS_STEP_EXECUTION_MODE` | `env.py:1073-1127` | `host.py:74-107` (same offline / gateway rewrites) | `local` |
| `WORKFLOWS_REMOTE_API_TARGET` | `env.py:1076` | `host.py:77` | `hosted` |
| `WORKFLOWS_REMOTE_API_KEY_TRANSPORT` | `env.py:1085-1100` | `host.py:78-86` | `both` |
| `WORKFLOWS_MAX_INNER_WORKFLOW_DEPTH` | `env.py:1135-1137` | `host.py:160-162` | `4` |
| `WORKFLOWS_MAX_INNER_WORKFLOW_COUNT` | `env.py:1138-1140` | `host.py:163-165` | `32` |
| `WORKFLOWS_INNER_WORKFLOW_REMOTE_TARGET` | `env.py:1141-1144` | `host.py:290-293` | `https://serverless.roboflow.com` |
| `WORKFLOWS_INNER_WORKFLOW_REMOTE_DISPATCH_REQUEST_TIMEOUT` | `env.py:1145-1147` | `host.py:294-297` | `300.0` |
| `WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_BATCH_SIZE` | `env.py:1148-1150` | `host.py:284-286` | `1` |
| `WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS` | `env.py:1151-1153` | `host.py:287-289` | `8` |
| `ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS` | `env.py:1154-1156` | `host.py:166-168` | `True` |
| `WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE` | `env.py:1159-1169` | `host.py:108-122` | `local` |
| `WEBEXEC_JPEG_QUALITY` | `env.py:1174` | `host.py:370` | `95` |
| `WEBEXEC_TRANSPORT` | `env.py:1179` | `host.py:371` | `http` |
| `WEBEXEC_WS_CONNECT_TIMEOUT_SECONDS` | `env.py:1183-1185` | `host.py:372-374` | `30` |
| `WEBEXEC_WS_READ_TIMEOUT_SECONDS` | `env.py:1192-1194` | `host.py:375-377` | `720` |
| `WEBEXEC_WS_FAIL_ON_SESSION_LOSS` | `env.py:1214-1216` | `host.py:381-383` | `False` |
| `WEBEXEC_WS_CONNECTION_POOL_SIZE` | `env.py:1218` | `host.py:378-380` | `1` |
| `WEBEXEC_WS_IDLE_RELEASE_SECONDS` | `env.py:1229-1231` | `host.py:384-386` | `120` |
| `WEBEXEC_MODAL_EXECUTOR_IDLE_TTL_SECONDS` | `env.py:1232-1234` | `host.py:367-369` | `1800` |
| `MODAL_TOKEN_ID` | `env.py:1238,1242` | `host.py:152,355` (same quote stripping) | unset |
| `MODAL_TOKEN_SECRET` | `env.py:1239,1243` | `host.py:153,356-358` | unset |
| `MODAL_WORKSPACE_NAME` | `env.py:1244` | `host.py:359` | `roboflow` |
| `WEBEXEC_MODAL_APP_NAME` | `env.py:1247` | `host.py:366` | `webexec-{PROJECT}` |
| `MODAL_ALLOW_ANONYMOUS_EXECUTION` | `env.py:1251-1253` | `host.py:360-362` | `False` |
| `MODAL_ANONYMOUS_WORKSPACE_NAME` | `env.py:1255-1257` | `host.py:363-365` | `anonymous` |
| `WORKFLOWS_ENFORCE_DENSE_INSTANCE_MASKS` | `env.py:1313-1315` | `host.py:234-236` | `False` |
| `WORKFLOWS_VLM_SEGMENTATION_MAX_POLYGON_VERTICES` | `env.py:1324-1326` | `host.py:322-324` | `500` |
| `ALLOW_WORKFLOW_BLOCKS_ACCESSING_LOCAL_STORAGE` | `env.py:1360-1362` | `host.py:170-172` | `True` |
| `ALLOW_WORKFLOW_BLOCKS_ACCESSING_ENVIRONMENTAL_VARIABLES` | `env.py:1363-1365` | `host.py:173-175` | `True` |
| `WORKFLOW_BLOCKS_WRITE_DIRECTORY` | `env.py:1374` | `host.py:176` | unset |
| `ROBOFLOW_API_REQUEST_TIMEOUT` | `env.py:1457-1459` | `platform_http.py:33-35`: timeout of one request to the platform; `framework/model_stat.py`: also the longest a request waits for one registry lookup of a model, its retries and the stage checks of a pipeline included | `120` |
| `ROBOFLOW_API_PROXY_REQUEST_TIMEOUT` | `env.py:1465-1472` | `platform_http.py:40-44`; `workflows/host.py`: timeout of the platform POSTs whose endpoint is under `apiproxy/` or `api-proxy/` | `ROBOFLOW_API_REQUEST_TIMEOUT` (also when empty) |
| `WORKFLOWS_ASYNC_FUTURE_RESULT_TIMEOUT` | `env.py:1528-1530` | `host.py:157-159` | `60.0` |
| `OPENAI_COMPATIBLE_ALLOWED_BASE_URLS` | `env.py:1724-1729` | `host.py:298-307` | `*` |
| `WORKFLOW_DISABLED_BLOCK_TYPES` | `env.py:1733-1739` | `host.py:177-179` | empty |
| `WORKFLOW_DISABLED_BLOCK_PATTERNS` | `env.py:1742-1750` | `host.py:180-182` | empty |
| `ENABLE_TENSOR_DATA_REPRESENTATION` | `env.py:1787-1790` | `host.py:138-140` | `False`; see note 3 |
| `WORKFLOWS_TENSOR_VISUALISATION_VALIDATE_OWNERS` | `env.py:1821-1823` | `host.py:230-232` | `False` |
| `WORKFLOWS_IMAGE_TENSOR_DEVICE` | `env.py:1825-1848` | `host.py:226-229` | unset (auto) |
| `WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION` | `env.py:1868-1877` | `host.py:141-151` | `rle` |
| `GCP_SERVERLESS` | `env.py:624` | `configuration.py:692`; `host.py:313` passes it to the engine platform configuration, which makes the blocks that refuse hosted serverless runs refuse them; `platform_http.py` (`build_platform_service_headers`) adds `x-enforce-internal-artefacts-urls: true` to the weights downloads of model loads of the default gateway and of the SAM2 and SAM3 video blocks, and to model metadata lookups | `False` |
| `SERVERLESS_IMAGE_EMBEDDINGS_ENDPOINT_ENABLED` | `env.py:628-630` | `configuration.py:695-697`; `legacy/router.py` (`include_legacy_routers`): under `GCP_SERVERLESS`, `True` keeps `POST /infer/embeddings` registered (`/infer/object_detection`, `/infer/instance_segmentation`, `/infer/semantic_segmentation`, `/infer/classification`, `/infer/oriented_object_detection` and `/infer/keypoints_detection` stay off), and its requests record `/infer/embeddings/<model_id>` as their request path for valid model IDs; outside `LAMBDA` it has no effect otherwise | `False` |
| `LOAD_ENTERPRISE_BLOCKS` | `env.py:1411` | `configuration.py:650`; `host.py:426-443` prepends `roboflow_workflows.enterprise_blocks.loader` to `WORKFLOWS_PLUGINS` as legacy does with its own loader path (idempotent, empty entries dropped); `host.py:446-463` fails the import of the host module, naming the `enterprise` extra of `roboflow-workflows`, when the loader cannot be imported (legacy fails at the first blocks load) | `False` |
| `MQTT_WORKFLOWS_BLOCKS_ALLOW_USER_PROVIDED_HOST` | `env.py:167-169` | `configuration.py:651-653`; `host.py:221` | `True` |
| `MQTT_WORKFLOWS_BLOCKS_WHITELISTED_HOSTS` | `env.py:179-181` | `configuration.py:654-663` (comma list, entries trimmed, empties dropped, order kept; set but empty is an empty allowlist); `host.py:222` | unset |

### Read by `inference_model_manager/configuration.py`

| name | legacy | new | default |
|---|---|---|---|
| `OWLV2_IMAGE_CACHE_SIZE` | `env.py:263` | `configuration.py:197` | `10000` |
| `OWLV2_MODEL_CACHE_SIZE` | `env.py:266` | `configuration.py:196` | `100` |
| `OWLV2_CACHE_SEND_TO_CPU` | `env.py:269` | `configuration.py:198` | `True` |
| `MAX_INFERENCE_MODELS_CACHE_SIZE_MB` | `env.py:452-454` | `configuration.py:203-205` | `-1` |
| `INFERENCE_MODELS_CACHE_WATCHDOG_INTERVAL_MINUTES` | `env.py:455-457` | `configuration.py:206-208` | `60` |
| `ENABLE_CUDA_MEMORY_RECLAMATION_WATCHDOG` | `env.py:462-464` | `configuration.py:209-211` | `False` |
| `CUDA_MEMORY_RECLAMATION_WATCHDOG_INTERVAL_SECONDS` | `env.py:465-467` | `configuration.py:212-214` | `300` |
| `SAM_MAX_EMBEDDING_CACHE_SIZE` | `env.py:908` | `configuration.py:178-180` | `10` |
| `SAM2_MAX_EMBEDDING_CACHE_SIZE` | `env.py:910` | `configuration.py:181-183` | `100` |
| `SAM2_MAX_LOGITS_CACHE_SIZE` | `env.py:911` | `configuration.py:184-186` | `1000` |
| `SAM3_MAX_EMBEDDING_CACHE_SIZE` | `env.py:921` | `configuration.py:187-189` | `100` |
| `SAM3_MAX_LOGITS_CACHE_SIZE` | `env.py:925` | `configuration.py:190-192` | `1000` |
| `SAM3_INTERACTIVE_CACHE_SEND_TO_CPU` | `env.py:926-928` | `configuration.py:193-195` | `True` |
| `ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES` | `env.py:424-426` | `configuration.py:73-75`; `pipelines.with_load_defaults` passes it as `from_pretrained(allow_untrusted_packages=...)` unless the caller sets it | `False` |
| `ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES` | `env.py:427-429` | `configuration.py:76-78`; `pipelines.with_load_defaults` passes it as `from_pretrained(allow_direct_local_storage_loading=...)` unless the caller sets it, so a `model_id` naming a local directory is refused by default | `False` |

### Read by `inference_models/configuration.py`

| name | legacy | new | default |
|---|---|---|---|
| `ROBOFLOW_REGION` | `inference/core/utils/regions.py:65` via `env.py:45` | `configuration.py:78` | `us` |
| `LICENSE_SERVER` | `env.py:699-700,703-709` | `configuration.py:94,96,99-105` | unset (deprecated alias of `SECURE_GATEWAY` on both sides) |
| `LOG_LEVEL` | `env.py:732` | `configuration.py:139` | `WARNING` |
| `HF_HUB_CACHE` | `env.py:823` (required) | `configuration.py:114` (required) | none |
| `INFERENCE_HOME` | `env.py:830` (`setdefault` to `MODEL_CACHE_DIR`) | `inference_models/configuration.py:111-113` (falls back to `MODEL_CACHE_DIR`, then `/tmp/cache`); `configuration.py:668`; `builder/model_cache.py` searches it next to `MODEL_CACHE_DIR` | `MODEL_CACHE_DIR` |
| `ONNXRUNTIME_EXECUTION_PROVIDERS` | `env.py:873-876` (bracketed list) | `configuration.py:18-25` (brackets stripped) | same four providers |
| `SAM3_IMAGE_SIZE` | `env.py:919` | `configuration.py:147` | `1008` |
| `RUNNING_ON_JETSON` | `env.py:1287` (fallback spelling) | `configuration.py:106` | unset |
| `RFDETR_ONNX_MAX_RESOLUTION` | `env.py:1521-1524` | `inference_model_manager/configuration.py` (passed as `rf_detr_max_input_resolution` by `pipelines.load_model`; `inference_models` itself applies no cap) | `1600`, `<= 0` disables on both sides |
| `DISABLED_INFERENCE_MODELS_BACKENDS` | `env.py:1762-1785` (validates entries) | `inference_model_manager/configuration.py` (validates entries; ignores `mediapipe` with a warning, as on the legacy server; `pipelines.load_model` passes `disabled_backends=[...]` and forwards it to dependency loads; `pipelines.with_load_defaults` also passes `from_pretrained(backend=...)` with the legacy backend set (`torch`, `torch-script`, `onnx`, `trt`, `hugging-face`, `ultralytics`, `custom`) minus the disabled ones for the top-level automatic package selection of an id that is not a local path, including pipeline stages; dependency models resolve with their own `backend`, an explicit `model_package_id` bypasses the filter and an explicit `backend` from the caller (even `None`) wins; the vLLM proxy is unaffected). `inference_models` parses it into `configuration.DISABLED_INFERENCE_MODELS_BACKENDS` but applies it only when passed as `from_pretrained(disabled_backends=...)` | empty |
| `MODELS_AUTO_NEGOTIATION_OVERRIDES` | `env.py` (typed validation in `inference/core/utils/auto_negotiation_overrides.py`, invalid value stops the server at start); applied by `inference/core/models/auto_model.py`, keys may be model ids or aliases and match a request for the same model in either form; keys for Perception Encoder must use `perception-encoder/...` | `inference_model_manager/configuration.py` (same typed validation); applied by `pipelines.with_load_defaults`, keys are matched exactly against the model id handed to the model manager, with no alias resolution. Legacy routes of `inference_server` hand over the canonical registry id (`registry_id_for`: `yolov8n-640` becomes `coco/3`, `perception_encoder/...` becomes `perception-encoder/...`), so `legacy_env.apply_legacy_env` repeats each entry under that id before the variable is read: a key may be a model id or an alias, as on the legacy server. Two keys of one model with different parameters stop both servers at start. `/v2` routes hand over the id as requested. Precedence on both sides, weakest first: load defaults, this variable, explicit load arguments. An override `backend` is used even if that backend is listed in `DISABLED_INFERENCE_MODELS_BACKENDS`. A `model_package_id` override loads exactly that package; `backend`, `quantization` and `DISABLED_INFERENCE_MODELS_BACKENDS` are not checked against it. Not read by `inference_models` - `backend`, `quantization` and `model_package_id` are passed as `from_pretrained(...)` arguments | empty |
| `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `YOLO_OFFLINE` | written by `env.py:513-515` under `OFFLINE_MODE` | written by `inference_models/_offline.py:140-142` under the same condition | not read by either side |
| `VLLM_PROXY_ENABLED` | `inference/models/vllm_proxy/config.py:24`; `env.py:517-531` | `configuration.py:794-796`; `apply_legacy_env` rewrites a set value to `True` for `true/1/yes/y/on` (trimmed, any case) and `False` otherwise before it is read; with `OFFLINE_MODE` `app.py` raises `RuntimeError` at import | `False` |
| `VLLM_BASE_URL` | `vllm_proxy/config.py:49` | `configuration.py:797` | `http://127.0.0.1:8000` |
| `VLLM_REQUEST_TIMEOUT_S` | `vllm_proxy/config.py:53-55` | `configuration.py:798-800` | `120` |
| `VLLM_MAX_LORA_RANK` | `vllm_proxy/config.py:59` | `configuration.py:801-803` | `64` |
| `VLLM_MAX_REGISTERED_ADAPTERS` | `vllm_proxy/config.py:63-68` | `configuration.py:804-806` | `64` |
| `VLLM_VISION_LORA_NORM_THRESHOLD` | `vllm_proxy/config.py:72-77` | `configuration.py:807-809` | `0.0` |
| `VLLM_DORA_POLICY` | `vllm_proxy/config.py:81` | `configuration.py:810` | `reject` |
| `VLLM_SERVED_BASE_VARIANT` | `vllm_proxy/config.py:85` | `configuration.py:811` | `qwen3_5-0.8b` |
| `VLLM_SERVED_BASE_NAME` | `vllm_proxy/config.py:93` | `configuration.py:812` | the served base variant |
| `VLLM_ADAPTER_KEY_TEMPLATE` | `vllm_proxy/config.py:97` | `configuration.py:813-816` | `base_model.model.model.language_model.layers.{suffix}` |

### Read for the stream API (`inference_server/configuration.py`, mapped by `streams/configuration.py`)

Read under the legacy names and defaults; `streams/configuration.py`
`build_streams_configuration()` copies them onto `StreamsConfiguration`
(`streamvision/stream/configuration.py`) and `install_streams_configuration()`
installs that configuration in the process. `env.py` lines are the legacy
definitions.

| name | legacy | new | default |
|---|---|---|---|
| `ENABLE_STREAM_API` | `env.py:1280`, `http_api.py:1578,3062`, `docker/config/cpu_http.py:28-38` | `configuration.py:536`; `app.py` mounts the `/inference_pipelines/*` routes (`streams/router.py`) ahead of the catch-all and, in the lifespan, starts one stream manager process per uvicorn worker with the `spawn` context (legacy: `spawn` on GPU, default on CPU) and terminates it on shutdown | `False` |
| `STREAM_API_PRELOADED_PROCESSES` | `env.py:1284`, `docker/config/cpu_http.py:35` | `configuration.py:537-539`; passed to the manager as `expected_warmed_up_pipelines` | `0` |
| `STREAM_MANAGER_HOST` | `http_api.py:1583`, `streamvision/stream_manager/manager_app/app.py:89-93` | `configuration.py:540`; carried as `stream_manager_host` instead of being left `None`; `app.py` builds `StreamManagerClient` with it | `127.0.0.1` |
| `STREAM_MANAGER_PORT` | `http_api.py:1584`, `manager_app/app.py:94-98` | `configuration.py:541,545`; carried as `stream_manager_port`; `app.py` builds `StreamManagerClient` with it | `7070` |
| `STREAM_MANAGER_SOCKET_TIMEOUT` | `manager_app/app.py:99-103` | `configuration.py:542,546-548`; carried as `stream_manager_socket_timeout` | `5.0` |
| `STREAM_MANAGER_OPERATIONS_TIMEOUT` | `http_api.py:1579-1581` | `configuration.py:543,549-551`; `None` when unset (no client timeout); `app.py` builds `StreamManagerClient` with it | unset |
| `STREAM_MANAGER_MAX_ACTIVE_PIPELINES` | `env.py:1502-1505` | `configuration.py:552-555`; never below `STREAM_API_PRELOADED_PROCESSES`, as in legacy | `8` |
| `STREAM_MANAGER_MAX_RAM_MB` | `env.py:1485-1490` | `configuration.py:556-558`; absolute value, `None` when unset or unparsable, as in legacy | unset |
| `STREAM_MANAGER_RAM_USAGE_QUEUE_SIZE` | `env.py:1492-1497` | `configuration.py:559-561`; absolute value, `10` when unset or unparsable, as in legacy | `10` |
| `VIDEO_SOURCE_BUFFER_SIZE` | `env.py:1857-1862` | `configuration.py:562-564`; when unset, `8` with `ENABLE_TENSOR_DATA_REPRESENTATION` else `64`, resolved in `streams/configuration.py` against the Workflows tensor flag | `64` (`8` tensor) |
| `VIDEO_SOURCE_ADAPTIVE_BACKPRESSURE` | `env.py:1807-1812` | `configuration.py:565-567`; when unset, equals `ENABLE_TENSOR_DATA_REPRESENTATION`, resolved in `streams/configuration.py` | the tensor flag |
| `VIDEO_SOURCE_ADAPTIVE_MODE_READER_PACE_TOLERANCE` | `env.py:998-1000` | `configuration.py:568-570` | `5.0` |
| `VIDEO_SOURCE_ADAPTIVE_MODE_STREAM_PACE_TOLERANCE` | `env.py:995-997` | `configuration.py:571-573` | `0.1` |
| `VIDEO_SOURCE_MAXIMUM_ADAPTIVE_FRAMES_DROPPED_IN_ROW` | `env.py:1004-1006` | `configuration.py:574-576` | `16` |
| `VIDEO_SOURCE_MINIMUM_ADAPTIVE_MODE_SAMPLES` | `env.py:1001-1003` | `configuration.py:577-579` | `10` |
| `DISABLE_GSTREAMER_VIDEO_SOURCES` | `env.py:1293-1295` | `configuration.py:580-582` | `False` |
| `DISABLE_NATIVE_STDERR_CAPTURE` | `env.py:1304-1306` | `configuration.py:583-585` | `False` |
| `INFERENCE_PIPELINE_RESTART_ATTEMPT_DELAY` | `env.py:991` | `configuration.py:586-588` | `1` |
| `RUNS_ON_JETSON` | `env.py:1286-1288` | `configuration.py:589-592`; `RUNNING_ON_JETSON` is the fallback spelling, as in legacy; also a flag alias, see (b) | `False` |
| `ENABLE_FRAME_DROP_ON_VIDEO_FILE_RATE_LIMITING` | `env.py:1007-1009` | `configuration.py:593-595` | `False` |
| `INFERENCE_PIPELINE_PREDICTIONS_QUEUE_SIZE` | `env.py:988-990` | `configuration.py:596-601`; whether it was set explicitly is carried as `predictions_queue_size_explicit` | `512` |
| `ALLOW_UNSAFE_GSTREAMER_PIPELINES` | `env.py:1281-1283` | `configuration.py:602-604` | `False` |
| `DEBUG_AIORTC_QUEUES` | `env.py:1011` | `configuration.py:605` | `False` |
| `DEBUG_WEBRTC_PROCESSING_LATENCY` | `env.py:1012-1014` | `configuration.py:606-608` | `False` |
| `WEBRTC_REALTIME_PROCESSING` | `env.py:1015` | `configuration.py:609-611` | `True` |

Also carried onto `StreamsConfiguration` from settings the server already
reads: `ENABLE_TENSOR_DATA_REPRESENTATION` (`workflows/host.py`, through
`SERVER_WORKFLOWS_CONFIGURATION.tensor.representation_enabled`),
`ENABLE_WORKFLOWS_PROFILING`, `WORKFLOWS_PROFILER_BUFFER_SIZE`,
`WORKFLOWS_PROFILING_DIRECTORY`, `OFFLINE_MODE`
and, for `ModelConfigDefaults`, `CLASS_AGNOSTIC_NMS` plus the
`DEFAULT_CONFIDENCE` / `DEFAULT_IOU_THRESHOLD` / `DEFAULT_MAX_CANDIDATES` /
`DEFAULT_MAX_DETECTIONS` fallbacks (`configuration.py:396-400`); the
`CONFIDENCE` / `IOU_THRESHOLD` / `MAX_CANDIDATES` / `MAX_DETECTIONS` names
stay the `ModelConfigDefaults` defaults, see the next table.

### Read for the WebRTC worker route (`inference_server/configuration.py`, used by `webrtc_worker/`)

Settings of `POST /initialise_webrtc_worker`, read under the legacy names. The
defaults are the legacy ones, except for `WEBRTC_WORKER_ENABLED`. Workers run only
as functions of a Modal application that is already deployed; the new server never
deploys it.

| name | legacy | new | default |
|---|---|---|---|
| `WEBRTC_WORKER_ENABLED` | `env.py:1537` | `configuration.py:614`; `app.py` mounts the route when it is on and `roboflow-workflows` is installed; the server then does not start without `streamvision`, and starting a worker needs the `modal` package (500 without it); the `streams` extra installs both | legacy `True`; new `False`, with no `LEGACY_DEFAULTS` row, see (c) under "Categories" |
| `WEBRTC_MODAL_TOKEN_ID` | `env.py:1540,1544-1546,1550-1558` | `configuration.py:615-617,621-623` (same quote stripping; dropped in offline mode); without it the route answers 501 | unset |
| `WEBRTC_MODAL_TOKEN_SECRET` | `env.py:1541,1547-1549,1550-1558` | `configuration.py:618-623` (same quote stripping; dropped in offline mode); without it the route answers 501 | unset |
| `WEBRTC_MODAL_APP_NAME` | `env.py:1559-1561` | `configuration.py:624-627`; `webrtc_worker/modal_worker.py`: name of the deployed Modal application; the route answers 503 when it is not deployed | `inference-webrtc-{PROJECT}` |
| `WEBRTC_MODAL_RESPONSE_TIMEOUT` | `env.py:1563` | `configuration.py:628-630`; `webrtc_worker/modal_worker.py`: seconds to wait for the worker's answer once the worker is spawned; then the server tries to cancel the call and the route answers 504 | `60` |
| `WEBRTC_MODAL_FUNCTION_TIME_LIMIT` | `env.py:1567-1569` | `configuration.py:631-633`; `streams/configuration.py` copies it onto `StreamsConfiguration`: `processing_timeout` of a request that does not name one | `3600` |
| `WEBRTC_MODAL_FUNCTION_MAX_TIME_LIMIT` | `env.py:1575-1577` | `configuration.py:634-636`; `webrtc_worker/modal_worker.py`: timeout of a request whose `processing_timeout` is null | `604800` |
| `WEBRTC_MODAL_PRELOAD_HF_IDS` | `env.py:1613` | `configuration.py:637`; `webrtc_worker/modal_worker.py`: handed to the worker when an object detection step of the workflow uses an instant model | unset |
| `WEBRTC_MODAL_PRELOAD_MODELS` | `env.py:1612` | `configuration.py:638`; `webrtc_worker/modal_worker.py`: comma list, handed to the worker when a step of the workflow uses one of the models | unset |
| `WEBRTC_MODAL_USAGE_QUOTA_ENABLED` | `env.py:1638-1640` | `configuration.py:639-641`; read only to refuse it, the feature is not ported: with the route enabled `app.py` raises `RuntimeError` at import when it is on | `False` |
| `WEBRTC_WORKSPACE_STREAM_QUOTA_ENABLED` | `env.py:1657-1659` | `configuration.py:642-644`; read only to refuse it, like `WEBRTC_MODAL_USAGE_QUOTA_ENABLED` | `False` |
| `WEBRTC_MODAL_ENFORCE_REGION` | `env.py:1644-1646` | `configuration.py:645-647`; read only to refuse it, like `WEBRTC_MODAL_USAGE_QUOTA_ENABLED` | `False` |

### Read by `streamvision/stream/configuration.py` (`ModelConfigDefaults`)

| name | legacy | new | default |
|---|---|---|---|
| `CONFIDENCE` | `env.py:308-310` | `configuration.py:30,35` | `0.4` |
| `IOU_THRESHOLD` | `env.py:607-609` | `configuration.py:31,36` | `0.3` |
| `MAX_CANDIDATES` | `env.py:745-747` | `configuration.py:32,37` | `3000` |
| `MAX_DETECTIONS` | `env.py:750-752` | `configuration.py:33,38` | `300` |

### Read by `roboflow_workflows` directly

| name | legacy | new | default |
|---|---|---|---|
| `WORKFLOWS_PLUGINS` | `env.py:1422-1441` (read, then rewritten to prepend `inference.*` plugin modules) | `blocks_loader.py:44,606` | empty; see note 4 |
| `MODAL_WEB_ENDPOINT_URL` | `env.py:1245` | `modal_executor.py:553,1220` | empty |
| `MODAL_WS_ENDPOINT_URL` | `env.py:1246` | `modal_executor.py:1216` | empty |

### Shared by ruling, no new-package reader today

The plan names `TELEMETRY_*` as shared names that stay where they are. The
`TELEMETRY_*` names that `inference_server/configuration.py` reads are listed in
its table above; no new package reads the names below yet, and the spelling is
reserved for the task that adds usage tracking. The WebRTC worker route requests
the plans from `{METRICS_COLLECTOR_BASE_URL}/webrtc_plans` whether or not
`TELEMETRY_WEBRTC_PLANS_ENDPOINT_URL` is set.

| name | legacy | default |
|---|---|---|
| `TELEMETRY_API_PLAN_ENDPOINT_URL` | `usage_tracking/config.py:19` | `{METRICS_COLLECTOR_BASE_URL}/usage/plan` |
| `TELEMETRY_API_PLAN_CACHE_TTL_SECONDS` | `usage_tracking/config.py:20` | `86400` |
| `TELEMETRY_WEBRTC_PLANS_ENDPOINT_URL` | `usage_tracking/config.py:21` | `{METRICS_COLLECTOR_BASE_URL}/webrtc_plans` |

### Notes on (a) rows whose defaults are equal only in the common case

1. `API_BASE_URL` and `BUILDER_ORIGIN`: legacy resolves the default from
   `ROBOFLOW_REGION` and `ROBOFLOW_ENVIRONMENT` / `PROJECT`
   (`inference/core/utils/regions.py:33-54,75-90`), so `PROJECT=roboflow-staging`
   alone yields `https://api.roboflow.one` / `https://app.roboflow.one`, and
   `ROBOFLOW_REGION=eu` yields the `.eu` hosts. `inference_server/configuration.py:170`
   fixes `API_BASE_URL` to `https://api.roboflow.com`; `configuration.py:233-240`
   derives `BUILDER_ORIGIN` from `PROJECT` only (no EU). `inference_models`
   derives `ROBOFLOW_API_HOST` from `ROBOFLOW_REGION` and `ROBOFLOW_ENVIRONMENT`
   (`configuration.py:69-93`) and does not consult `PROJECT`. The
   derived-defaults step of `apply_legacy_env()` reproduces the legacy
   derivation for all three names and fills `ROBOFLOW_API_HOST` from the
   resulting `API_BASE_URL` (see "Derived defaults" above), so a staging or EU
   deployment configured the legacy way
   (`ROBOFLOW_REGION`, `PROJECT`) resolves the same hosts as before.
2. `PRELOAD_API_KEY`: legacy falls back to `API_KEY` (`env.py:1402`, itself
   `ROBOFLOW_API_KEY or API_KEY`). The new server falls back to
   `ROBOFLOW_API_KEY` (`configuration.py:182-184`). With the
   `API_KEY -> ROBOFLOW_API_KEY` alias the fallback chain matches legacy.
3. `ENABLE_TENSOR_DATA_REPRESENTATION`: legacy ANDs the flag with
   `USE_INFERENCE_MODELS` (`env.py:1787-1790`); the new stack is
   `inference_models`-only, so the AND is always true there. Default equal.
4. `WORKFLOWS_PLUGINS`: legacy always prepends
   `inference.roboflow_workflows_plugin.loader` (and, with
   `LOAD_ENTERPRISE_BLOCKS`, `inference.enterprise.workflows.enterprise_blocks.loader`)
   to the operator's list (`env.py:1411-1441`). Those modules live in the legacy
   package and cannot be imported by the new stack; the Roboflow-platform blocks
   they provide are outside this task. With `LOAD_ENTERPRISE_BLOCKS` the new
   server prepends the same blocks under their `roboflow_workflows` module path.

## (d) Legacy-only names

No new package reads these. They never get an alias or a default row. The names
marked "legacy WebRTC Modal worker" configure the Modal application and its
workers when the legacy server deploys them; the new server deploys neither.

| name | legacy | reason |
|---|---|---|
| `ALLOW_NUMPY_INPUT` | `env.py:48` | legacy pickled-numpy input type; the new server has no numpy input |
| `ALLOW_OFFLINE_MODEL_CACHE_AUTH_BYPASS` | `env.py:759-761` | legacy models-cache auth; unread by any new package (hosting summary) |
| `API_DEBUG` | `env.py:219` | legacy debug flag with no consumer in the new stack |
| `ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN` | `env.py:1389-1391` | legacy assume-identity headers; unread (hosting summary) |
| `ATOMIC_CACHE_WRITES_ENABLED` | `env.py:207` | legacy artifact cache internals; `inference_models` has its own cache settings |
| `AWS_ACCESS_KEY_ID` | `env.py:232` | legacy AWS-era setting |
| `AWS_SECRET_ACCESS_KEY` | `env.py:235` | legacy AWS-era setting |
| `CACHE_METADATA_LOCK_TIMEOUT` | `env.py:1508` | legacy model cache lock; `inference_models` uses `INFERENCE_MODELS_FILE_LOCK_ACQUIRE_TIMEOUT` with different semantics |
| `CELERY_LOG_LEVEL` | `env.py:1022` | legacy celery; none in the new stack |
| `CORE_MODEL_BUCKET` | `env.py:960-967` | legacy AWS-era setting |
| `DEDICATED_DEPLOYMENT_ID` | `env.py:1376` | legacy dedicated-deployment auth; the new `auth.py` validates keys against `API_BASE_URL` only; `configuration.py` reads it for the `hostname` and `dedicated_deployment_id` of usage rows |
| `DEDICATED_DEPLOYMENT_WORKSPACE_URL` | `env.py:1264-1266` | legacy dedicated-deployment auth |
| `DEVICE` | `env.py:1262` | steers four legacy HF models only (`inference/models/qwen25vl`, `easy_ocr`, `doctr`, `sam3_3d`); `inference_models` `DEFAULT_DEVICE` (`configuration.py:53-57`) steers every model, so an alias would change models legacy never touched |
| `DEVICE_ID` | `env.py:470` | legacy device management; `configuration.py` reads it for the `device_id` of usage rows |
| `DISABLE_INFERENCE_CACHE` | `env.py:478` | legacy inference-result cache; none in the new stack |
| `DISABLE_PREPROC_AUTO_ORIENT` | `env.py:491` | legacy ORT preprocessing; `inference_models` preprocesses per model |
| `DISABLE_PREPROC_CONTRAST` | `env.py:494` | legacy ORT preprocessing |
| `DISABLE_PREPROC_GRAYSCALE` | `env.py:497` | legacy ORT preprocessing |
| `DISABLE_PREPROC_STATIC_CROP` | `env.py:500` | legacy ORT preprocessing |
| `DISABLE_VERSION_CHECK` | `env.py:544` | legacy GitHub version check; none in the new stack |
| `DISABLE_WORKFLOW_WORKLOAD_ENDPOINTS` | `env.py:1070-1072` | legacy `describe_workload` routes; not in the new server |
| `DISK_CACHE_CLEANUP` | `env.py:1479` | legacy artifact cache internals; `False` also keeps weights on disk across `/model/clear` and hot-cache eviction |
| `ELASTICACHE_ENDPOINT` | `env.py:549-556` | legacy AWS-era setting |
| `ENABLE_BYTE_TRACK` | `env.py:559` | legacy stream-mode setting |
| `ENABLE_HTTPS` | `env.py:585` | legacy uvicorn TLS; the new entrypoints (Task 5.7) own TLS |
| `ENABLE_PROMETHEUS` | `env.py:561` | legacy metrics; unread (hosting summary) |
| `ENFORCE_FPS` | `env.py:572` | legacy stream-mode setting |
| `FIX_BATCH_SIZE` | `env.py:578` | legacy ORT batch padding |
| `GAZE_MAX_BATCH_SIZE` | `env.py:287` | gaze was removed; legacy keeps a 410 stub |
| `GAZE_VERSION_ID` | `env.py:253` | gaze was removed |
| `HOST` | `env.py:581` | legacy bind host; `app.py:358` hardcodes `0.0.0.0`, which is the legacy default |
| `HOT_MODELS_QUEUE_LOCK_ACQUIRE_TIMEOUT` | `env.py:1510-1512` | legacy model manager lock |
| `HUGGINGFACE_TOKEN` | `env.py:1261` | legacy HF token plumbing; no new package reads it |
| `IGNORE_MODEL_DEPENDENCIES_WARNINGS` | `env.py:35-37` | legacy warning filter |
| `INFERENCE_WARNINGS_DISABLED` | `env.py:27-29` | legacy warning filter |
| `INFER_BUCKET` | `env.py:970-977` | legacy AWS-era setting |
| `INTERNAL_WEIGHTS_URL_SUFFIX` | `env.py:203` | legacy weights-proxy suffix; unread (hosting summary) |
| `IP_BROADCAST_ADDR` | `env.py:612` | legacy device-mode setting |
| `IP_BROADCAST_PORT` | `env.py:615` | legacy device-mode setting |
| `JSON_RESPONSE` | `env.py:618` | legacy device-mode setting |
| `LAMBDA` | `env.py:621` | `host.py:284` hardcodes `False`; unread (hosting summary) |
| `LEGACY_MMP_ADAPTER_BUNDLED_BACKEND` | removed | historical adapter transport switch; the adapter was removed |
| `LEGACY_MMP_ADAPTER_ENABLED` | removed | historical adapter switch; the adapter was removed |
| `LEGACY_MMP_ADAPTER_MODE` | removed | historical adapter transport switch; the adapter was removed |
| `MAX_BATCH_SIZE` | `env.py:738-742` | legacy ORT batch chunking / padding (`inference/core/models/roboflow.py:941`, `object_detection_base.py:235-247`); `inference_models` batches per model |
| `MAX_FPS` | `env.py:573` | legacy stream-mode setting |
| `MD5_VERIFICATION_ENABLED` | `env.py:205` | legacy artifact cache internals |
| `MEMORY_CACHE_EXPIRE_INTERVAL` | `env.py:755` | legacy memory cache |
| `METLO_KEY` | `env.py:957` | legacy AWS-era setting |
| `METRICS_INCLUDE_SOURCE_LABELS` | `env.py:567-569` | legacy Prometheus labels |
| `MODELS_CACHE_AUTH_ENABLED` | `env.py:758` | legacy models-cache auth switch; not read; online, the new server checks model access per API key on every request (cached per model, API key and identity headers); in offline mode no registry lookup is made, offline deployments being single-tenant |
| `MODEL_ID` | `env.py:834` | legacy device-mode setting |
| `MODEL_LOCK_ACQUIRE_TIMEOUT` | `env.py:1509` | legacy model manager lock |
| `MODEL_MONITORING_CACHE_BACKEND` | `env.py:484-486` | legacy pingback cache selection |
| `MODEL_VALIDATION_DISABLED` | `env.py:1259` | legacy model validation |
| `NUM_CELERY_WORKERS` | `env.py:1021` | legacy celery |
| `NUM_PARALLEL_TASKS` | `env.py:985` | legacy async model manager |
| `ORT_TENSORRT_CACHE_PATH` | `env.py:951` (written, not read) | legacy ORT TensorRT cache; no new package reads it |
| `OWLV2_COMPILE_MODEL` | `env.py:275` | legacy OWLv2 implementation knob |
| `OWLV2_CPU_IMAGE_CACHE_SIZE` | `env.py:272` | legacy OWLv2 implementation knob |
| `PALIGEMMA_ENABLED` | `env.py:404` | legacy model-route gate; `roboflow_workflows` `ModelsConfiguration` has no such field |
| `PALIGEMMA_VERSION_ID` | `env.py:237` | legacy model-route setting |
| `PROFILE` | `env.py:882` | legacy profiler flag |
| `QWEN_3_8_ENABLED` | `env.py:395` | legacy model-route gate; no `ModelsConfiguration` field |
| `REQUIRED_ONNX_PROVIDERS` | `env.py:893` | legacy ORT provider assertion |
| `ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN` | `env.py:1389-1391` | legacy assume-identity headers; unread (hosting summary) |
| `ROBOFLOW_SERVER_UUID` | `env.py:896` | the new server generates `SERVER_ID` per process (`configuration.py:688`) |
| `SSL_CA_CERTS` | `env.py:604` | legacy uvicorn TLS |
| `SSL_CERTFILE` | `env.py:594` | legacy uvicorn TLS |
| `SSL_KEYFILE` | `env.py:597` | legacy uvicorn TLS |
| `SSL_KEYFILE_PASSWORD` | `env.py:600` | legacy uvicorn TLS |
| `STREAM_ID` | `env.py:938` | legacy device-mode setting |
| `STUB_CACHE_SIZE` | `env.py:986` | legacy stub model cache |
| `TENSORRT_CACHE_PATH` | `env.py:948` | legacy ORT TensorRT cache |
| `USE_INFERENCE_MODELS` | `env.py:421-423` | legacy adapter switch; the new stack is `inference_models`-only |
| `USE_PYTORCH_FOR_PREPROCESSING` | `env.py:473-475` | legacy ORT preprocessing |
| `VERSION_CHECK_MODE` | `env.py:954` | legacy version check |
| `WEBEXEC_INFERENCE_VERSION` | `env.py:1248` | legacy webexec version pin; no `ModalConfiguration` field |
| `WEBRTC_DATA_CHANNEL_ACK_WINDOW` | `env.py:1687-1692` | legacy WebRTC; the new server leaves the `StreamsConfiguration` default |
| `WEBRTC_DATA_CHANNEL_BUFFER_DRAINING_DELAY` | `env.py:1676-1678` | legacy WebRTC |
| `WEBRTC_DATA_CHANNEL_BUFFER_SIZE_LIMIT` | `env.py:1679-1681` | legacy WebRTC |
| `WEBRTC_GZIP_PREVIEW_FRAME_COMPRESSION` | `env.py:1697-1699` | legacy WebRTC |
| `WEBRTC_MJPEG_ALLOW_NON_GLOBAL_ADDRESSES` | `env.py:1017-1019` | legacy WebRTC |
| `WEBRTC_MODAL_FUNCTION_BUFFER_CONTAINERS` | `env.py:1594-1596` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_FUNCTION_ENABLE_MEMORY_SNAPSHOT` | `env.py:1580-1582` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_FUNCTION_GPU` | `env.py:1584` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_FUNCTION_MAX_INPUTS` | `env.py:1586-1588` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_FUNCTION_MIN_CONTAINERS` | `env.py:1591-1593` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_FUNCTION_SCALEDOWN_WINDOW` | `env.py:1598-1600` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_GCP_SECRET_NAME` | `env.py:1610` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_IMAGE_NAME` | `env.py:1601-1603` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_IMAGE_TAG` | `env.py:1604` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_MIN_CPU_CORES` | `env.py:1615` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_MIN_RAM_MB` | `env.py:1619` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_MODELS_PRELOAD_API_KEY` | `env.py:1611` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_PUBLIC_STUN_SERVERS` | `env.py:1622-1637` | legacy WebRTC; the new server leaves the `StreamsConfiguration` default |
| `WEBRTC_MODAL_REQUIRED_REGION` | `env.py:1647` | region forced by `WEBRTC_MODAL_ENFORCE_REGION`, which the new server refuses |
| `WEBRTC_MODAL_ROBOFLOW_INTERNAL_SERVICE_NAME` | `env.py:1605-1607` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_ROUTING_REGION` | `env.py:1650` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_RTSP_PLACEHOLDER` | `env.py:1608` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_RTSP_PLACEHOLDER_URL` | `env.py:1609` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_SHUTDOWN_RESERVE` | `env.py:1579` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_VOLUME_NAME` | `env.py:1648` | legacy WebRTC Modal worker |
| `WEBRTC_MODAL_WATCHDOG_TIMEMOUT` | `env.py:1565` | legacy WebRTC Modal worker |
| `WEBRTC_PREVIEW_FRAME_JPEG_QUALITY` | `env.py:1703-1705` | legacy WebRTC |
| `WEBRTC_SESSION_HEARTBEAT_INTERVAL_SECONDS` | `env.py:1672-1674` | legacy WebRTC |
| `WEBRTC_SESSION_HEARTBEAT_URL` | `env.py:1667-1670` | legacy WebRTC |
| `WEBRTC_WORKSPACE_STREAM_QUOTA` | `env.py:1660` | legacy WebRTC |
| `WEBRTC_WORKSPACE_STREAM_TTL_SECONDS` | `env.py:1662-1664` | legacy WebRTC |
| `WORKFLOWS_REMOTE_EXECUTION_TIME_FORWARDING` | `env.py:673-675` | not present in `roboflow_workflows` |
| `WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT` | `env.py:1267-1271` | legacy dedicated-deployment auth |

## New-stack-only names that change behaviour relative to legacy

Not part of the legacy name set, so outside the four categories, but recorded
because legacy parity depends on them and they are infra-env decisions:

| name | new default | legacy behaviour | note |
|---|---|---|---|
| `INFERENCE_MAX_IMAGES_PER_REQUEST` | `32` (`configuration.py:128-130`) | no per-request image-count cap | `0` disables the cap (`image_limits.py:20-21`) |
| `INFERENCE_INFER_TIMEOUT_S` | `30.0` (`configuration.py:109-116`) | plain legacy server: no per-inference timeout; adapter: 300 s | `0` is not "unbounded" (`gateway.py:884`); set a large value if parity is wanted; the `LEGACY_MMP_INFER_TIMEOUT_S` alias covers adapter deployments |
| `INFERENCE_LEGACY_LOAD_TIMEOUT_S` | `300.0` (`configuration.py:367-369`) | plain legacy server: blocks until loaded; adapter: 600 s | the `LEGACY_MMP_LOAD_WAIT_S` alias covers adapter deployments |
| `INFERENCE_MAX_BODY_BYTES` | 100 MiB (`configuration.py:121-123`) | no body cap | |
| `ENABLE_CONTROL_PLANE_ROUTES` | `False` (`configuration.py:178-180`) | legacy control-plane routes always registered (gated by `LEGACY_CONTROL_PLANE_ROUTES_ENABLED` on the legacy paths only) | |
