import os
import platform
import uuid
import warnings
from typing import Optional

from dotenv import load_dotenv

from inference.core.utils.environment import safe_split_value, str2bool
from inference.core.utils.regions import (
    get_roboflow_region,
    resolve_roboflow_service_url,
)
from inference.core.utils.secure_gateway import normalize_secure_gateway_configuration
from inference.core.warnings import (
    InferenceConfigurationWarning,
    InferenceDeprecationWarning,
    InferenceModelsStackMissing,
    ModelDependencyMissing,
)

load_dotenv(os.getcwd() + "/.env")

# Install warning filters before any module-level ``warnings.warn`` calls below,
# so these flags also suppress warnings emitted during this module's own import
# (e.g. the gaze deprecation stub warning), not just warnings raised afterwards.
INFERENCE_WARNINGS_DISABLED = str2bool(
    os.getenv("INFERENCE_WARNINGS_DISABLED", "False")
)
if INFERENCE_WARNINGS_DISABLED:
    warnings.simplefilter("ignore", InferenceDeprecationWarning)
    warnings.simplefilter("ignore", InferenceModelsStackMissing)
    warnings.simplefilter("ignore", InferenceConfigurationWarning)

IGNORE_MODEL_DEPENDENCIES_WARNINGS = str2bool(
    os.getenv("IGNORE_MODEL_DEPENDENCIES_WARNINGS", "False")
)
if IGNORE_MODEL_DEPENDENCIES_WARNINGS:
    warnings.simplefilter("ignore", ModelDependencyMissing)

# The project name, default is "roboflow-platform"
PROJECT = os.getenv("PROJECT", "roboflow-platform")

# Selected Roboflow region ("us" or "eu"), default is "us"
ROBOFLOW_REGION = get_roboflow_region()

# Allow numpy input, default is False
ALLOW_NUMPY_INPUT = str2bool(os.getenv("ALLOW_NUMPY_INPUT", False))
ALLOW_URL_INPUT = str2bool(os.getenv("ALLOW_URL_INPUT", True))
ALLOW_NON_HTTPS_URL_INPUT = str2bool(os.getenv("ALLOW_NON_HTTPS_URL_INPUT", False))
ALLOW_URL_INPUT_WITHOUT_FQDN = str2bool(
    os.getenv("ALLOW_URL_INPUT_WITHOUT_FQDN", False)
)
WHITELISTED_DESTINATIONS_FOR_URL_INPUT = os.getenv(
    "WHITELISTED_DESTINATIONS_FOR_URL_INPUT"
)
if WHITELISTED_DESTINATIONS_FOR_URL_INPUT is not None:
    WHITELISTED_DESTINATIONS_FOR_URL_INPUT = set(
        WHITELISTED_DESTINATIONS_FOR_URL_INPUT.split(",")
    )
BLACKLISTED_DESTINATIONS_FOR_URL_INPUT = os.getenv(
    "BLACKLISTED_DESTINATIONS_FOR_URL_INPUT"
)
if BLACKLISTED_DESTINATIONS_FOR_URL_INPUT is not None:
    BLACKLISTED_DESTINATIONS_FOR_URL_INPUT = set(
        BLACKLISTED_DESTINATIONS_FOR_URL_INPUT.split(",")
    )

# SSRF hardening for URL image input (GHSA-hjmm-hr52-vrp2).
# When enabled, redirects are followed one hop at a time and every hop URL is
# re-validated (scheme / FQDN / allow-list / block-list) instead of being
# followed blindly by `requests`. Default is currently False to preserve the
# legacy behaviour; the default is scheduled to flip to True in Q4 2026.
VALIDATE_IMAGE_URL_REDIRECTS = str2bool(
    os.getenv("VALIDATE_IMAGE_URL_REDIRECTS", False)
)
# Hard cap on the number of redirect hops allowed when fetching a URL image.
# Enforced regardless of VALIDATE_IMAGE_URL_REDIRECTS. 30 mirrors the historical
# `requests` default.
MAX_IMAGE_URL_REDIRECTS = int(os.getenv("MAX_IMAGE_URL_REDIRECTS", 30))
# When False, a URL image whose hostname resolves to a non-global address
# (loopback, private, link-local/metadata, CGNAT, ULA, ...) is rejected and the
# connection is pinned to the validated IP. Default is currently True to preserve
# the legacy behaviour; the default is scheduled to flip to False in Q4 2026.
ALLOW_URL_TO_NON_GLOBAL_ADDRESSES = str2bool(
    os.getenv("ALLOW_URL_TO_NON_GLOBAL_ADDRESSES", True)
)

# Connection boundary for the PostgreSQL Workflow sink, which opens an outbound
# connection to a host taken from the workflow definition. When False, a host
# that resolves to a non-global address (loopback, private/RFC1918,
# link-local/metadata 169.254.169.254, CGNAT, ULA, ...) is rejected and the
# connection is pinned to the validated IP so a second DNS resolution cannot
# rebind it; Unix-socket paths and multi-host lists are rejected too. Default is
# True (permissive: any destination) to preserve behaviour. The hosted platform
# sets this to False so tenant workflows cannot reach internal services.
ALLOW_POSTGRESQL_WORKFLOWS_SINK_TO_NON_GLOBAL_ADDRESSES = str2bool(
    os.getenv("ALLOW_POSTGRESQL_WORKFLOWS_SINK_TO_NON_GLOBAL_ADDRESSES", True)
)
# Self-hosted compatibility flag for the Webhook Workflow sink. Defaults to
# permissive to preserve existing private/LAN webhooks. Hosted deployments set
# this to False so tenant workflows can only reach publicly-routable addresses.
ALLOW_WEBHOOK_WORKFLOWS_SINK_TO_NON_GLOBAL_ADDRESSES = str2bool(
    os.getenv("ALLOW_WEBHOOK_WORKFLOWS_SINK_TO_NON_GLOBAL_ADDRESSES", True)
)
# Optional comma-separated denylist of destinations the PostgreSQL Workflow sink
# may never connect to (IP literals or hostnames). Enforced regardless of the
# non-global setting above: the raw host and every resolved IP are checked
# against it. Default None (empty denylist).
POSTGRESQL_WORKFLOWS_SINK_BLACKLISTED_ADDRESSES = os.getenv(
    "POSTGRESQL_WORKFLOWS_SINK_BLACKLISTED_ADDRESSES"
)
if POSTGRESQL_WORKFLOWS_SINK_BLACKLISTED_ADDRESSES is not None:
    POSTGRESQL_WORKFLOWS_SINK_BLACKLISTED_ADDRESSES = set(
        POSTGRESQL_WORKFLOWS_SINK_BLACKLISTED_ADDRESSES.split(",")
    )
# Optional comma-separated allowlist of destinations the PostgreSQL Workflow sink
# may connect to (IP literals or hostnames). When set, ONLY these are permitted:
# a destination is allowed if the raw host matches or every resolved IP matches;
# anything else is rejected. Enforced regardless of the non-global setting above.
# Default None (no allowlist, i.e. any destination subject to the other checks).
POSTGRESQL_WORKFLOWS_SINK_WHITELISTED_ADDRESSES = os.getenv(
    "POSTGRESQL_WORKFLOWS_SINK_WHITELISTED_ADDRESSES"
)
if POSTGRESQL_WORKFLOWS_SINK_WHITELISTED_ADDRESSES is not None:
    POSTGRESQL_WORKFLOWS_SINK_WHITELISTED_ADDRESSES = set(
        POSTGRESQL_WORKFLOWS_SINK_WHITELISTED_ADDRESSES.split(",")
    )
# Operator policy for the Kafka Consumer / Kafka Producer Workflow blocks, which
# open an outbound connection to `bootstrap_servers` taken from the workflow
# definition or its inputs. When True (default, preserves behaviour) that value
# is honoured, subject to the allowlist below. When False the workflow-provided
# value is ignored and the blocks connect to the operator-provided servers from
# KAFKA_WORKFLOWS_SINKS_WHITELISTED_BOOTSTRAP_SERVERS instead; with no servers
# configured there, the Kafka blocks are disabled (every run reports an error).
KAFKA_WORKFLOWS_SINKS_ALLOW_USER_PROVIDED_BOOTSTRAP_SERVERS = str2bool(
    os.getenv("KAFKA_WORKFLOWS_SINKS_ALLOW_USER_PROVIDED_BOOTSTRAP_SERVERS", True)
)
# Optional comma-separated list of `host:port` Kafka bootstrap servers the Kafka
# Workflow blocks may connect to. When set and user-provided servers are allowed,
# EVERY entry of the workflow's `bootstrap_servers` must be on this list or the
# run reports an error. When user-provided servers are not allowed, this list is
# what the blocks connect to. Entries are compared as `host:port` after trimming
# whitespace and lowercasing the host; an entry without a port means port 9092;
# there is no DNS resolution. Empty entries are ignored. A variable that is set
# but holds no entries is an empty allowlist: nothing is permitted. Default None
# (no allowlist). Limitation: a Kafka client follows broker-advertised addresses
# after bootstrap, so this list governs the bootstrap connection only, not the
# brokers the client talks to afterwards.
KAFKA_WORKFLOWS_SINKS_WHITELISTED_BOOTSTRAP_SERVERS = os.getenv(
    "KAFKA_WORKFLOWS_SINKS_WHITELISTED_BOOTSTRAP_SERVERS"
)
if KAFKA_WORKFLOWS_SINKS_WHITELISTED_BOOTSTRAP_SERVERS is not None:
    # a list, not a set: the operator's order is what the client is given
    KAFKA_WORKFLOWS_SINKS_WHITELISTED_BOOTSTRAP_SERVERS = [
        entry.strip()
        for entry in KAFKA_WORKFLOWS_SINKS_WHITELISTED_BOOTSTRAP_SERVERS.split(",")
        if entry.strip()
    ]
# Operator policy for the MQTT Reader / MQTT Writer Workflow blocks, which open
# an outbound connection to the `host`/`port` taken from the workflow definition
# or its inputs. When True (default, preserves behaviour) that value is
# honoured, subject to the allowlist below. When False the workflow-provided
# value is ignored and the blocks connect to the first entry of
# MQTT_WORKFLOWS_BLOCKS_WHITELISTED_HOSTS instead; with no entry configured
# there, the MQTT blocks are disabled (every run reports an error).
MQTT_WORKFLOWS_BLOCKS_ALLOW_USER_PROVIDED_HOST = str2bool(
    os.getenv("MQTT_WORKFLOWS_BLOCKS_ALLOW_USER_PROVIDED_HOST", True)
)
# Optional comma-separated list of `host[:port]` MQTT brokers the MQTT Workflow
# blocks may connect to. When set and a user-provided host is allowed, the
# workflow's `host:port` must match an entry or the run reports an error; an
# entry without a port matches that host on any port. When a user-provided host
# is not allowed, the first entry is what the blocks connect to (port 1883 when
# the entry has none). Hosts are compared after trimming whitespace, lowercasing
# and stripping IPv6 brackets; there is no DNS resolution. Empty entries are
# ignored. A variable that is set but holds no entries is an empty allowlist:
# nothing is permitted. Default None (no allowlist).
MQTT_WORKFLOWS_BLOCKS_WHITELISTED_HOSTS = os.getenv(
    "MQTT_WORKFLOWS_BLOCKS_WHITELISTED_HOSTS"
)
if MQTT_WORKFLOWS_BLOCKS_WHITELISTED_HOSTS is not None:
    # a list, not a set: the first entry is the operator's broker
    MQTT_WORKFLOWS_BLOCKS_WHITELISTED_HOSTS = [
        entry.strip()
        for entry in MQTT_WORKFLOWS_BLOCKS_WHITELISTED_HOSTS.split(",")
        if entry.strip()
    ]

# List of allowed origins
ALLOW_ORIGINS = os.getenv("ALLOW_ORIGINS", "*")
ALLOW_ORIGINS = ALLOW_ORIGINS.split(",")

# Base URL for the API
API_BASE_URL = os.getenv(
    "API_BASE_URL",
    resolve_roboflow_service_url("api", region=ROBOFLOW_REGION, project=PROJECT),
)
API_PROXY_BASE_URL = os.getenv("API_PROXY_BASE_URL", API_BASE_URL)

# Suffix path to be appended to API_BASE_URL for endpoints that serve model weights.
# This is only expected to be used in Roboflow internal hosting environments.
INTERNAL_WEIGHTS_URL_SUFFIX = os.getenv("INTERNAL_WEIGHTS_URL_SUFFIX", "")

MD5_VERIFICATION_ENABLED = str2bool(os.getenv("MD5_VERIFICATION_ENABLED", False))

ATOMIC_CACHE_WRITES_ENABLED = str2bool(os.getenv("ATOMIC_CACHE_WRITES_ENABLED", False))

# Base URL for metrics collector
METRICS_COLLECTOR_BASE_URL = os.getenv(
    "METRICS_COLLECTOR_BASE_URL",
    API_BASE_URL,
)

# extra headers expected to be serialised json
ROBOFLOW_API_EXTRA_HEADERS = os.getenv("ROBOFLOW_API_EXTRA_HEADERS")

# Debug flag for the API, default is False
API_DEBUG = os.getenv("API_DEBUG", False)

# API key, default is None
API_KEY_ENV_NAMES = ["ROBOFLOW_API_KEY", "API_KEY"]
API_KEY = os.getenv(API_KEY_ENV_NAMES[0], None) or os.getenv(API_KEY_ENV_NAMES[1], None)

# Allow reading the API key from the `Authorization: Bearer <api_key>` request
# header. The header is a last-resort channel: an explicit `api_key` query
# parameter or JSON-body field always takes precedence, so disabling this flag
# only removes the header fallback. Default is True.
ALLOW_API_KEY_FROM_HEADERS = str2bool(os.getenv("ALLOW_API_KEY_FROM_HEADERS", True))

# AWS access key ID, default is None
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", None)

# AWS secret access key, default is None
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", None)

PALIGEMMA_VERSION_ID = os.getenv("PALIGEMMA_VERSION_ID", "paligemma-3b-mix-224")
# CLIP version ID, default is "ViT-B-16"
CLIP_VERSION_ID = os.getenv("CLIP_VERSION_ID", "ViT-B-16")

# CLIP model ID
CLIP_MODEL_ID = f"clip/{CLIP_VERSION_ID}"

# Perception Encoder version ID, default is "PE-Core-L14-336"
PERCEPTION_ENCODER_VERSION_ID = os.getenv(
    "PERCEPTION_ENCODER_VERSION_ID", "PE-Core-L14-336"
)

# Perception Encoder model ID
PERCEPTION_ENCODER_MODEL_ID = f"perception_encoder/{PERCEPTION_ENCODER_VERSION_ID}"

# Gaze version ID, default is "L2CS"
GAZE_VERSION_ID = os.getenv("GAZE_VERSION_ID", "L2CS")

# Gaze model ID
GAZE_MODEL_ID = f"gaze/{GAZE_VERSION_ID}"

# OWLv2 version ID, default is "owlv2-large-patch14-ensemble"
OWLV2_MAX_TEXT_PROMPTS = int(os.getenv("OWLV2_MAX_TEXT_PROMPTS", 200))
OWLV2_VERSION_ID = os.getenv("OWLV2_VERSION_ID", "owlv2-large-patch14-ensemble")

# OWLv2 image cache size, default is 10000 since each image has max <MAX_DETECTIONS> boxes at ~4kb each
OWLV2_IMAGE_CACHE_SIZE = int(os.getenv("OWLV2_IMAGE_CACHE_SIZE", 10000))

# OWLv2 model cache size, default is 100 as memory is num_prompts * ~4kb and num_prompts is rarely above 1000 (but could be much higher)
OWLV2_MODEL_CACHE_SIZE = int(os.getenv("OWLV2_MODEL_CACHE_SIZE", 100))

# OWLv2 cache device placement, default sends cached embeddings to CPU to reduce GPU memory pressure
OWLV2_CACHE_SEND_TO_CPU = str2bool(os.getenv("OWLV2_CACHE_SEND_TO_CPU", True))

# OWLv2 CPU image cache size, default is 1000
OWLV2_CPU_IMAGE_CACHE_SIZE = int(os.getenv("OWLV2_CPU_IMAGE_CACHE_SIZE", 1000))

# OWLv2 compile model, default is True
OWLV2_COMPILE_MODEL = str2bool(os.getenv("OWLV2_COMPILE_MODEL", True))

# Preload comma separated list of Huggingface IDs for OWLv2 models
# NOTE: this will result in ALL inference processes to preload the models
#       (e.g. InferencePipelineManager, InferencePipeline, etc.)
#       Ensure NUM_WORKERS environmental variable is set to 1
#       and also ENABLE_STREAM_API environmental variable is set to False
PRELOAD_HF_IDS = os.getenv("PRELOAD_HF_IDS")
if PRELOAD_HF_IDS:
    PRELOAD_HF_IDS = [m.strip() for m in PRELOAD_HF_IDS.split(",")]

# Maximum batch size for GAZE, default is 8
GAZE_MAX_BATCH_SIZE = int(os.getenv("GAZE_MAX_BATCH_SIZE", 8))

# If true, this will store a non-verbose version of the inference request and repsonse in the cache
TINY_CACHE = str2bool(os.getenv("TINY_CACHE", True))

# Maximum batch size for CLIP, default is 8
CLIP_MAX_BATCH_SIZE = int(os.getenv("CLIP_MAX_BATCH_SIZE", 8))

# Max images in one POST /infer/embeddings request on GCP Serverless, 0 for no limit.
SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE = int(
    os.getenv("SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE", 0)
)

# Class agnostic NMS flag, default is False
CLASS_AGNOSTIC_NMS_ENV = "CLASS_AGNOSTIC_NMS"
DEFAULT_CLASS_AGNOSTIC_NMS = False
CLASS_AGNOSTIC_NMS = str2bool(
    os.getenv(CLASS_AGNOSTIC_NMS_ENV, DEFAULT_CLASS_AGNOSTIC_NMS)
)

# Confidence threshold, default is 40%
CONFIDENCE_ENV = "CONFIDENCE"
DEFAULT_CONFIDENCE = 0.4
CONFIDENCE = float(os.getenv(CONFIDENCE_ENV, DEFAULT_CONFIDENCE))

# Flag to enable core models, default is True
CORE_MODELS_ENABLED = str2bool(os.getenv("CORE_MODELS_ENABLED", True))

# Flag to enable CLIP core model, default is True
CORE_MODEL_CLIP_ENABLED = str2bool(os.getenv("CORE_MODEL_CLIP_ENABLED", True))

# Flag to enable PE core model, default is True
CORE_MODEL_PE_ENABLED = str2bool(os.getenv("CORE_MODEL_PE_ENABLED", True))

# Flag to enable pretrained image embedding models (DINOv2, DINOv3, SigLIP2) on
# /infer/embeddings. They require USE_INFERENCE_MODELS. Default is True
CORE_MODEL_PRETRAINED_IMAGE_EMBEDDINGS_ENABLED = str2bool(
    os.getenv("CORE_MODEL_PRETRAINED_IMAGE_EMBEDDINGS_ENABLED", True)
)

# Flag to enable SAM core model, default is True
CORE_MODEL_SAM_ENABLED = str2bool(os.getenv("CORE_MODEL_SAM_ENABLED", True))
CORE_MODEL_SAM2_ENABLED = str2bool(os.getenv("CORE_MODEL_SAM2_ENABLED", True))
CORE_MODEL_SAM3_ENABLED = str2bool(os.getenv("CORE_MODEL_SAM3_ENABLED", True))

CORE_MODEL_OWLV2_ENABLED = str2bool(os.getenv("CORE_MODEL_OWLV2_ENABLED", False))

# Maximum prompt batch size for SAM3 PCS requests
SAM3_MAX_PROMPT_BATCH_SIZE = int(os.getenv("SAM3_MAX_PROMPT_BATCH_SIZE", 16))
SAM3_EXEC_MODE = os.getenv("SAM3_EXEC_MODE", "local")
SAM3_EXEC_MODE = SAM3_EXEC_MODE.lower()
if SAM3_EXEC_MODE not in ["local", "remote"]:
    raise ValueError(
        f"Invalid SAM3 execution mode in ENVIRONMENT var SAM3_EXEC_MODE (local or remote): {SAM3_EXEC_MODE}"
    )
# Whether fine-tuned SAM3 models (non-sam3/ prefix) are allowed.
# Defaults to False when SAM3_EXEC_MODE=remote (backward compat with existing proxy deployments),
# True otherwise (self-hosted users can use fine-tuned models).
_sam3_fine_tuned_default = "False" if SAM3_EXEC_MODE == "remote" else "True"
SAM3_FINE_TUNED_MODELS_ENABLED = str2bool(
    os.getenv("SAM3_FINE_TUNED_MODELS_ENABLED", _sam3_fine_tuned_default)
)

# DEPRECATED: Gaze detection has been removed along with the MediaPipe
# dependency. When True (default), the legacy POST /gaze/gaze_detection
# route stays registered as a 410-Gone deprecation stub. The stub — and
# this flag — will be removed end of Q2 2026. Set CORE_MODEL_GAZE_ENABLED=False
# to disable the stub now.
CORE_MODEL_GAZE_ENABLED = str2bool(os.getenv("CORE_MODEL_GAZE_ENABLED", True))
if CORE_MODEL_GAZE_ENABLED:
    warnings.warn(
        "CORE_MODEL_GAZE_ENABLED is True: POST /gaze/gaze_detection is registered "
        "as a deprecation stub returning HTTP 410 Gone. The stub and this flag "
        "will be removed end of Q2 2026. Set CORE_MODEL_GAZE_ENABLED=False to "
        "disable it now.",
        category=InferenceDeprecationWarning,
        stacklevel=1,
    )

# Flag to enable DocTR core model, default is True
CORE_MODEL_DOCTR_ENABLED = str2bool(os.getenv("CORE_MODEL_DOCTR_ENABLED", True))

# Flag to enable EasyOCR core model, default is True
CORE_MODEL_EASYOCR_ENABLED = str2bool(os.getenv("CORE_MODEL_EASYOCR_ENABLED", True))

# Flag to enable TrOCR core model, default is True
CORE_MODEL_TROCR_ENABLED = str2bool(os.getenv("CORE_MODEL_TROCR_ENABLED", True))

# Flag to enable PP-OCR core model, default is True
CORE_MODEL_PPOCR_ENABLED = str2bool(os.getenv("CORE_MODEL_PPOCR_ENABLED", True))

# Flag to enable GROUNDINGDINO core model, default is True
CORE_MODEL_GROUNDINGDINO_ENABLED = str2bool(
    os.getenv("CORE_MODEL_GROUNDINGDINO_ENABLED", True)
)

LMM_ENABLED = str2bool(os.getenv("LMM_ENABLED", False))

COSMOS3_ENABLED = str2bool(os.getenv("COSMOS3_ENABLED", True))

VJEPA2_1_ENABLED = str2bool(os.getenv("VJEPA2_1_ENABLED", True))

QWEN_2_5_ENABLED = str2bool(os.getenv("QWEN_2_5_ENABLED", True))

QWEN_3_ENABLED = str2bool(os.getenv("QWEN_3_ENABLED", True))

QWEN_3_5_ENABLED = str2bool(os.getenv("QWEN_3_5_ENABLED", True))

QWEN_3_8_ENABLED = str2bool(os.getenv("QWEN_3_8_ENABLED", True))

DEPTH_ESTIMATION_ENABLED = str2bool(os.getenv("DEPTH_ESTIMATION_ENABLED", True))
ACTION_RECOGNITION_ENABLED = str2bool(os.getenv("ACTION_RECOGNITION_ENABLED", True))

SMOLVLM2_ENABLED = str2bool(os.getenv("SMOLVLM2_ENABLED", True))

MOONDREAM2_ENABLED = str2bool(os.getenv("MOONDREAM2_ENABLED", True))

PALIGEMMA_ENABLED = str2bool(os.getenv("PALIGEMMA_ENABLED", True))

FLORENCE2_ENABLED = str2bool(os.getenv("FLORENCE2_ENABLED", True))

SAM3_3D_OBJECTS_ENABLED = str2bool(os.getenv("SAM3_3D_OBJECTS_ENABLED", False))

GLM_OCR_ENABLED = str2bool(os.getenv("GLM_OCR_ENABLED", True))

# Flag to enable YOLO-World core model, default is True
CORE_MODEL_YOLO_WORLD_ENABLED = str2bool(
    os.getenv("CORE_MODEL_YOLO_WORLD_ENABLED", True)
)

# Enable experimental RFDETR backend (inference_models) rollout, default is True
_PLATFORM_SPECIFIC_USE_INFERENCE_MODELS_DEFAULT = (
    "False" if platform.system() == "Windows" else "True"
)
USE_INFERENCE_MODELS = str2bool(
    os.getenv("USE_INFERENCE_MODELS", _PLATFORM_SPECIFIC_USE_INFERENCE_MODELS_DEFAULT)
)
ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES = str2bool(
    os.getenv("ALLOW_INFERENCE_MODELS_UNTRUSTED_PACKAGES", "False")
)
ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES = str2bool(
    os.getenv("ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES", "False")
)
# Largest clip this deployment will pull from a URL. -1 removes the cap.
MAX_VIDEO_DOWNLOAD_SIZE_MB = int(os.getenv("MAX_VIDEO_DOWNLOAD_SIZE_MB", "512"))
# Seconds to wait for the connection, and then for each chunk, when a clip is
# pulled from a URL. The body streams to disk in chunks, so this bounds each
# wait rather than the whole download, which the size cap bounds. -1 removes it.
VIDEO_DOWNLOAD_TIMEOUT_SECONDS = float(
    os.getenv("VIDEO_DOWNLOAD_TIMEOUT_SECONDS", "60")
)
# Longest clip one action recognition request will classify. Every window of
# a clip is a model call, so this bounds the time one request can hold the
# server, which the size cap alone does not. -1 removes the limit.
MAX_VIDEO_DURATION_SECONDS = float(os.getenv("MAX_VIDEO_DURATION_SECONDS", "600"))
ACTION_RECOGNITION_PROCESSING_TIMEOUT_SECONDS = float(
    os.getenv("ACTION_RECOGNITION_PROCESSING_TIMEOUT_SECONDS", "600")
)
MAX_ACTION_RECOGNITION_CANDIDATES = int(
    os.getenv("MAX_ACTION_RECOGNITION_CANDIDATES", "250000")
)
MAX_ACTION_RECOGNITION_RESPONSE_BYTES = int(
    os.getenv("MAX_ACTION_RECOGNITION_RESPONSE_BYTES", str(64 * 1024 * 1024))
)

MAX_INFERENCE_MODELS_CACHE_SIZE_MB = int(
    os.getenv("MAX_INFERENCE_MODELS_CACHE_SIZE_MB", "-1")
)
INFERENCE_MODELS_CACHE_WATCHDOG_INTERVAL_MINUTES = int(
    os.getenv("INFERENCE_MODELS_CACHE_WATCHDOG_INTERVAL_MINUTES", "60")
)

# Periodically returns cached-but-unused CUDA memory to the driver
# (torch.cuda.empty_cache) from a daemon thread, to bound the PyTorch caching
# allocator high-water mark on long-running servers. Disabled by default.
ENABLE_CUDA_MEMORY_RECLAMATION_WATCHDOG = str2bool(
    os.getenv("ENABLE_CUDA_MEMORY_RECLAMATION_WATCHDOG", "False")
)
CUDA_MEMORY_RECLAMATION_WATCHDOG_INTERVAL_SECONDS = float(
    os.getenv("CUDA_MEMORY_RECLAMATION_WATCHDOG_INTERVAL_SECONDS", "300")
)

# ID of host device, default is None
DEVICE_ID = os.getenv("DEVICE_ID", None)

# Whether or not to use PyTorch for preprocessing, default is False
USE_PYTORCH_FOR_PREPROCESSING = str2bool(
    os.getenv("USE_PYTORCH_FOR_PREPROCESSING", False)
)

# Flag to disable inference cache, default is False
DISABLE_INFERENCE_CACHE = str2bool(os.getenv("DISABLE_INFERENCE_CACHE", False))

# Cache backend used by inference model-monitoring pingback data.
# "default" follows the normal cache selection (Redis when configured,
# otherwise MemoryCache). "memory" forces process-local buffering to keep
# Redis off the inference hot path.
MODEL_MONITORING_CACHE_BACKEND = os.getenv(
    "MODEL_MONITORING_CACHE_BACKEND", "default"
).lower()
if MODEL_MONITORING_CACHE_BACKEND not in {"default", "memory"}:
    raise ValueError("MODEL_MONITORING_CACHE_BACKEND must be one of: default, memory")

# Flag to disable auto-orientation preprocessing, default is False
DISABLE_PREPROC_AUTO_ORIENT = str2bool(os.getenv("DISABLE_PREPROC_AUTO_ORIENT", False))

# Flag to disable contrast preprocessing, default is False
DISABLE_PREPROC_CONTRAST = str2bool(os.getenv("DISABLE_PREPROC_CONTRAST", False))

# Flag to disable grayscale preprocessing, default is False
DISABLE_PREPROC_GRAYSCALE = str2bool(os.getenv("DISABLE_PREPROC_GRAYSCALE", False))

# Flag to disable static crop preprocessing, default is False
DISABLE_PREPROC_STATIC_CROP = str2bool(os.getenv("DISABLE_PREPROC_STATIC_CROP", False))

# OFFLINE_MODE is decided once per process by inference_models._offline (the
# single owner), which `import inference` triggers as its first statement.
# The private marker env carries the latch into spawned child processes;
# inference_models.configuration warns when the public variable is mutated
# at runtime.
from inference_models.configuration import OFFLINE_MODE

if OFFLINE_MODE:
    # Republish the dependency offline switches on (re)import of this module,
    # so a worker that sanitized its environment and re-imported env.py cannot
    # end up offline-latched with the library switches missing.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["YOLO_OFFLINE"] = "True"

if OFFLINE_MODE and os.getenv("VLLM_PROXY_ENABLED", "").strip().lower() in {
    "true",
    "1",
    "yes",
    "y",
    "on",
}:
    # The proxy always communicates with a separately served vLLM process over
    # HTTP, and fine-tuned adapters also require online registry resolution.
    # Treat it as a remote backend rather than implying that an air-gapped
    # deployment can use a loopback exception.
    raise ValueError(
        "VLLM_PROXY_ENABLED is not supported while OFFLINE_MODE is enabled. "
        "Disable the vLLM HTTP proxy or restart without OFFLINE_MODE."
    )
if OFFLINE_MODE and SAM3_EXEC_MODE == "remote":
    warnings.warn(
        "SAM3_EXEC_MODE=remote is not available while OFFLINE_MODE is enabled. "
        "Forcing local SAM3 execution.",
        InferenceConfigurationWarning,
        stacklevel=1,
    )
    SAM3_EXEC_MODE = "local"
    if os.getenv("SAM3_FINE_TUNED_MODELS_ENABLED") is None:
        SAM3_FINE_TUNED_MODELS_ENABLED = True

# Flag to disable version check, default is False
DISABLE_VERSION_CHECK = str2bool(os.getenv("DISABLE_VERSION_CHECK", False))
if OFFLINE_MODE:
    DISABLE_VERSION_CHECK = True

# ElastiCache endpoint
ELASTICACHE_ENDPOINT = os.environ.get(
    "ELASTICACHE_ENDPOINT",
    (
        "roboflow-infer-prod.ljzegl.cfg.use2.cache.amazonaws.com:11211"
        if PROJECT == "roboflow-platform"
        else "roboflow-infer.ljzegl.cfg.use2.cache.amazonaws.com:11211"
    ),
)

# Flag to enable byte track, default is False
ENABLE_BYTE_TRACK = str2bool(os.getenv("ENABLE_BYTE_TRACK", False))

ENABLE_PROMETHEUS = str2bool(os.getenv("ENABLE_PROMETHEUS", False))

# Controls whether video source URLs (e.g. RTSP endpoints) are included as
# Prometheus label values.  Credentials and query parameters are always
# stripped, but the host/IP and path remain visible.  Set to "false" to omit
# source labels entirely if internal network topology is sensitive.
METRICS_INCLUDE_SOURCE_LABELS = str2bool(
    os.getenv("METRICS_INCLUDE_SOURCE_LABELS", True)
)

# Flag to enforce FPS, default is False
ENFORCE_FPS = str2bool(os.getenv("ENFORCE_FPS", False))
MAX_FPS = os.getenv("MAX_FPS")
if MAX_FPS is not None:
    MAX_FPS = int(MAX_FPS)

# Flag to fix batch size, default is False
FIX_BATCH_SIZE = str2bool(os.getenv("FIX_BATCH_SIZE", False))

# Host, default is "0.0.0.0"
HOST = os.getenv("HOST", "0.0.0.0")

# Enable HTTPS for the inference server. When True, SSL_CERTFILE and SSL_KEYFILE
# must point to a valid certificate/key pair on disk.
ENABLE_HTTPS = str2bool(os.getenv("ENABLE_HTTPS", False))

# Default location where customers are expected to mount their PEM cert/key
# pair when running in a container. Override either path explicitly via
# SSL_CERTFILE / SSL_KEYFILE if the certs live elsewhere.
DEFAULT_SSL_CERTFILE = "/etc/inference/certs/server.crt"
DEFAULT_SSL_KEYFILE = "/etc/inference/certs/server.key"

# Path to the PEM-encoded SSL certificate file used to serve HTTPS.
SSL_CERTFILE = os.getenv("SSL_CERTFILE", DEFAULT_SSL_CERTFILE)

# Path to the PEM-encoded SSL private key file used to serve HTTPS.
SSL_KEYFILE = os.getenv("SSL_KEYFILE", DEFAULT_SSL_KEYFILE)

# Optional password used to decrypt the SSL_KEYFILE if it is encrypted.
SSL_KEYFILE_PASSWORD = os.getenv("SSL_KEYFILE_PASSWORD", None)

# Optional path to a CA certificate bundle used when client certificate
# verification is required.
SSL_CA_CERTS = os.getenv("SSL_CA_CERTS", None)

# IoU threshold, default is 0.3
IOU_THRESHOLD_ENV = "IOU_THRESHOLD"
DEFAULT_IOU_THRESHOLD = 0.3
IOU_THRESHOLD = float(os.getenv(IOU_THRESHOLD_ENV, DEFAULT_IOU_THRESHOLD))

# IP broadcast address, default is "127.0.0.1"
IP_BROADCAST_ADDR = os.getenv("IP_BROADCAST_ADDR", "127.0.0.1")

# IP broadcast port, default is 37020
IP_BROADCAST_PORT = int(os.getenv("IP_BROADCAST_PORT", 37020))

# Flag to enable JSON response, default is True
JSON_RESPONSE = str2bool(os.getenv("JSON_RESPONSE", True))

# Lambda flag, default is False
LAMBDA = str2bool(os.getenv("LAMBDA", False))

# Whether is's GCP serverless service
GCP_SERVERLESS = str2bool(os.getenv("GCP_SERVERLESS", "False"))

# Serve POST /infer/embeddings on GCP_SERVERLESS deployments, where the other
# /infer/<task> routes stay off
SERVERLESS_IMAGE_EMBEDDINGS_ENDPOINT_ENABLED = str2bool(
    os.getenv("SERVERLESS_IMAGE_EMBEDDINGS_ENDPOINT_ENABLED", "False")
)

if OFFLINE_MODE and (LAMBDA or GCP_SERVERLESS):
    # Roboflow-hosted serverless runtimes require API connectivity for auth
    # and usage accounting - OFFLINE_MODE would leave that state undefined
    # (e.g. usage checks succeeding with no workspace resolved).
    raise ValueError(
        "OFFLINE_MODE is not supported together with LAMBDA / GCP_SERVERLESS "
        "deployments - authentication and usage accounting require API "
        "connectivity. Unset OFFLINE_MODE for serverless runtimes."
    )

# On-premise appliance mode. One install serves many workspaces, and the
# appliance's own API (API_BASE_URL) is the authority on which API keys exist.
# When True, every request needs a key that API accepts, workspace models keep
# the per-model access check on every request, and core models serve any valid
# key. Off by default; when off, no behaviour of the server changes.
ON_PREMISE_APPLIANCE = str2bool(os.getenv("ON_PREMISE_APPLIANCE", "False"))
# How long a key the appliance API accepted stays accepted without a new
# lookup. This bounds how long a revoked key keeps working on one replica.
ON_PREMISE_APPLIANCE_AUTH_CACHE_TTL_SECONDS = int(
    os.getenv("ON_PREMISE_APPLIANCE_AUTH_CACHE_TTL_SECONDS", 300)
)
# How long a refused key stays refused without a new lookup.
ON_PREMISE_APPLIANCE_AUTH_NEGATIVE_CACHE_TTL_SECONDS = int(
    os.getenv("ON_PREMISE_APPLIANCE_AUTH_NEGATIVE_CACHE_TTL_SECONDS", 30)
)
# Upper bound on the entries of each key cache (accepted and refused).
ON_PREMISE_APPLIANCE_AUTH_CACHE_MAX_SIZE = int(
    os.getenv("ON_PREMISE_APPLIANCE_AUTH_CACHE_MAX_SIZE", 10_000)
)
# Longest wait for one appliance usage check before the request gets 503. The
# appliance API is in-cluster, so this is much shorter than the 120 s default
# timeout for calls to the Roboflow API.
ON_PREMISE_APPLIANCE_AUTH_TIMEOUT_SECONDS = float(
    os.getenv("ON_PREMISE_APPLIANCE_AUTH_TIMEOUT_SECONDS", 10)
)
# Most usage checks in flight at once per process.
ON_PREMISE_APPLIANCE_AUTH_MAX_CONCURRENT_LOOKUPS = int(
    os.getenv("ON_PREMISE_APPLIANCE_AUTH_MAX_CONCURRENT_LOOKUPS", 64)
)

# Databricks SQL Image Source block. DATABRICKS_SQL_IMAGE_SOURCE_ENABLED is the
# rollout switch: unset, the block is enabled on self-hosted servers and
# disabled on the Roboflow hosted platform (GCP_SERVERLESS / LAMBDA); an
# explicit value wins everywhere. Like every variable here it is read at
# startup, so changing it is a redeployment, not a live kill switch. The block
# refuses warehouse hosts that resolve to non-global addresses unless an
# operator opts in, and the byte / pixel budgets apply per block invocation.
DATABRICKS_SQL_IMAGE_SOURCE_ENABLED = str2bool(
    os.getenv("DATABRICKS_SQL_IMAGE_SOURCE_ENABLED", not (GCP_SERVERLESS or LAMBDA))
)
ALLOW_DATABRICKS_WORKFLOWS_SOURCE_TO_NON_GLOBAL_ADDRESSES = str2bool(
    os.getenv("ALLOW_DATABRICKS_WORKFLOWS_SOURCE_TO_NON_GLOBAL_ADDRESSES", False)
)
DATABRICKS_SQL_IMAGE_SOURCE_MAX_RUN_BYTES = int(
    os.getenv("DATABRICKS_SQL_IMAGE_SOURCE_MAX_RUN_BYTES", 1024 * 1024 * 1024)
)
DATABRICKS_SQL_IMAGE_SOURCE_MAX_IMAGE_BYTES = int(
    os.getenv("DATABRICKS_SQL_IMAGE_SOURCE_MAX_IMAGE_BYTES", 32 * 1024 * 1024)
)
DATABRICKS_SQL_IMAGE_SOURCE_MAX_IMAGE_PIXELS = int(
    os.getenv("DATABRICKS_SQL_IMAGE_SOURCE_MAX_IMAGE_PIXELS", 25_000_000)
)

# This variable affects extra headers passed to new weights provider created for
# `inference-models` - only effective when `USE_INFERENCE_MODELS` is True and
# makes the weights provider to reject request for model weights that are coming to
# internal services and requires rejection when account exceeds limits
ENFORCE_CREDITS_VERIFICATION = str2bool(
    os.getenv("ENFORCE_CREDITS_VERIFICATION", "False")
)

WORKFLOWS_REMOTE_EXECUTION_TIME_FORWARDING = str2bool(
    os.getenv("WORKFLOWS_REMOTE_EXECUTION_TIME_FORWARDING", "True")
)

GET_MODEL_REGISTRY_ENABLED = str2bool(os.getenv("GET_MODEL_REGISTRY_ENABLED", "True"))

# Flag to enable API logging, default is False
API_LOGGING_ENABLED = str2bool(os.getenv("API_LOGGING_ENABLED", "False"))

# Flag to enable structured access logging (JSON access logs replacing uvicorn's
# default access log). Requires API_LOGGING_ENABLED=True. Default is False.
STRUCTURED_API_LOGGING = str2bool(os.getenv("STRUCTURED_API_LOGGING", "False"))

# Header where correlaction ID for logging is stored
CORRELATION_ID_HEADER = os.getenv("CORRELATION_ID_HEADER", "X-Request-ID")

# Header where correlaction ID for logging is stored
CORRELATION_ID_LOG_KEY = os.getenv("CORRELATION_ID_LOG_KEY", "request_id")

# Flag to enable legacy route, default is True
LEGACY_ROUTE_ENABLED = str2bool(os.getenv("LEGACY_ROUTE_ENABLED", True))

# Secure gateway address for air-gapped deployments.
# Accepts SECURE_GATEWAY (preferred) or LICENSE_SERVER (legacy).
# May be a bare host[:port] (HTTPS with a migration warning) or
# scheme-qualified, e.g. https://gateway.local, for TLS gateways.
_legacy_license_server = os.getenv("LICENSE_SERVER")
SECURE_GATEWAY = os.getenv("SECURE_GATEWAY") or _legacy_license_server or None
if SECURE_GATEWAY:
    SECURE_GATEWAY = normalize_secure_gateway_configuration(SECURE_GATEWAY)
if _legacy_license_server and not os.getenv("SECURE_GATEWAY"):
    warnings.warn(
        "`LICENSE_SERVER` env variable is deprecated, use `SECURE_GATEWAY` instead. "
        "`LICENSE_SERVER` will be removed end of Q3 2026.",
        DeprecationWarning,
        stacklevel=1,
    )
if SECURE_GATEWAY:
    # The version check pings api.github.com, which is unreachable behind a
    # secure gateway - with the default VERSION_CHECK_MODE=once it runs
    # synchronously at import and can stall startup until the TCP timeout.
    DISABLE_VERSION_CHECK = True

# Opt-in `GET /secure-gateway/health` route that probes the configured
# SECURE_GATEWAY's own /health endpoint (served identically by the legacy
# license server and the secure gateway). Disabled by default - operators
# enable it explicitly on deployments that want proxy diagnostics.
SECURE_GATEWAY_HEALTH_ENDPOINT_ENABLED = str2bool(
    os.getenv("SECURE_GATEWAY_HEALTH_ENDPOINT_ENABLED", "False")
)

# Timeout (seconds) for that probe. Deliberately short: the probe exists to
# fail fast, while ROBOFLOW_API_REQUEST_TIMEOUT (120s) is sized for model
# downloads through the gateway.
SECURE_GATEWAY_HEALTH_CHECK_TIMEOUT = float(
    os.getenv("SECURE_GATEWAY_HEALTH_CHECK_TIMEOUT", "5")
)

# Log level, default is "WARNING"
LOG_LEVEL = os.getenv("LOG_LEVEL", "WARNING")

# Maximum number of active models, default is 8
MAX_ACTIVE_MODELS = int(os.getenv("MAX_ACTIVE_MODELS", 8))

# Maximum batch size, default is infinite
MAX_BATCH_SIZE = os.getenv("MAX_BATCH_SIZE", None)
if MAX_BATCH_SIZE is not None:
    MAX_BATCH_SIZE = int(MAX_BATCH_SIZE)
else:
    MAX_BATCH_SIZE = float("inf")

# Maximum number of candidates, default is 3000
MAX_CANDIDATES_ENV = "MAX_CANDIDATES"
DEFAULT_MAX_CANDIDATES = 3000
MAX_CANDIDATES = int(os.getenv(MAX_CANDIDATES_ENV, DEFAULT_MAX_CANDIDATES))

# Maximum number of detections, default is 300
MAX_DETECTIONS_ENV = "MAX_DETECTIONS"
DEFAULT_MAX_DETECTIONS = 300
MAX_DETECTIONS = int(os.getenv(MAX_DETECTIONS_ENV, DEFAULT_MAX_DETECTIONS))

# Loop interval for expiration of memory cache, default is 5
MEMORY_CACHE_EXPIRE_INTERVAL = int(os.getenv("MEMORY_CACHE_EXPIRE_INTERVAL", 5))

# Enable models cache auth
MODELS_CACHE_AUTH_ENABLED = str2bool(
    os.getenv("MODELS_CACHE_AUTH_ENABLED", ON_PREMISE_APPLIANCE)
)
if ON_PREMISE_APPLIANCE and not MODELS_CACHE_AUTH_ENABLED:
    # Without the per-model check, a model loaded by one workspace's key serves
    # every other valid key of the appliance.
    raise ValueError(
        "ON_PREMISE_APPLIANCE requires MODELS_CACHE_AUTH_ENABLED=True, so that a "
        "workspace model serves only keys that can read it. Unset "
        "MODELS_CACHE_AUTH_ENABLED (the mode turns it on) or set it to True."
    )
ALLOW_OFFLINE_MODEL_CACHE_AUTH_BYPASS = str2bool(
    os.getenv("ALLOW_OFFLINE_MODEL_CACHE_AUTH_BYPASS", False)
)
if (
    OFFLINE_MODE
    and MODELS_CACHE_AUTH_ENABLED
    and not ALLOW_OFFLINE_MODEL_CACHE_AUTH_BYPASS
):
    raise ValueError(
        "MODELS_CACHE_AUTH_ENABLED cannot verify model access while OFFLINE_MODE "
        "is enabled. Set ALLOW_OFFLINE_MODEL_CACHE_AUTH_BYPASS=True only for a "
        "trusted single-tenant deployment, or disable one of these modes."
    )

# Local paths have no Roboflow identity for per-model authorization. Offline
# deployments already require an explicit authorization bypass above.
if (
    MODELS_CACHE_AUTH_ENABLED
    and not OFFLINE_MODE
    and ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES
):
    raise ValueError(
        "MODELS_CACHE_AUTH_ENABLED cannot authorize local model paths. "
        "Disable ALLOW_INFERENCE_MODELS_DIRECTLY_ACCESS_LOCAL_PACKAGES "
        "when per-model authorization is required."
    )

# Models cache auth cache ttl, default is 15 minutes
MODELS_CACHE_AUTH_CACHE_TTL = int(os.getenv("MODELS_CACHE_AUTH_CACHE_TTL", 15 * 60))

# Models cache auth cache max size, default is 100_000_000 (0 DOES NOT MAKE IT UNLIMITED)
MODELS_CACHE_AUTH_CACHE_MAX_SIZE = int(
    os.getenv("MODELS_CACHE_AUTH_CACHE_MAX_SIZE", 100_000_000)
)

# --- OpenTelemetry tracing ---
OTEL_TRACING_ENABLED = str2bool(os.getenv("OTEL_TRACING_ENABLED", "False"))
OTEL_SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "inference-server")
OTEL_EXPORTER_PROTOCOL = os.getenv("OTEL_EXPORTER_PROTOCOL", "grpc")  # "grpc" or "http"
OTEL_EXPORTER_ENDPOINT = os.getenv("OTEL_EXPORTER_ENDPOINT", "localhost:4317")
OTEL_SAMPLING_RATE = float(os.getenv("OTEL_SAMPLING_RATE", "1.0"))
OTEL_TRACE_EXPORT_INTERVAL_MS = int(os.getenv("OTEL_TRACE_EXPORT_INTERVAL_MS", "5000"))
OTEL_METRICS_ENABLED = str2bool(os.getenv("OTEL_METRICS_ENABLED", "True"))
if OFFLINE_MODE:
    OTEL_TRACING_ENABLED = False
    OTEL_METRICS_ENABLED = False
OTEL_METRIC_EXPORTER_ENDPOINT = os.getenv("OTEL_METRIC_EXPORTER_ENDPOINT", "")
OTEL_METRIC_EXPORT_INTERVAL_MS = int(
    os.getenv("OTEL_METRIC_EXPORT_INTERVAL_MS", "10000")
)

# Metrics enabled flag, default is True
METRICS_ENABLED = str2bool(os.getenv("METRICS_ENABLED", True))
if LAMBDA or GCP_SERVERLESS or OFFLINE_MODE:
    METRICS_ENABLED = False

# Interval for metrics aggregation, default is 60
METRICS_INTERVAL = int(os.getenv("METRICS_INTERVAL", 60))

# URL for posting metrics to Roboflow API, default is "{API_BASE_URL}/inference-stats"
METRICS_URL = os.getenv("METRICS_URL", f"{API_BASE_URL}/inference-stats")

# Key the device-stats pingback sends in ON_PREMISE_APPLIANCE mode. Without it
# the pingback falls back to ROBOFLOW_API_KEY / API_KEY and never borrows the key
# of an inference request.
METRICS_API_KEY = os.getenv("METRICS_API_KEY", None)

# Model cache directory, default is "/tmp/cache"
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "/tmp/cache")
HF_HUB_CACHE = os.environ["HF_HUB_CACHE"]
# Keep the `inference-models` cache co-located with the traditional cache so
# that mounting MODEL_CACHE_DIR persists both layouts. The authoritative
# fallback lives in `inference_models.configuration` (INFERENCE_HOME defaults
# to MODEL_CACHE_DIR there, independent of import order); this setdefault is
# defense-in-depth for any consumer reading the INFERENCE_HOME env var
# directly. An explicit INFERENCE_HOME always wins.
os.environ.setdefault("INFERENCE_HOME", MODEL_CACHE_DIR)
INFERENCE_DEBUG_OUTPUT_DIR = os.environ.get("INFERENCE_DEBUG_OUTPUT_DIR")

# Model ID, default is None
MODEL_ID = os.getenv("MODEL_ID")

# Enable the Workflows builder UI (mounts the /build router in http_api.py),
# default is False. The `inference server start --dev` CLI command sets this
# to "True" for the container it launches (see
# inference_cli/lib/container_adapter.py::prepare_container_environment); it
# is otherwise off for a manually-run server (docker run / docker compose)
# unless set explicitly. The landing page only links to /build once it has
# confirmed the route responds, so this flag does not need to be flipped just
# to keep that link from 404ing.
ENABLE_BUILDER = str2bool(os.getenv("ENABLE_BUILDER", False))
# Origin allowed to make cross-origin calls into the builder API/CORS
# middleware (see http_api.py) and embedded into editor.html for the builder
# UI to call back out to. Defaults to this deployment's Roboflow app URL
# (e.g. https://app.roboflow.com for the public platform); override only if
# you are serving the builder UI from a different origin.
BUILDER_ORIGIN = os.getenv(
    "BUILDER_ORIGIN",
    resolve_roboflow_service_url("app", region=ROBOFLOW_REGION, project=PROJECT),
)

# Enable jupyter notebook server route, default is False
NOTEBOOK_ENABLED = str2bool(os.getenv("NOTEBOOK_ENABLED", False))

# Jupyter notebook password, default is "roboflow"
NOTEBOOK_PASSWORD = os.getenv("NOTEBOOK_PASSWORD", "roboflow")

# Jupyter notebook port, default is 9002
NOTEBOOK_PORT = int(os.getenv("NOTEBOOK_PORT", 9002))

# Enable in-memory logs, default is False
ENABLE_IN_MEMORY_LOGS = str2bool(os.getenv("ENABLE_IN_MEMORY_LOGS", False))

# Enable dashboard page
ENABLE_DASHBOARD = str2bool(os.getenv("ENABLE_DASHBOARD", False))

# Number of workers, default is 1
NUM_WORKERS = int(os.getenv("NUM_WORKERS", 1))

ONNXRUNTIME_EXECUTION_PROVIDERS = os.getenv(
    "ONNXRUNTIME_EXECUTION_PROVIDERS",
    "[CUDAExecutionProvider,OpenVINOExecutionProvider,CoreMLExecutionProvider,CPUExecutionProvider]",
)

# Port, default is 9001
PORT = int(os.getenv("PORT", 9001))

# Profile flag, default is False
PROFILE = str2bool(os.getenv("PROFILE", False))

# Redis host, default is None
REDIS_HOST = os.getenv("REDIS_HOST", None)

# Redis port, default is 6379
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_SSL = str2bool(os.getenv("REDIS_SSL", False))
REDIS_TIMEOUT = float(os.getenv("REDIS_TIMEOUT", 2.0))

# Required ONNX providers, default is None
REQUIRED_ONNX_PROVIDERS = safe_split_value(os.getenv("REQUIRED_ONNX_PROVIDERS", None))

# Roboflow server UUID
ROBOFLOW_SERVER_UUID = os.getenv("ROBOFLOW_SERVER_UUID", str(uuid.uuid4()))

# Roboflow service secret, default is None
ROBOFLOW_SERVICE_SECRET = os.getenv("ROBOFLOW_SERVICE_SECRET", None)
# Optional secondary value accepted alongside ROBOFLOW_SERVICE_SECRET, default is None
ROBOFLOW_SERVICE_SECRET_SECONDARY = os.getenv("ROBOFLOW_SERVICE_SECRET_SECONDARY", None)
if ROBOFLOW_SERVICE_SECRET_SECONDARY and not ROBOFLOW_SERVICE_SECRET:
    raise ValueError(
        "ROBOFLOW_SERVICE_SECRET_SECONDARY is set but ROBOFLOW_SERVICE_SECRET is not"
    )

# Maximum embedding cache size for SAM, default is 10
SAM_MAX_EMBEDDING_CACHE_SIZE = int(os.getenv("SAM_MAX_EMBEDDING_CACHE_SIZE", 10))

SAM2_MAX_EMBEDDING_CACHE_SIZE = int(os.getenv("SAM2_MAX_EMBEDDING_CACHE_SIZE", 100))
SAM2_MAX_LOGITS_CACHE_SIZE = int(os.getenv("SAM2_MAX_LOGITS_CACHE_SIZE", 1000))
DISABLE_SAM2_LOGITS_CACHE = str2bool(os.getenv("DISABLE_SAM2_LOGITS_CACHE", False))

# SAM version ID, default is "vit_h"
SAM_VERSION_ID = os.getenv("SAM_VERSION_ID", "vit_h")
SAM2_VERSION_ID = os.getenv("SAM2_VERSION_ID", "hiera_large")
# SAM3_CHECKPOINT_PATH = os.getenv("SAM3_CHECKPOINT_PATH")
# SAM3_BPE_PATH = os.getenv("SAM3_BPE_PATH", "/home/hansent/sam3/assets/bpe_simple_vocab_16e6.txt.gz")
SAM3_IMAGE_SIZE = int(os.getenv("SAM3_IMAGE_SIZE", 1008))
# SAM3_REPO_PATH = os.getenv("SAM3_REPO_PATH", "/home/hansent/sam3")
SAM3_MAX_EMBEDDING_CACHE_SIZE = int(os.getenv("SAM3_MAX_EMBEDDING_CACHE_SIZE", 100))
# Cap on detections returned per prompt by /sam3/concept_segment; -1 = uncapped.
# Applied before mask interpolation (see inference_models ChunkedPostProcessImage).
SAM3_MAX_DETECTIONS = int(os.getenv("SAM3_MAX_DETECTIONS", -1))
SAM3_MAX_LOGITS_CACHE_SIZE = int(os.getenv("SAM3_MAX_LOGITS_CACHE_SIZE", 1000))
SAM3_INTERACTIVE_CACHE_SEND_TO_CPU = str2bool(
    os.getenv("SAM3_INTERACTIVE_CACHE_SEND_TO_CPU", True)
)
DISABLE_SAM3_LOGITS_CACHE = str2bool(os.getenv("DISABLE_SAM3_LOGITS_CACHE", False))

# EasyOCR version ID, default is "english_g2"
EASYOCR_VERSION_ID = os.getenv("EASYOCR_VERSION_ID", "english_g2")

# Device ID, default is "sample-device-id"
INFERENCE_SERVER_ID = os.getenv("INFERENCE_SERVER_ID", None)

# Stream ID, default is None
STREAM_ID = os.getenv("STREAM_ID")
try:
    STREAM_ID = int(STREAM_ID)
except (TypeError, ValueError):
    pass

# Tags used for device management
TAGS = safe_split_value(os.getenv("TAGS", ""))

# TensorRT cache path, default is MODEL_CACHE_DIR
TENSORRT_CACHE_PATH = os.getenv("TENSORRT_CACHE_PATH", MODEL_CACHE_DIR)

# Set TensorRT cache path
os.environ["ORT_TENSORRT_CACHE_PATH"] = TENSORRT_CACHE_PATH

# Version check mode, one of "once" or "continuous", default is "once"
VERSION_CHECK_MODE = os.getenv("VERSION_CHECK_MODE", "once")

# Metlo key, default is None
METLO_KEY = os.getenv("METLO_KEY", None)

# Core model bucket
CORE_MODEL_BUCKET = os.getenv(
    "CORE_MODEL_BUCKET",
    (
        "roboflow-core-model-prod"
        if PROJECT == "roboflow-platform"
        else "roboflow-core-model-staging"
    ),
)

# Inference bucket
INFER_BUCKET = os.getenv(
    "INFER_BUCKET",
    (
        "roboflow-infer-prod"
        if PROJECT == "roboflow-platform"
        else "roboflow-infer-staging"
    ),
)

ACTIVE_LEARNING_ENABLED = str2bool(os.getenv("ACTIVE_LEARNING_ENABLED", True))
if OFFLINE_MODE:
    ACTIVE_LEARNING_ENABLED = False
ACTIVE_LEARNING_TAGS = safe_split_value(os.getenv("ACTIVE_LEARNING_TAGS", None))

# Number inflight async tasks for async model manager
NUM_PARALLEL_TASKS = int(os.getenv("NUM_PARALLEL_TASKS", 512))
STUB_CACHE_SIZE = int(os.getenv("STUB_CACHE_SIZE", 256))
# New stream interface variables
PREDICTIONS_QUEUE_SIZE = int(
    os.getenv("INFERENCE_PIPELINE_PREDICTIONS_QUEUE_SIZE", 512)
)
RESTART_ATTEMPT_DELAY = int(os.getenv("INFERENCE_PIPELINE_RESTART_ATTEMPT_DELAY", 1))
# DEFAULT_BUFFER_SIZE (VIDEO_SOURCE_BUFFER_SIZE) is defined further down - its
# default depends on ENABLE_TENSOR_DATA_REPRESENTATION, which is not parsed yet
# at this point of the module.
DEFAULT_ADAPTIVE_MODE_STREAM_PACE_TOLERANCE = float(
    os.getenv("VIDEO_SOURCE_ADAPTIVE_MODE_STREAM_PACE_TOLERANCE", "0.1")
)
DEFAULT_ADAPTIVE_MODE_READER_PACE_TOLERANCE = float(
    os.getenv("VIDEO_SOURCE_ADAPTIVE_MODE_READER_PACE_TOLERANCE", "5.0")
)
DEFAULT_MINIMUM_ADAPTIVE_MODE_SAMPLES = int(
    os.getenv("VIDEO_SOURCE_MINIMUM_ADAPTIVE_MODE_SAMPLES", "10")
)
DEFAULT_MAXIMUM_ADAPTIVE_FRAMES_DROPPED_IN_ROW = int(
    os.getenv("VIDEO_SOURCE_MAXIMUM_ADAPTIVE_FRAMES_DROPPED_IN_ROW", "16")
)
ENABLE_FRAME_DROP_ON_VIDEO_FILE_RATE_LIMITING = str2bool(
    os.getenv("ENABLE_FRAME_DROP_ON_VIDEO_FILE_RATE_LIMITING", "False")
)

DEBUG_AIORTC_QUEUES = str2bool(os.getenv("DEBUG_AIORTC_QUEUES", "False"))
DEBUG_WEBRTC_PROCESSING_LATENCY = str2bool(
    os.getenv("DEBUG_WEBRTC_PROCESSING_LATENCY", "False")
)
WEBRTC_REALTIME_PROCESSING = str2bool(os.getenv("WEBRTC_REALTIME_PROCESSING", "True"))
# Enable only on trusted deployments that need MJPEG cameras on private networks.
WEBRTC_MJPEG_ALLOW_NON_GLOBAL_ADDRESSES = str2bool(
    os.getenv("WEBRTC_MJPEG_ALLOW_NON_GLOBAL_ADDRESSES", "False")
)

NUM_CELERY_WORKERS = os.getenv("NUM_CELERY_WORKERS", 4)
CELERY_LOG_LEVEL = os.getenv("CELERY_LOG_LEVEL", "WARNING")


LOCAL_INFERENCE_API_URL = os.getenv("LOCAL_INFERENCE_API_URL", "http://127.0.0.1:9001")
HOSTED_DETECT_URL = os.getenv(
    "HOSTED_DETECT_URL",
    (
        "https://detect.roboflow.com"
        if PROJECT == "roboflow-platform"
        else "https://lambda-object-detection.staging.roboflow.com"
    ),
)
HOSTED_INSTANCE_SEGMENTATION_URL = os.getenv(
    "HOSTED_INSTANCE_SEGMENTATION_URL",
    (
        "https://outline.roboflow.com"
        if PROJECT == "roboflow-platform"
        else "https://lambda-instance-segmentation.staging.roboflow.com"
    ),
)
HOSTED_SEMANTIC_SEGMENTATION_URL = os.getenv(
    "HOSTED_SEMANTIC_SEGMENTATION_URL",
    (
        "https://segment.roboflow.com"
        if PROJECT == "roboflow-platform"
        else "https://lambda-semantic-segmentation.staging.roboflow.com"
    ),
)
HOSTED_CLASSIFICATION_URL = os.getenv(
    "HOSTED_CLASSIFICATION_URL",
    (
        "https://classify.roboflow.com"
        if PROJECT == "roboflow-platform"
        else "https://lambda-classification.staging.roboflow.com"
    ),
)
HOSTED_CORE_MODEL_URL = os.getenv(
    "HOSTED_CORE_MODEL_URL",
    (
        "https://infer.roboflow.com"
        if PROJECT == "roboflow-platform"
        else "https://3hkaykeh3j.execute-api.us-east-1.amazonaws.com"
    ),
)

DISABLE_WORKFLOW_ENDPOINTS = str2bool(os.getenv("DISABLE_WORKFLOW_ENDPOINTS", False))
# Removes only the experimental `describe_workload` routes; every other Workflow
# route stays. `DISABLE_WORKFLOW_ENDPOINTS=True` still removes all of them.
DISABLE_WORKFLOW_WORKLOAD_ENDPOINTS = str2bool(
    os.getenv("DISABLE_WORKFLOW_WORKLOAD_ENDPOINTS", False)
)
WORKFLOWS_STEP_EXECUTION_MODE = os.getenv(
    "WORKFLOWS_STEP_EXECUTION_MODE", "local"
).lower()
WORKFLOWS_REMOTE_API_TARGET = os.getenv("WORKFLOWS_REMOTE_API_TARGET", "hosted").lower()

# Channel used by Workflow blocks to send the API key when executing remotely:
# "legacy" (query/body only), "both" (default - legacy channels plus an
# `Authorization: Bearer` header; safe with every server version, including
# hosted targets that do not read the header yet), or "header" ( only -
# requires the remote server to run inference release 1.5.0 or newer).
# NOTE: a handful of sam3/seg_preview blocks call the platform inference proxy
# directly (bypassing the SDK) and are not affected by this flag.
WORKFLOWS_REMOTE_API_KEY_TRANSPORT = os.getenv(
    "WORKFLOWS_REMOTE_API_KEY_TRANSPORT", "both"
).lower()
# Allowed values duplicated on purpose - inference.core.env must not import
# inference_sdk. KEEP IN SYNC with the ApiKeyTransport enum in
# inference_sdk/http/entities.py.
_ALLOWED_WORKFLOWS_REMOTE_API_KEY_TRANSPORTS = ("legacy", "both", "header")
if (
    WORKFLOWS_REMOTE_API_KEY_TRANSPORT
    not in _ALLOWED_WORKFLOWS_REMOTE_API_KEY_TRANSPORTS
):
    raise ValueError(
        f"Invalid WORKFLOWS_REMOTE_API_KEY_TRANSPORT: "
        f"{WORKFLOWS_REMOTE_API_KEY_TRANSPORT!r}. Expected one of: "
        f"{list(_ALLOWED_WORKFLOWS_REMOTE_API_KEY_TRANSPORTS)}."
    )
if OFFLINE_MODE and WORKFLOWS_STEP_EXECUTION_MODE == "remote":
    warnings.warn(
        "WORKFLOWS_STEP_EXECUTION_MODE=remote is not available while OFFLINE_MODE "
        "is enabled. Forcing local workflow step execution.",
        InferenceConfigurationWarning,
        stacklevel=1,
    )
    WORKFLOWS_STEP_EXECUTION_MODE = "local"
elif (
    SECURE_GATEWAY
    and WORKFLOWS_STEP_EXECUTION_MODE == "remote"
    and WORKFLOWS_REMOTE_API_TARGET == "hosted"
):
    # Remote step execution against hosted Roboflow inference endpoints
    # (detect/outline/segment/classify/infer.roboflow.com) bypasses the secure
    # gateway - the SDK client cannot route through the /proxy endpoint. Fall
    # back to local execution instead of dead-ending every remote step.
    warnings.warn(
        "WORKFLOWS_STEP_EXECUTION_MODE=remote with WORKFLOWS_REMOTE_API_TARGET=hosted "
        "is not supported behind SECURE_GATEWAY - hosted Roboflow inference endpoints "
        "are not reachable through the gateway proxy. Forcing local step execution. "
        "Use WORKFLOWS_REMOTE_API_TARGET=self-hosted (with LOCAL_INFERENCE_API_URL "
        "pointing at a server inside the gateway perimeter) to keep remote execution.",
        InferenceConfigurationWarning,
        stacklevel=1,
    )
    WORKFLOWS_STEP_EXECUTION_MODE = "local"
WORKFLOWS_MAX_CONCURRENT_STEPS = int(os.getenv("WORKFLOWS_MAX_CONCURRENT_STEPS", "8"))
MAX_CONCURRENT_INFERENCE_REQUESTS = int(
    os.getenv("MAX_CONCURRENT_INFERENCE_REQUESTS", "0")
)
CONCURRENT_INFERENCE_REQUESTS_QUEUE_TIMEOUT = float(
    os.getenv("CONCURRENT_INFERENCE_REQUESTS_QUEUE_TIMEOUT", "30")
)
WORKFLOWS_MAX_INNER_WORKFLOW_DEPTH = int(
    os.getenv("WORKFLOWS_MAX_INNER_WORKFLOW_DEPTH", "4")
)
WORKFLOWS_MAX_INNER_WORKFLOW_COUNT = int(
    os.getenv("WORKFLOWS_MAX_INNER_WORKFLOW_COUNT", "32")
)
WORKFLOWS_INNER_WORKFLOW_REMOTE_TARGET = os.getenv(
    "WORKFLOWS_INNER_WORKFLOW_REMOTE_TARGET",
    "https://serverless.roboflow.com",
)
WORKFLOWS_INNER_WORKFLOW_REMOTE_DISPATCH_REQUEST_TIMEOUT = float(
    os.getenv("WORKFLOWS_INNER_WORKFLOW_REMOTE_DISPATCH_REQUEST_TIMEOUT", "300.0")
)
WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_BATCH_SIZE = int(
    os.getenv("WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_BATCH_SIZE", "1")
)
WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS = int(
    os.getenv("WORKFLOWS_REMOTE_EXECUTION_MAX_STEP_CONCURRENT_REQUESTS", "8")
)
ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS = str2bool(
    os.getenv("ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS", True)
)

# Modal configuration for Custom Python Blocks
WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE = (
    os.getenv("WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE", "local").strip().lower()
)  # "local" or "modal"
if WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE not in {"local", "modal"}:
    raise ValueError("WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE must be local or modal")
if OFFLINE_MODE and WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE == "modal":
    raise RuntimeError(
        "WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE=modal cannot run in OFFLINE_MODE. "
        "Disable offline mode to retain sandbox isolation, or explicitly configure "
        "local execution only for trusted custom Python workflows."
    )

# JPEG quality used when serializing images for the webexec round-trip.
# Default 95 matches WorkflowImageData.base64_image; lower values (e.g. 50-75)
# shrink payloads significantly for WebRTC preview with minimal visual impact.
WEBEXEC_JPEG_QUALITY = int(os.getenv("WEBEXEC_JPEG_QUALITY", "95"))

# Transport protocol for webexec execution: "http" or "websocket".
# Modal code validation always uses the HTTP execute-block endpoint, so
# websocket deployments must keep both execute-block and wsapp deployed.
WEBEXEC_TRANSPORT = os.getenv("WEBEXEC_TRANSPORT", "http").lower().strip()

# Websocket transport timeouts. Keep connection establishment fast, but allow
# reads to wait for Modal's custom block execution budget.
WEBEXEC_WS_CONNECT_TIMEOUT_SECONDS = int(
    os.getenv("WEBEXEC_WS_CONNECT_TIMEOUT_SECONDS", "30")
)
# Set above the Modal ``timeout`` (700s) that bounds a single input in
# modal_app.py. NOTE: there is no server-side per-execution timeout that sends
# an error frame at 700s — when Modal kills the input the connection simply
# dies, so this value only decides how long the client waits before reporting
# that death. Keeping it above 700s avoids racing the (much more common) case
# of a block that finishes just under the Modal budget.
WEBEXEC_WS_READ_TIMEOUT_SECONDS = int(
    os.getenv("WEBEXEC_WS_READ_TIMEOUT_SECONDS", "720")
)

# When a reconnect lands on a container that does not know this executor's
# custom-Python session, runtime state built by earlier frames is gone.
# With this ENABLED the executor fails loudly instead of silently continuing
# with reset globals.
#
# Defaults to False, deliberately. The check cannot tell a stateful block from
# a stateless one: it arms on ANY successful execution, on an executor cached
# per workspace. Container-local Python state also cannot survive a long run by
# construction — a websocket connection is one Modal input capped at 700s, the
# server closes at WEBEXEC_WS_MAX_CONNECTION_SECONDS, namespaces are keyed by
# code hash, and reconnects have no container affinity. So enabling it by
# default imposes a scheduled hard failure on the stateless majority to detect
# a condition the platform guarantees for the stateful minority. Set it True to
# opt into the loud diagnostic where blocks genuinely rely on cross-frame
# globals and a failed run is preferable to a silently reset one.
# str2bool, like every other boolean in this file: it raises on a value that
# is neither "true" nor "false", so a typo ("1", "yes", "True ") fails at boot
# instead of silently resolving to False and disabling this safety net.
WEBEXEC_WS_FAIL_ON_SESSION_LOSS = str2bool(
    os.getenv("WEBEXEC_WS_FAIL_ON_SESSION_LOSS", False)
)

WEBEXEC_WS_CONNECTION_POOL_SIZE = int(os.getenv("WEBEXEC_WS_CONNECTION_POOL_SIZE", "1"))
# How long an idle websocket connection keeps heartbeating before the client
# deliberately releases it (closing the socket lets the Modal container scale
# down instead of staying warm — and billed — for the whole connection cap).
# Releasing also discards the custom-Python session: runtime state mutated by
# earlier frames is gone after this much inactivity.
# Set to 0 (or any non-positive value) to disable idle release entirely, matching
# the convention of WEBEXEC_MODAL_EXECUTOR_IDLE_TTL_SECONDS below.
# Must stay well BELOW the server's WEBEXEC_WS_MAX_CONNECTION_SECONDS (600):
# connection age is >= client idle time by construction, so a value at or above
# the cap can never fire and the release path is dead code.
WEBEXEC_WS_IDLE_RELEASE_SECONDS = int(
    os.getenv("WEBEXEC_WS_IDLE_RELEASE_SECONDS", "120")
)
WEBEXEC_MODAL_EXECUTOR_IDLE_TTL_SECONDS = int(
    os.getenv("WEBEXEC_MODAL_EXECUTOR_IDLE_TTL_SECONDS", "1800")
)


# Strip quotes from Modal credentials in case users include them
_modal_token_id = os.getenv("MODAL_TOKEN_ID")
_modal_token_secret = os.getenv("MODAL_TOKEN_SECRET")

# Remove common quote characters that users might accidentally include
MODAL_TOKEN_ID = _modal_token_id.strip("\"'") if _modal_token_id else None
MODAL_TOKEN_SECRET = _modal_token_secret.strip("\"'") if _modal_token_secret else None
MODAL_WORKSPACE_NAME = os.getenv("MODAL_WORKSPACE_NAME", "roboflow")
MODAL_WEB_ENDPOINT_URL = os.getenv("MODAL_WEB_ENDPOINT_URL", "")
MODAL_WS_ENDPOINT_URL = os.getenv("MODAL_WS_ENDPOINT_URL", "")
WEBEXEC_MODAL_APP_NAME = os.getenv("WEBEXEC_MODAL_APP_NAME", f"webexec-{PROJECT}")
WEBEXEC_INFERENCE_VERSION = os.getenv("WEBEXEC_INFERENCE_VERSION")

# Control whether anonymous Modal execution is allowed (when no api_key is available)
MODAL_ALLOW_ANONYMOUS_EXECUTION = str2bool(
    os.getenv("MODAL_ALLOW_ANONYMOUS_EXECUTION", "False")
)

MODAL_ANONYMOUS_WORKSPACE_NAME = os.getenv(
    "MODAL_ANONYMOUS_WORKSPACE_NAME", "anonymous"
)

MODEL_VALIDATION_DISABLED = str2bool(os.getenv("MODEL_VALIDATION_DISABLED", "False"))

HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
DEVICE = os.getenv("DEVICE")

DEDICATED_DEPLOYMENT_WORKSPACE_URL = os.environ.get(
    "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None
)
WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT = safe_split_value(
    value=os.getenv("WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT"),
    delimiter=",",
    strip=True,
)
if OFFLINE_MODE and (
    DEDICATED_DEPLOYMENT_WORKSPACE_URL or WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT
):
    raise ValueError(
        "OFFLINE_MODE is not supported together with dedicated or "
        "workspace-whitelist authentication because API keys cannot be mapped "
        "to workspaces without API connectivity."
    )
ENABLE_STREAM_API = str2bool(os.getenv("ENABLE_STREAM_API", "False"))
ALLOW_UNSAFE_GSTREAMER_PIPELINES = str2bool(
    os.getenv("ALLOW_UNSAFE_GSTREAMER_PIPELINES", "False")
)
STREAM_API_PRELOADED_PROCESSES = int(os.getenv("STREAM_API_PRELOADED_PROCESSES", "0"))

RUNS_ON_JETSON = str2bool(
    os.getenv("RUNS_ON_JETSON", os.getenv("RUNNING_ON_JETSON", "False"))
)

# Opt-out from the GStreamer-based legacy video sources (e.g. the Jetson RTSP
# producer) — when True, plain (non-tensor) source references always decode
# through the cv2 producer. Default is False.
DISABLE_GSTREAMER_VIDEO_SOURCES = str2bool(
    os.getenv("DISABLE_GSTREAMER_VIDEO_SOURCES", "False")
)

# Opt-out from capturing the process-wide stderr (fd 2) around native video
# backend opens (FFmpeg/GStreamer). The capture is what turns an otherwise
# silent `cv2.VideoCapture` failure into a classified stream error code, so it
# is on by default; set this to True to leave fd 2 untouched at the cost of
# losing the underlying error text in `SourceConnectionError` messages.
# Note that while a capture is active, fd 2 belongs to it, so stderr written
# by the rest of the process is captured rather than logged.
DISABLE_NATIVE_STDERR_CAPTURE = str2bool(
    os.getenv("DISABLE_NATIVE_STDERR_CAPTURE", "False")
)

# Instance-segmentation tensor blocks request dense (on-device) masks from the
# inference_models adapter instead of the default RLE carrier. Dense masks let
# GPU consumers (e.g. the mask-visualization compositor) skip the host-side
# RLE decode entirely; RLE remains preferable when predictions are mostly
# serialized to the wire. Default is False (RLE).
WORKFLOWS_ENFORCE_DENSE_INSTANCE_MASKS = str2bool(
    os.getenv("WORKFLOWS_ENFORCE_DENSE_INSTANCE_MASKS", "False")
)

# Upper bound on the vertices of one polygon that Workflows VLM blocks accept
# when decoding an instance-segmentation answer (e.g. `open_ai@v7`). Polygons
# above it are skipped before encoding: the COCO RLE encoder allocates memory
# proportional to the outline length, so a single oversized (looping or
# prompt-injected) model answer could otherwise cost gigabytes. At the
# default, one worst-case polygon on a 4000x3000 image costs ~120 MB and
# ~0.2 s; real outlines stay far below the bound.
WORKFLOWS_VLM_SEGMENTATION_MAX_POLYGON_VERTICES = int(
    os.getenv("WORKFLOWS_VLM_SEGMENTATION_MAX_POLYGON_VERTICES", "500")
)

DOCKER_SOCKET_PATH: Optional[str] = os.getenv("DOCKER_SOCKET_PATH")

ENABLE_WORKFLOWS_PROFILING = str2bool(os.getenv("ENABLE_WORKFLOWS_PROFILING", "False"))
WORKFLOWS_PROFILER_BUFFER_SIZE = int(os.getenv("WORKFLOWS_PROFILER_BUFFER_SIZE", "64"))
# Seconds a stopping InferencePipeline gives workflow blocks to finish (for example a
# video clip recorder muxing pending clips) between `prepare_close()` and `close()`.
WORKFLOWS_BLOCK_CLOSE_DEADLINE_SECONDS = float(
    os.getenv("WORKFLOWS_BLOCK_CLOSE_DEADLINE_SECONDS", "30.0")
)
WORKFLOWS_PROFILING_DIRECTORY = os.getenv(
    "WORKFLOWS_PROFILING_DIRECTORY", "./inference_profiling"
)
WORKFLOWS_DEFINITION_CACHE_EXPIRY = int(
    os.getenv("WORKFLOWS_DEFINITION_CACHE_EXPIRY", 15 * 60)
)
USE_FILE_CACHE_FOR_WORKFLOWS_DEFINITIONS = str2bool(
    os.getenv("USE_FILE_CACHE_FOR_WORKFLOWS_DEFINITIONS", "True")
)
SINGLE_TENANT_WORKFLOW_CACHE = str2bool(
    os.getenv("SINGLE_TENANT_WORKFLOW_CACHE", "False")
)
if OFFLINE_MODE:
    if not USE_FILE_CACHE_FOR_WORKFLOWS_DEFINITIONS:
        warnings.warn(
            "USE_FILE_CACHE_FOR_WORKFLOWS_DEFINITIONS=False is not available "
            "while OFFLINE_MODE is enabled. Forcing the file cache on so "
            "pre-warmed Workflow definitions remain usable.",
            InferenceConfigurationWarning,
            stacklevel=1,
        )
    USE_FILE_CACHE_FOR_WORKFLOWS_DEFINITIONS = True
    SINGLE_TENANT_WORKFLOW_CACHE = True
ALLOW_WORKFLOW_BLOCKS_ACCESSING_LOCAL_STORAGE = str2bool(
    os.getenv("ALLOW_WORKFLOW_BLOCKS_ACCESSING_LOCAL_STORAGE", "True")
)
ALLOW_WORKFLOW_BLOCKS_ACCESSING_ENVIRONMENTAL_VARIABLES = str2bool(
    os.getenv("ALLOW_WORKFLOW_BLOCKS_ACCESSING_ENVIRONMENTAL_VARIABLES", "True")
)
ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM = str2bool(
    os.getenv("ALLOW_LOADING_IMAGES_FROM_LOCAL_FILESYSTEM", "True")
)
# Runtime download of approved (pinned, checksum-verified) Workflows fonts;
# official Docker images bake fonts at build time and set this to False.
ALLOW_WORKFLOWS_FONTS_DOWNLOAD = str2bool(
    os.getenv("ALLOW_WORKFLOWS_FONTS_DOWNLOAD", "True")
)
WORKFLOW_BLOCKS_WRITE_DIRECTORY = os.getenv("WORKFLOW_BLOCKS_WRITE_DIRECTORY")

DEDICATED_DEPLOYMENT_ID = os.getenv("DEDICATED_DEPLOYMENT_ID")

ROBOFLOW_INTERNAL_SERVICE_SECRET = os.getenv("ROBOFLOW_INTERNAL_SERVICE_SECRET")
# Optional secondary value accepted alongside ROBOFLOW_INTERNAL_SERVICE_SECRET
ROBOFLOW_INTERNAL_SERVICE_SECRET_SECONDARY = os.getenv(
    "ROBOFLOW_INTERNAL_SERVICE_SECRET_SECONDARY"
)
if ROBOFLOW_INTERNAL_SERVICE_SECRET_SECONDARY and not ROBOFLOW_INTERNAL_SERVICE_SECRET:
    raise ValueError(
        "ROBOFLOW_INTERNAL_SERVICE_SECRET_SECONDARY is set but "
        "ROBOFLOW_INTERNAL_SERVICE_SECRET is not"
    )
ROBOFLOW_INTERNAL_SERVICE_NAME = os.getenv("ROBOFLOW_INTERNAL_SERVICE_NAME")
ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN = os.getenv(
    "ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN"
) or os.getenv("ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN")

# Preload Models
PRELOAD_MODELS = (
    os.getenv("PRELOAD_MODELS").split(",") if os.getenv("PRELOAD_MODELS") else None
)

# API key used exclusively for model preloading. Use this instead of API_KEY on
# user-facing deployments where setting API_KEY globally would affect per-request
# auth, billing attribution, and model-access fallback behaviour.
# Falls back to API_KEY if not set.
PRELOAD_API_KEY = os.getenv("PRELOAD_API_KEY") or API_KEY

# Models that must always be loaded at startup and never evicted from cache.
# Unlike PRELOAD_MODELS, this bypasses the LAMBDA/GCP_SERVERLESS gate.
# Comma-separated list of model IDs.
PINNED_MODELS = (
    os.getenv("PINNED_MODELS").split(",") if os.getenv("PINNED_MODELS") else None
)

LOAD_ENTERPRISE_BLOCKS = str2bool(os.getenv("LOAD_ENTERPRISE_BLOCKS", "False"))

# Enterprise blocks load through the generic Workflows plugin mechanism. The
# flag is kept for compatibility and expanded here into WORKFLOWS_PLUGINS, which
# blocks_loader.get_plugin_modules() reads from the process environment. This
# module is imported by inference/core/__init__.py before any workflows module
# can load, so the expansion always precedes the first block load.
# The plugin is PREPENDED, not appended: enterprise blocks used to be merged
# into the core list, so `load_workflow_blocks()` yielded core -> enterprise ->
# custom plugins. Appending would reorder that to core -> custom -> enterprise
# for anyone who also sets WORKFLOWS_PLUGINS.
ENTERPRISE_BLOCKS_PLUGIN = "inference.enterprise.workflows.enterprise_blocks.loader"
if LOAD_ENTERPRISE_BLOCKS:
    _workflows_plugins = [
        plugin for plugin in os.getenv("WORKFLOWS_PLUGINS", "").split(",") if plugin
    ]
    if ENTERPRISE_BLOCKS_PLUGIN not in _workflows_plugins:
        os.environ["WORKFLOWS_PLUGINS"] = ",".join(
            [ENTERPRISE_BLOCKS_PLUGIN] + _workflows_plugins
        )

# Listed once, first: the stub loads no blocks but initialises the host in children.
ROBOFLOW_BLOCKS_PLUGIN = "inference.roboflow_workflows_plugin.loader"
_workflows_plugins = [
    plugin
    for plugin in os.getenv("WORKFLOWS_PLUGINS", "").split(",")
    if plugin and plugin != ROBOFLOW_BLOCKS_PLUGIN
]
os.environ["WORKFLOWS_PLUGINS"] = ",".join(
    [ROBOFLOW_BLOCKS_PLUGIN] + _workflows_plugins
)

TRANSIENT_ROBOFLOW_API_ERRORS = set(
    int(e)
    for e in os.getenv("TRANSIENT_ROBOFLOW_API_ERRORS", "").split(",")
    if len(e) > 0
)
RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API = str2bool(
    os.getenv("RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", "False")
)
TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES = int(
    os.getenv("TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES", "3")
)
TRANSIENT_ROBOFLOW_API_ERRORS_RETRY_INTERVAL = int(
    os.getenv("TRANSIENT_ROBOFLOW_API_ERRORS_RETRY_INTERVAL", "1")
)
ROBOFLOW_API_REQUEST_TIMEOUT = os.getenv("ROBOFLOW_API_REQUEST_TIMEOUT", "120")
if ROBOFLOW_API_REQUEST_TIMEOUT:
    ROBOFLOW_API_REQUEST_TIMEOUT = int(ROBOFLOW_API_REQUEST_TIMEOUT)
# Timeout (seconds) of a POST to the Roboflow API proxy (`apiproxy/...`,
# `api-proxy/...`), which waits on a third-party model's answer. Unset, it is
# ROBOFLOW_API_REQUEST_TIMEOUT. A deployment that runs batch jobs on large models
# can wait longer for those answers than for the rest of the Roboflow API.
# Empty or blank, it is unset.
ROBOFLOW_API_PROXY_REQUEST_TIMEOUT = os.getenv(
    "ROBOFLOW_API_PROXY_REQUEST_TIMEOUT", ""
).strip()
ROBOFLOW_API_PROXY_REQUEST_TIMEOUT = (
    int(ROBOFLOW_API_PROXY_REQUEST_TIMEOUT)
    if ROBOFLOW_API_PROXY_REQUEST_TIMEOUT
    else ROBOFLOW_API_REQUEST_TIMEOUT
)


# Control SSL certificate verification for requests to the Roboflow API
# Default is True (verify SSL). Set ROBOFLOW_API_VERIFY_SSL=false to disable in local dev.
ROBOFLOW_API_VERIFY_SSL = str2bool(os.getenv("ROBOFLOW_API_VERIFY_SSL", "True"))

DISK_CACHE_CLEANUP = str2bool(os.getenv("DISK_CACHE_CLEANUP", "True"))
MEMORY_FREE_THRESHOLD = float(
    os.getenv("MEMORY_FREE_THRESHOLD", "0.0")
)  # percentage of free memory, 0 disables memory pressure detection

# Stream manager configuration
try:
    STREAM_MANAGER_MAX_RAM_MB: Optional[float] = abs(
        float(os.getenv("STREAM_MANAGER_MAX_RAM_MB"))
    )
except:
    STREAM_MANAGER_MAX_RAM_MB: Optional[float] = None

try:
    STREAM_MANAGER_RAM_USAGE_QUEUE_SIZE: int = abs(
        int(os.getenv("STREAM_MANAGER_RAM_USAGE_QUEUE_SIZE"))
    )
except:
    STREAM_MANAGER_RAM_USAGE_QUEUE_SIZE = 10

# Upper bound on managed pipeline processes. STREAM_MANAGER_MAX_RAM_MB is unset by default,
# so without this the stream API can be made to spawn processes until the host runs out of
# memory. Never lower than the number of processes the manager pre-loads on start.
STREAM_MANAGER_MAX_ACTIVE_PIPELINES: int = max(
    int(os.getenv("STREAM_MANAGER_MAX_ACTIVE_PIPELINES", "8")),
    STREAM_API_PRELOADED_PROCESSES,
)

# Cache metadata lock timeout in seconds, default is 1.0
CACHE_METADATA_LOCK_TIMEOUT = float(os.getenv("CACHE_METADATA_LOCK_TIMEOUT", 1.0))
MODEL_LOCK_ACQUIRE_TIMEOUT = float(os.getenv("MODEL_LOCK_ACQUIRE_TIMEOUT", "60.0"))
HOT_MODELS_QUEUE_LOCK_ACQUIRE_TIMEOUT = float(
    os.getenv("HOT_MODELS_QUEUE_LOCK_ACQUIRE_TIMEOUT", "5.0")
)

# RFDETR input resolution limit for models loaded through onnx runtime
# 1280 -> ~3.5G
# 1440 -> ~5G
# 1600 -> ~10G
# 2048 -> ~22G
# 0 (or negative) disables the cap — mirrored by inference_models'
# RFDETR_MAX_INPUT_RESOLUTION default so both load paths agree.
_RFDETR_ONNX_MAX_RESOLUTION_RAW = int(os.getenv("RFDETR_ONNX_MAX_RESOLUTION", "1600"))
RFDETR_ONNX_MAX_RESOLUTION = (
    _RFDETR_ONNX_MAX_RESOLUTION_RAW if _RFDETR_ONNX_MAX_RESOLUTION_RAW > 0 else None
)

# Timeout in seconds for resolving asynchronous workflow / RF-DETR stream
# pipeline futures on the main execution path.
WORKFLOWS_ASYNC_FUTURE_RESULT_TIMEOUT = float(
    os.getenv("WORKFLOWS_ASYNC_FUTURE_RESULT_TIMEOUT", "60.0")
)

# Confidence lower bound to prevent OOM when inferring on instance segmentation models
CONFIDENCE_LOWER_BOUND_OOM_PREVENTION = float(
    os.getenv("CONFIDENCE_LOWER_BOUND_OOM_PREVENTION", "0.01")
)

WEBRTC_WORKER_ENABLED: bool = str2bool(os.getenv("WEBRTC_WORKER_ENABLED", "True"))

# Strip quotes from Modal WebRTC worker credentials in case users include them
_webrtc_modal_token_id = os.getenv("WEBRTC_MODAL_TOKEN_ID")
_webrtc_modal_token_secret = os.getenv("WEBRTC_MODAL_TOKEN_SECRET")

# Remove common quote characters that users might accidentally include
WEBRTC_MODAL_TOKEN_ID = (
    _webrtc_modal_token_id.strip("\"'") if _webrtc_modal_token_id else None
)
WEBRTC_MODAL_TOKEN_SECRET = (
    _webrtc_modal_token_secret.strip("\"'") if _webrtc_modal_token_secret else None
)
if OFFLINE_MODE and (WEBRTC_MODAL_TOKEN_ID or WEBRTC_MODAL_TOKEN_SECRET):
    warnings.warn(
        "Modal WebRTC workers are not available while OFFLINE_MODE is enabled. "
        "Forcing local WebRTC worker execution.",
        InferenceConfigurationWarning,
        stacklevel=1,
    )
    WEBRTC_MODAL_TOKEN_ID = None
    WEBRTC_MODAL_TOKEN_SECRET = None
WEBRTC_MODAL_APP_NAME = os.getenv(
    "WEBRTC_MODAL_APP_NAME", f"inference-webrtc-{PROJECT}"
)
# seconds
WEBRTC_MODAL_RESPONSE_TIMEOUT = int(os.getenv("WEBRTC_MODAL_RESPONSE_TIMEOUT", "60"))
# seconds
WEBRTC_MODAL_WATCHDOG_TIMEMOUT = int(os.getenv("WEBRTC_MODAL_WATCHDOG_TIMEMOUT", "60"))
# seconds
WEBRTC_MODAL_FUNCTION_TIME_LIMIT = int(
    os.getenv("WEBRTC_MODAL_FUNCTION_TIME_LIMIT", "3600")
)
# Separate budget for imports, model downloads and compilation before inputs.
WEBRTC_MODAL_FUNCTION_STARTUP_TIMEOUT = int(
    os.getenv("WEBRTC_MODAL_FUNCTION_STARTUP_TIMEOUT", "3600")
)
# seconds
WEBRTC_MODAL_FUNCTION_MAX_TIME_LIMIT = int(
    os.getenv("WEBRTC_MODAL_FUNCTION_MAX_TIME_LIMIT", "604800")  # 7 days
)
# seconds
WEBRTC_MODAL_SHUTDOWN_RESERVE = int(os.getenv("WEBRTC_MODAL_SHUTDOWN_RESERVE", "1"))
WEBRTC_MODAL_FUNCTION_ENABLE_MEMORY_SNAPSHOT = str2bool(
    os.getenv("WEBRTC_MODAL_FUNCTION_ENABLE_MEMORY_SNAPSHOT", "True")
)
# not set (to use CPU), any, or https://modal.com/docs/guide/gpu#specifying-gpu-type
WEBRTC_MODAL_FUNCTION_GPU = os.getenv("WEBRTC_MODAL_FUNCTION_GPU")
try:
    WEBRTC_MODAL_FUNCTION_MAX_INPUTS = int(
        os.getenv("WEBRTC_MODAL_FUNCTION_MAX_INPUTS")
    )
except (ValueError, TypeError):
    WEBRTC_MODAL_FUNCTION_MAX_INPUTS = None
WEBRTC_MODAL_FUNCTION_MIN_CONTAINERS = int(
    os.getenv("WEBRTC_MODAL_FUNCTION_MIN_CONTAINERS", "0")
)
WEBRTC_MODAL_FUNCTION_BUFFER_CONTAINERS = int(
    os.getenv("WEBRTC_MODAL_FUNCTION_BUFFER_CONTAINERS", "0")
)
# seconds
WEBRTC_MODAL_FUNCTION_SCALEDOWN_WINDOW = int(
    os.getenv("WEBRTC_MODAL_FUNCTION_SCALEDOWN_WINDOW", "3")
)
WEBRTC_MODAL_IMAGE_NAME = os.getenv(
    "WEBRTC_MODAL_IMAGE_NAME", "roboflow/roboflow-inference-server-gpu"
)
WEBRTC_MODAL_IMAGE_TAG = os.getenv("WEBRTC_MODAL_IMAGE_TAG")
WEBRTC_MODAL_ROBOFLOW_INTERNAL_SERVICE_NAME = os.getenv(
    "WEBRTC_MODAL_ROBOFLOW_INTERNAL_SERVICE_NAME", "webrtc-modal"
)
WEBRTC_MODAL_RTSP_PLACEHOLDER = os.getenv("WEBRTC_MODAL_RTSP_PLACEHOLDER")
WEBRTC_MODAL_RTSP_PLACEHOLDER_URL = os.getenv("WEBRTC_MODAL_RTSP_PLACEHOLDER_URL")
WEBRTC_MODAL_GCP_SECRET_NAME = os.getenv("WEBRTC_MODAL_GCP_SECRET_NAME")
WEBRTC_MODAL_MODELS_PRELOAD_API_KEY = os.getenv("WEBRTC_MODAL_MODELS_PRELOAD_API_KEY")
WEBRTC_MODAL_PRELOAD_MODELS = os.getenv("WEBRTC_MODAL_PRELOAD_MODELS")
WEBRTC_MODAL_PRELOAD_HF_IDS = os.getenv("WEBRTC_MODAL_PRELOAD_HF_IDS")
try:
    WEBRTC_MODAL_MIN_CPU_CORES = int(os.getenv("WEBRTC_MODAL_MIN_CPU_CORES"))
except (ValueError, TypeError):
    WEBRTC_MODAL_MIN_CPU_CORES = None
try:
    WEBRTC_MODAL_MIN_RAM_MB = int(os.getenv("WEBRTC_MODAL_MIN_RAM_MB"))
except (ValueError, TypeError):
    WEBRTC_MODAL_MIN_RAM_MB = None
WEBRTC_MODAL_PUBLIC_STUN_SERVERS = os.getenv(
    "WEBRTC_MODAL_PUBLIC_STUN_SERVERS",
    (
        ""
        if OFFLINE_MODE
        else "stun:stun.l.google.com:19302,stun:stun1.l.google.com:19302,stun:stun2.l.google.com:19302,stun:stun3.l.google.com:19302,stun:stun4.l.google.com:19302"
    ),
)
if OFFLINE_MODE and WEBRTC_MODAL_PUBLIC_STUN_SERVERS:
    warnings.warn(
        "WEBRTC_MODAL_PUBLIC_STUN_SERVERS is not available while OFFLINE_MODE "
        "is enabled. Ignoring the configured public STUN servers.",
        InferenceConfigurationWarning,
        stacklevel=1,
    )
    WEBRTC_MODAL_PUBLIC_STUN_SERVERS = ""
WEBRTC_MODAL_USAGE_QUOTA_ENABLED = str2bool(
    os.getenv("WEBRTC_MODAL_USAGE_QUOTA_ENABLED", "False")
)

# When enabled, force the Modal region to WEBRTC_MODAL_REQUIRED_REGION regardless of
# the client-requested region (e.g. to enforce EU data residency)
WEBRTC_MODAL_ENFORCE_REGION = str2bool(
    os.getenv("WEBRTC_MODAL_ENFORCE_REGION", "False")
)
WEBRTC_MODAL_REQUIRED_REGION = os.getenv("WEBRTC_MODAL_REQUIRED_REGION")
WEBRTC_MODAL_VOLUME_NAME = os.getenv("WEBRTC_MODAL_VOLUME_NAME", "rfcache")
# Baked into the Modal class decorator at deploy time since with_options cannot set it
WEBRTC_MODAL_ROUTING_REGION = os.getenv("WEBRTC_MODAL_ROUTING_REGION")

#
# Workspace stream quota
#
# Redis-base rate limiting that disables more than N concurrent
# connections from a single workspace
WEBRTC_WORKSPACE_STREAM_QUOTA_ENABLED = str2bool(
    os.getenv("WEBRTC_WORKSPACE_STREAM_QUOTA_ENABLED", "False")
)
WEBRTC_WORKSPACE_STREAM_QUOTA = int(os.getenv("WEBRTC_WORKSPACE_STREAM_QUOTA", "10"))
# TTL in seconds for active stream entries (auto-expire if no explicit cleanup)
WEBRTC_WORKSPACE_STREAM_TTL_SECONDS = int(
    os.getenv("WEBRTC_WORKSPACE_STREAM_TTL_SECONDS", "60")
)
# URL for Modal to send session heartbeats to keep session alive
# Example: "https://serverless.roboflow.com/webrtc/session/heartbeat"
WEBRTC_SESSION_HEARTBEAT_URL = os.getenv(
    "WEBRTC_SESSION_HEARTBEAT_URL",
    None,
)
# How often Modal sends session heartbeats (in seconds)
WEBRTC_SESSION_HEARTBEAT_INTERVAL_SECONDS = int(
    os.getenv("WEBRTC_SESSION_HEARTBEAT_INTERVAL_SECONDS", "30")
)

WEBRTC_DATA_CHANNEL_BUFFER_DRAINING_DELAY = float(
    os.getenv("WEBRTC_DATA_CHANNEL_BUFFER_DRAINING_DELAY", "0.1")
)
WEBRTC_DATA_CHANNEL_BUFFER_SIZE_LIMIT = int(
    os.getenv("WEBRTC_DATA_CHANNEL_BUFFER_SIZE_LIMIT", str(1024 * 1024 * 32))  # 32MB
)

# Maximum number of frames the server is allowed to be ahead of the last client ACK
# when ACK-based pacing is enabled on the WebRTC control datachannel.
#
# Example: if ack=1 and window=4, server may produce/send up to frame 5.
try:
    WEBRTC_DATA_CHANNEL_ACK_WINDOW = int(
        os.getenv("WEBRTC_DATA_CHANNEL_ACK_WINDOW", "1")
    )
except (ValueError, TypeError):
    WEBRTC_DATA_CHANNEL_ACK_WINDOW = 1

if WEBRTC_DATA_CHANNEL_ACK_WINDOW < 0:
    WEBRTC_DATA_CHANNEL_ACK_WINDOW = 0

WEBRTC_GZIP_PREVIEW_FRAME_COMPRESSION = str2bool(
    os.getenv("WEBRTC_GZIP_PREVIEW_FRAME_COMPRESSION", "True")
)

# JPEG quality for WebRTC preview frames
# (1-100, higher means better quality, but larger payload size and we might time out)
WEBRTC_PREVIEW_FRAME_JPEG_QUALITY = int(
    os.getenv("WEBRTC_PREVIEW_FRAME_JPEG_QUALITY", "80")
)

HTTP_API_SHARED_WORKFLOWS_THREAD_POOL_ENABLED = str2bool(
    os.getenv("HTTP_API_SHARED_WORKFLOWS_THREAD_POOL_ENABLED", "True")
)
HTTP_API_SHARED_WORKFLOWS_THREAD_POOL_WORKERS = int(
    os.getenv("HTTP_API_SHARED_WORKFLOWS_THREAD_POOL_WORKERS", "16")
)

# Size of the anyio thread pool serving synchronous HTTP handlers.
# Default is None, which leaves the anyio default (40 threads) untouched.
HTTP_API_THREADPOOL_WORKERS = os.getenv("HTTP_API_THREADPOOL_WORKERS")
if HTTP_API_THREADPOOL_WORKERS:
    HTTP_API_THREADPOOL_WORKERS = int(HTTP_API_THREADPOOL_WORKERS)
else:
    HTTP_API_THREADPOOL_WORKERS = None

# Exact operator-approved OpenAI-compatible base URLs, ignoring trailing slashes.
# "*" allows any destination by default for compatibility; empty blocks all.
OPENAI_COMPATIBLE_ALLOWED_BASE_URLS = {
    url.rstrip("/")
    for url in safe_split_value(
        os.getenv("OPENAI_COMPATIBLE_ALLOWED_BASE_URLS", "*"), strip=True
    )
}

# Workflow block filtering configuration
# Comma-separated list of block type categories to disable (e.g., "sink,model")
WORKFLOW_DISABLED_BLOCK_TYPES = os.getenv("WORKFLOW_DISABLED_BLOCK_TYPES", "")
if WORKFLOW_DISABLED_BLOCK_TYPES:
    WORKFLOW_DISABLED_BLOCK_TYPES = [
        t.strip().lower() for t in WORKFLOW_DISABLED_BLOCK_TYPES.split(",") if t.strip()
    ]
else:
    WORKFLOW_DISABLED_BLOCK_TYPES = []

# Comma-separated list of block identifier patterns to disable
WORKFLOW_DISABLED_BLOCK_PATTERNS = os.getenv("WORKFLOW_DISABLED_BLOCK_PATTERNS", "")
if WORKFLOW_DISABLED_BLOCK_PATTERNS:
    WORKFLOW_DISABLED_BLOCK_PATTERNS = [
        p.strip().lower()
        for p in WORKFLOW_DISABLED_BLOCK_PATTERNS.split(",")
        if p.strip()
    ]
else:
    WORKFLOW_DISABLED_BLOCK_PATTERNS = []

VALID_INFERENCE_MODELS_BACKENDS = {
    "torch",
    "torch-script",
    "onnx",
    "trt",
    "hugging-face",
    "ultralytics",
    "custom",
}
# env variables to control inference-models auto-loader
DISABLED_INFERENCE_MODELS_BACKENDS = os.getenv("DISABLED_INFERENCE_MODELS_BACKENDS")
if DISABLED_INFERENCE_MODELS_BACKENDS is not None:
    DISABLED_INFERENCE_MODELS_BACKENDS = set(
        DISABLED_INFERENCE_MODELS_BACKENDS.split(",")
    )
    if "mediapipe" in DISABLED_INFERENCE_MODELS_BACKENDS:
        warnings.warn(
            "`mediapipe` backend for `inference-models` got deprecated and all remaining left-overs "
            "will be removed end of Q2 2026. Keeping `mediapipe` in the list of `DISABLED_INFERENCE_MODELS_BACKENDS` "
            "will trigger runtime exception causing `inference` to crash. Please adjust your configuration.",
            category=InferenceDeprecationWarning,
            stacklevel=1,
        )
        DISABLED_INFERENCE_MODELS_BACKENDS.discard("mediapipe")
    if any(
        v not in VALID_INFERENCE_MODELS_BACKENDS
        for v in DISABLED_INFERENCE_MODELS_BACKENDS
    ):
        raise ValueError(
            "Invalid value of `DISABLED_INFERENCE_MODELS_BACKENDS` variable - each enlisted backend must "
            f"be within {VALID_INFERENCE_MODELS_BACKENDS}"
        )
else:
    DISABLED_INFERENCE_MODELS_BACKENDS = set()

ENABLE_TENSOR_DATA_REPRESENTATION = (
    str2bool(os.getenv("ENABLE_TENSOR_DATA_REPRESENTATION", "False"))
    and USE_INFERENCE_MODELS
)

# ADAPTIVE buffer filling historically decided drops from rate estimates, and
# every estimate available in VideoSource proved unreliable: the declared source
# fps is nominal (a round 30.0 that a real stream never quite delivers), reader
# pace is capped by whatever the decoder chose to emit, and per-source capacity
# ledgers mis-attribute time under a shared multi-source reader. With this flag
# on, the ADAPTIVE strategies switch to demand-driven backpressure instead: a
# the buffer state becomes the only drop signal. Each ADAPTIVE strategy degrades
# to its plain counterpart: ADAPTIVE_DROP_OLDEST evicts oldest at a full buffer
# (content stays fresh, which staleness-budget consumers depend on) and
# ADAPTIVE_DROP_LATEST skips the decode of frames a full buffer would discard
# anyway. The buffer state is a fact, not an estimate, so there is nothing to
# tune and none of the estimator failure modes can occur. Default mirrors
# ENABLE_TENSOR_DATA_REPRESENTATION so the established numpy path stays
# bit-for-bit unchanged; numpy deployments opt in by setting the variable
# explicitly to True.
DEFAULT_ADAPTIVE_MODE_BACKPRESSURE = str2bool(
    os.getenv(
        "VIDEO_SOURCE_ADAPTIVE_BACKPRESSURE",
        str(ENABLE_TENSOR_DATA_REPRESENTATION),
    )
)


# Diagnostic mode for the tensor visualisation painters' overlap resolver:
# before the winner-color gather, synchronise and verify that every scatter
# index and every resolved owner is in range, raising a detailed Python error
# (routed to the sv fallback) instead of letting an out-of-range index become
# an asynchronous CUDA device assert that kills the process with SIGABRT and
# no traceback. Costs one device sync per overlapping frame — off by default.
WORKFLOWS_TENSOR_VISUALISATION_VALIDATE_OWNERS = str2bool(
    os.getenv("WORKFLOWS_TENSOR_VISUALISATION_VALIDATE_OWNERS", "False")
)

WORKFLOWS_IMAGE_TENSOR_DEVICE_STR: Optional[str] = os.getenv(
    "WORKFLOWS_IMAGE_TENSOR_DEVICE"
)
# `torch` is an OPTIONAL dependency: the slim `inference-core` artifact ships
# without it, and `import inference.core.env` must succeed when torch is ABSENT.
# Only the tensor-native path (ENABLE_TENSOR_DATA_REPRESENTATION on) needs a torch
# device, so both the import and the device materialisation are deferred behind
# the flag AND guarded on torch's presence — this code never touches torch when
# the flag is off or torch is missing. Every consumer of this value is a
# tensor-only (flag-on) code path, so leaving it ``None`` off-flag is safe.
WORKFLOWS_IMAGE_TENSOR_DEVICE = None
if ENABLE_TENSOR_DATA_REPRESENTATION:
    try:
        import torch

        if WORKFLOWS_IMAGE_TENSOR_DEVICE_STR is None:
            WORKFLOWS_IMAGE_TENSOR_DEVICE_STR = (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        WORKFLOWS_IMAGE_TENSOR_DEVICE = torch.device(WORKFLOWS_IMAGE_TENSOR_DEVICE_STR)
    except ImportError:
        # Flag on but torch not installed: keep env import working; the tensor
        # path surfaces a targeted error when it actually tries to use a device.
        pass

# VideoSource decode-buffer depth. 64 buffered frames is a sane host-RAM
# default, but under ENABLE_TENSOR_DATA_REPRESENTATION the hardware decoders
# emit CLONED GPU tensors (dgpu/jetson producers), so every buffered 1080p RGB
# frame holds ~6 MB of VRAM (~25 MB at 4K): a 64-deep queue costs ~0.4 GB per
# 1080p stream (~1.6 GB at 4K) before any model allocates, multiplied across
# sources. Default to a shallow queue when the flag is on; an explicit
# VIDEO_SOURCE_BUFFER_SIZE always wins.
DEFAULT_BUFFER_SIZE = int(
    os.getenv(
        "VIDEO_SOURCE_BUFFER_SIZE",
        "8" if ENABLE_TENSOR_DATA_REPRESENTATION else "64",
    )
)

# Instance-mask carrier for the tensor-native SAM video-tracker blocks
# ("rle" = compact COCO RLE, "dense" = boolean torch tensors). This is an
# execution-level flag, NOT a block manifest field (manifests stay identical
# across the flag swap); GCP_SERVERLESS forces "rle" at run time regardless.
WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION = (
    os.getenv("WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION", "rle").strip().lower()
)
if WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION not in {"rle", "dense"}:
    warnings.warn(
        "Invalid value of `WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION` variable: "
        f"{WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION!r} - allowed values are 'rle' "
        "and 'dense'. Falling back to 'rle'."
    )
    WORKFLOWS_SAM_VIDEO_MASK_REPRESENTATION = "rle"

# Per-model overrides of `inference-models` auto-negotiation - JSON object mapping model ID
# (or alias) into parameters to apply, for example:
# {"yolov8n-640": {"backend": ["onnx"]}, "my-project/3": {"model_package_id": "abc"}}
# Supported parameters: `backend`, `quantization`, `model_package_id`. Invalid value stops
# the server at start, and so do two keys which name the same model with parameters of
# different meaning. Precedence, weakest first: server-wide defaults (including
# `DISABLED_INFERENCE_MODELS_BACKENDS`), this variable, explicit arguments of a model load.
# An override `backend` is used even if that backend is listed in
# `DISABLED_INFERENCE_MODELS_BACKENDS`. A `model_package_id` override loads exactly that
# package; `backend`, `quantization` and `DISABLED_INFERENCE_MODELS_BACKENDS` are not
# checked against it.
# Keys for Perception Encoder must use `perception-encoder/...` - the `perception_encoder/`
# prefix is renamed in the adapter, not through the alias table.
MODELS_AUTO_NEGOTIATION_OVERRIDES = {}
if os.getenv("MODELS_AUTO_NEGOTIATION_OVERRIDES"):
    # Imported only on demand - validation needs `inference-models` enums. Must stay the last
    # statement of this module: the parser imports `inference.models`, which imports this module.
    from inference.core.utils.auto_negotiation_overrides import (
        parse_models_auto_negotiation_overrides,
    )

    MODELS_AUTO_NEGOTIATION_OVERRIDES = parse_models_auto_negotiation_overrides(
        value=os.environ["MODELS_AUTO_NEGOTIATION_OVERRIDES"]
    )
