import asyncio
import base64
import concurrent
import logging
import os
import re
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from threading import Lock, Thread
from time import sleep
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union
from uuid import uuid4

import asgi_correlation_id
import requests
import uvicorn
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    HTTPException,
    Path,
    Query,
    Request,
)
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi_cprofile.profiler import CProfileMiddleware
from pydantic import ValidationError
from roboflow_workflows.execution_engine.introspection.workload_entities import (
    WorkflowIntrospection,
)
from starlette.datastructures import UploadFile
from starlette.middleware.base import BaseHTTPMiddleware

from inference.core import logger
from inference.core.constants import (
    MODEL_COLD_START_COUNT_HEADER,
    MODEL_COLD_START_HEADER,
    MODEL_ID_HEADER,
    MODEL_LOAD_DETAILS_HEADER,
    MODEL_LOAD_TIME_HEADER,
    PROCESSING_TIME_HEADER,
    TRACE_ID_HEADER,
    WORKFLOW_ID_HEADER,
    WORKSPACE_ID_HEADER,
)
from inference.core.devices.utils import GLOBAL_INFERENCE_SERVER_ID
from inference.core.entities.requests.action_recognition import (
    ActionRecognitionInferenceRequest,
    InferenceRequestVideo,
)
from inference.core.entities.requests.clip import (
    ClipCompareRequest,
    ClipImageEmbeddingRequest,
    ClipTextEmbeddingRequest,
)
from inference.core.entities.requests.doctr import DoctrOCRInferenceRequest
from inference.core.entities.requests.easy_ocr import EasyOCRInferenceRequest
from inference.core.entities.requests.embeddings import ImageEmbeddingRequest
from inference.core.entities.requests.groundingdino import GroundingDINOInferenceRequest
from inference.core.entities.requests.inference import (
    ClassificationInferenceRequest,
    DepthEstimationRequest,
    InferenceRequest,
    InferenceRequestImage,
    InstanceSegmentationInferenceRequest,
    KeypointsDetectionInferenceRequest,
    LMMInferenceRequest,
    ObjectDetectionInferenceRequest,
    OrientedObjectDetectionInferenceRequest,
    SemanticSegmentationInferenceRequest,
    ensure_wire_safe_mask_format,
)
from inference.core.entities.requests.owlv2 import (
    OwlV2InferenceRequest,
    OwlV2TextInferenceRequest,
)
from inference.core.entities.requests.perception_encoder import (
    PerceptionEncoderCompareRequest,
    PerceptionEncoderImageEmbeddingRequest,
    PerceptionEncoderTextEmbeddingRequest,
)
from inference.core.entities.requests.pp_ocr import PPOCRInferenceRequest
from inference.core.entities.requests.sam import (
    SamEmbeddingRequest,
    SamSegmentationRequest,
)
from inference.core.entities.requests.sam2 import (
    Sam2EmbeddingRequest,
    Sam2SegmentationRequest,
)
from inference.core.entities.requests.sam3 import Sam3SegmentationRequest
from inference.core.entities.requests.sam3_3d import Sam3_3D_Objects_InferenceRequest
from inference.core.entities.requests.server_state import (
    AddModelRequest,
    ClearModelRequest,
)
from inference.core.entities.requests.trocr import TrOCRInferenceRequest
from inference.core.entities.requests.workflows import (
    DescribeBlocksRequest,
    PredefinedWorkflowDescribeInterfaceRequest,
    PredefinedWorkflowDescribeWorkloadRequest,
    PredefinedWorkflowInferenceRequest,
    WorkflowInferenceRequest,
    WorkflowSpecificationDescribeInterfaceRequest,
    WorkflowSpecificationDescribeWorkloadRequest,
    WorkflowSpecificationInferenceRequest,
)
from inference.core.entities.requests.yolo_world import YOLOWorldInferenceRequest
from inference.core.entities.responses.action_recognition import (
    ActionRecognitionInferenceResponse,
)
from inference.core.entities.responses.clip import (
    ClipCompareResponse,
    ClipEmbeddingResponse,
)
from inference.core.entities.responses.embeddings import ImageEmbeddingResponse
from inference.core.entities.responses.inference import (
    AnomalyDetectionResponse,
    ClassificationInferenceResponse,
    DepthEstimationResponse,
    InferenceResponse,
    InstanceSegmentationInferenceResponse,
    KeypointsDetectionInferenceResponse,
    LMMInferenceResponse,
    MultiLabelClassificationInferenceResponse,
    ObjectDetectionInferenceResponse,
    OrientedObjectDetectionInferenceResponse,
    SemanticSegmentationInferenceResponse,
    StubResponse,
)
from inference.core.entities.responses.notebooks import NotebookStartResponse
from inference.core.entities.responses.ocr import OCRInferenceResponse
from inference.core.entities.responses.perception_encoder import (
    PerceptionEncoderCompareResponse,
    PerceptionEncoderEmbeddingResponse,
)
from inference.core.entities.responses.sam import (
    SamEmbeddingResponse,
    SamSegmentationResponse,
)
from inference.core.entities.responses.sam2 import (
    Sam2EmbeddingResponse,
    Sam2SegmentationResponse,
)
from inference.core.entities.responses.sam3 import (
    Sam3EmbeddingResponse,
    Sam3SegmentationResponse,
)
from inference.core.entities.responses.secure_gateway import SecureGatewayHealthResponse
from inference.core.entities.responses.server_state import (
    ModelsDescriptions,
    ServerVersionInfo,
)
from inference.core.entities.responses.workflows import (
    DescribeInterfaceResponse,
    ExecutionEngineVersions,
    WorkflowInferenceResponse,
    WorkflowsBlocksDescription,
    WorkflowsBlocksSchemaDescription,
    WorkflowValidationStatus,
)
from inference.core.env import (
    ACTION_RECOGNITION_ENABLED,
    ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS,
    ALLOW_ORIGINS,
    API_BASE_URL,
    API_LOGGING_ENABLED,
    BUILDER_ORIGIN,
    CONCURRENT_INFERENCE_REQUESTS_QUEUE_TIMEOUT,
    CONFIDENCE_LOWER_BOUND_OOM_PREVENTION,
    CORE_MODEL_CLIP_ENABLED,
    CORE_MODEL_DOCTR_ENABLED,
    CORE_MODEL_EASYOCR_ENABLED,
    CORE_MODEL_GAZE_ENABLED,
    CORE_MODEL_GROUNDINGDINO_ENABLED,
    CORE_MODEL_OWLV2_ENABLED,
    CORE_MODEL_PE_ENABLED,
    CORE_MODEL_PPOCR_ENABLED,
    CORE_MODEL_SAM2_ENABLED,
    CORE_MODEL_SAM3_ENABLED,
    CORE_MODEL_SAM_ENABLED,
    CORE_MODEL_TROCR_ENABLED,
    CORE_MODEL_YOLO_WORLD_ENABLED,
    CORE_MODELS_ENABLED,
    CORRELATION_ID_HEADER,
    CUDA_MEMORY_RECLAMATION_WATCHDOG_INTERVAL_SECONDS,
    DEDICATED_DEPLOYMENT_WORKSPACE_URL,
    DEPTH_ESTIMATION_ENABLED,
    DISABLE_WORKFLOW_ENDPOINTS,
    DISABLE_WORKFLOW_WORKLOAD_ENDPOINTS,
    DOCKER_SOCKET_PATH,
    ENABLE_BUILDER,
    ENABLE_CUDA_MEMORY_RECLAMATION_WATCHDOG,
    ENABLE_DASHBOARD,
    ENABLE_STREAM_API,
    ENABLE_WORKFLOWS_PROFILING,
    GCP_SERVERLESS,
    GET_MODEL_REGISTRY_ENABLED,
    HTTP_API_SHARED_WORKFLOWS_THREAD_POOL_ENABLED,
    HTTP_API_SHARED_WORKFLOWS_THREAD_POOL_WORKERS,
    HTTP_API_THREADPOOL_WORKERS,
    INFERENCE_MODELS_CACHE_WATCHDOG_INTERVAL_MINUTES,
    LAMBDA,
    LEGACY_ROUTE_ENABLED,
    LMM_ENABLED,
    MAX_CONCURRENT_INFERENCE_REQUESTS,
    MAX_INFERENCE_MODELS_CACHE_SIZE_MB,
    METRICS_ENABLED,
    MOONDREAM2_ENABLED,
    NOTEBOOK_ENABLED,
    NOTEBOOK_PASSWORD,
    NOTEBOOK_PORT,
    OFFLINE_MODE,
    OTEL_TRACING_ENABLED,
    PINNED_MODELS,
    PRELOAD_API_KEY,
    PRELOAD_MODELS,
    PROFILE,
    ROBOFLOW_API_VERIFY_SSL,
    ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN,
    ROBOFLOW_INTERNAL_SERVICE_NAME,
    ROBOFLOW_INTERNAL_SERVICE_SECRET,
    SAM3_3D_OBJECTS_ENABLED,
    SAM3_EXEC_MODE,
    SAM3_FINE_TUNED_MODELS_ENABLED,
    SECURE_GATEWAY_HEALTH_CHECK_TIMEOUT,
    SECURE_GATEWAY_HEALTH_ENDPOINT_ENABLED,
    SERVERLESS_IMAGE_EMBEDDINGS_ENDPOINT_ENABLED,
    SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE,
    STRUCTURED_API_LOGGING,
    USE_INFERENCE_MODELS,
    WEBRTC_MODAL_TOKEN_ID,
    WEBRTC_MODAL_TOKEN_SECRET,
    WEBRTC_WORKER_ENABLED,
    WEBRTC_WORKSPACE_STREAM_QUOTA_ENABLED,
    WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE,
    WORKFLOWS_MAX_CONCURRENT_STEPS,
    WORKFLOWS_PROFILER_BUFFER_SIZE,
    WORKFLOWS_STEP_EXECUTION_MODE,
    WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT,
)
from inference.core.exceptions import (
    FINE_TUNED_SAM3_DEPLOYMENT_ERROR,
    ContentTypeInvalid,
    ContentTypeMissing,
    FeatureDeprecatedError,
    InputImageLoadError,
    MissingApiKeyError,
    MissingServiceSecretError,
    ModelDeploymentNotSupportedError,
    PayloadTooLargeError,
    RequestDataContradiction,
    RoboflowAPINotAuthorizedError,
    RoboflowAPINotNotFoundError,
    WebRTCConfigurationError,
    WorkspaceLoadError,
)
from inference.core.interfaces.base import BaseInterface
from inference.core.interfaces.http.api_key_resolution import (
    api_key_fallback,
    api_key_override,
    extract_api_key_from_headers,
    header_api_key,
)
from inference.core.interfaces.http.dependencies import (
    parse_body_content_for_legacy_request_handler,
)
from inference.core.interfaces.http.error_handlers import (
    API_KEY_CHECK_FAILED_ERRORS,
    api_key_check_failed_response,
    model_call_server_error_status,
    with_route_exceptions,
    with_route_exceptions_async,
)
from inference.core.interfaces.http.handlers.secure_gateway import (
    probe_secure_gateway_health,
)
from inference.core.interfaces.http.handlers.workflows import (
    filter_out_unwanted_workflow_outputs,
    handle_describe_workflow_workload,
    handle_describe_workflows_blocks_request,
    handle_describe_workflows_interface,
    schedule_execution_engine_close,
)
from inference.core.interfaces.http.middlewares.concurrency_limit import (
    ConcurrencyLimitMiddleware,
)
from inference.core.interfaces.http.middlewares.cors import PathAwareCORSMiddleware
from inference.core.interfaces.http.middlewares.gzip import gzip_response_if_requested
from inference.core.interfaces.http.orjson_utils import (
    orjson_response,
    orjson_response_keeping_parent_id,
)
from inference.core.interfaces.http.request_metrics import (
    REMOTE_PROCESSING_TIME_HEADER,
    REMOTE_PROCESSING_TIMES_HEADER,
    GCPServerlessMiddleware,
    build_model_response_headers,
)
from inference.core.interfaces.http.video_processing import (
    infer_action_recognition_request,
)
from inference.core.interfaces.http.workflow_dispatch import (
    has_workflow_credential,
    inspect_dispatch_body,
    resolve_dispatch,
)
from inference.core.interfaces.roboflow_platform_client import (
    install_workflows_platform_bindings,
)
from inference.core.interfaces.stream_manager.api.entities import (
    CommandContext,
    CommandResponse,
    ConsumePipelineResponse,
    InferencePipelineStatusResponse,
    InitializeWebRTCPipelineResponse,
    InitializeWebRTCResponse,
    ListPipelinesResponse,
)
from inference.core.interfaces.stream_manager.api.stream_manager_client import (
    StreamManagerClient,
)
from inference.core.interfaces.stream_manager.manager_app.entities import (
    ConsumeResultsPayload,
    InitialisePipelinePayload,
    InitialiseWebRTCPipelinePayload,
    OperationStatus,
)
from inference.core.interfaces.webrtc_worker import start_worker
from inference.core.interfaces.webrtc_worker.entities import (
    WebRTCSessionHeartbeatRequest,
    WebRTCWorkerRequest,
    WebRTCWorkerResult,
)
from inference.core.interfaces.webrtc_worker.utils import (
    deregister_webrtc_session,
    refresh_webrtc_session,
)
from inference.core.interfaces.workflows_configuration import (
    server_workflows_configuration,
)
from inference.core.interfaces.workflows_execution_observer import (
    UsageTrackingExecutionObserver,
)
from inference.core.interfaces.workflows_image_codec import bind_image_codec
from inference.core.interfaces.workflows_step_error_handlers import (
    resolve_step_error_handler,
)
from inference.core.managers.base import ModelManager
from inference.core.managers.cuda_memory_watchdog import CudaMemoryReclamationWatchdog
from inference.core.managers.inference_models_cache_watchdog import (
    InferenceModelsCacheWatchdog,
)
from inference.core.managers.metrics import get_container_stats
from inference.core.managers.model_load_collector import (
    ModelLoadCollector,
    RequestModelIds,
    body_routed_request_path,
    current_request_path,
    model_load_info,
    request_model_ids,
    request_workflow_id,
)
from inference.core.managers.prometheus import InferenceInstrumentator
from inference.core.models.embeddings import IMAGE_EMBEDDINGS, model_cache_key
from inference.core.roboflow_api import (
    assume_identity_authorised_workspace_db_id,
    build_roboflow_api_headers,
    get_roboflow_workspace,
    get_roboflow_workspace_async,
    get_serverless_usage_check_async,
    get_workflow_dispatch_authorization,
    get_workflow_specification,
    post_to_roboflow_api,
    service_secret_is_valid,
    workspace_db_id_is_valid,
    workspace_id_is_valid,
)
from inference.core.telemetry import (
    get_trace_id,
    record_error,
    setup_telemetry,
    shutdown_telemetry,
    start_span,
)
from inference.core.utils.container import is_docker_socket_mounted
from inference.core.utils.depth_encoding import (
    DEPTH_MAP_FORMAT_JSON,
    DEPTH_MAP_FORMAT_PNG8,
    encode_normalized_depth_to_png8,
    encode_normalized_depth_to_png16,
)
from inference.core.utils.notebooks import start_notebook
from inference.core.utils.requests import (
    _redact_credentials,
    api_key_safe_raise_for_status,
    deduct_api_key_from_string,
)
from inference.core.utils.url_utils import get_secure_gateway_base_url, wrap_url
from inference.core.workflow_credentials import (
    WorkflowSegmentationError,
    is_workflow_grant,
    segmentation_payload,
)
from inference.core.workflows.core_steps.common.entities import StepExecutionMode
from inference.core.workflows.errors import (
    WorkflowBlockError,
    WorkflowError,
    WorkflowSyntaxError,
)
from inference.core.workflows.execution_engine.core import (
    ExecutionEngine,
    get_available_versions,
)
from inference.core.workflows.execution_engine.entities.base import OutputDefinition
from inference.core.workflows.execution_engine.introspection.blocks_loader import (
    load_workflow_blocks,
)
from inference.core.workflows.execution_engine.profiling.core import (
    BaseWorkflowsProfiler,
    NullWorkflowsProfiler,
    WorkflowsProfiler,
)
from inference.core.workflows.execution_engine.v1.compiler.syntactic_parser import (
    get_workflow_schema as build_workflow_blocks_schema,
)
from inference.core.workflows.execution_engine.v1.compiler.syntactic_parser import (
    parse_workflow_definition,
)
from inference.core.workflows.execution_engine.v1.dynamic_blocks.debug_logs import (
    register_debug_session,
)
from inference.models.aliases import resolve_roboflow_model_alias
from inference.usage_tracking.collector import usage_collector
from inference.usage_tracking.decorator_helpers import (
    non_billable_intent_is_authenticated,
    request_billing_context_query,
    usage_failure_status,
)

if LAMBDA and not OFFLINE_MODE:
    from inference.core.usage import trackUsage

import time

from inference.core.interfaces.workflows_models_provider import (
    ModelManagerModelsProvider,
)
from inference.core.roboflow_api import ModelEndpointType
from inference.core.version import __version__
from inference_sdk.http.entities import Confidence

try:
    from inference_sdk.config import EXECUTION_ID_HEADER, execution_id
except ImportError:
    EXECUTION_ID_HEADER = None
    execution_id = None


def get_content_type(request: Request) -> str:
    content_type = request.headers.get("content-type", "")
    return content_type.split(";")[0].strip()


class LambdaMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        logger.info("Lambda is terminating, handle unsent usage payloads.")
        await usage_collector.async_push_usage_payloads()
        return response


AUTH_CACHE_TTL_SECONDS = 3600
SHORT_AUTH_CACHE_TTL_SECONDS = 60
REQUEST_RECEIVED_LOG_MESSAGE = "Request received"
# Probe/health endpoints whose access-log lines are demoted to DEBUG.
HEALTH_CHECK_LOG_PATHS = frozenset(
    {
        "/",
        "/info",
        "/healthz",
        "/ready",
        "/readiness",
        "/live",
        "/liveness",
        "/secure-gateway/health",
    }
)


if (
    ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS
    and WORKFLOWS_CUSTOM_PYTHON_EXECUTION_MODE == "local"
    and not (
        WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT
        or DEDICATED_DEPLOYMENT_WORKSPACE_URL
    )
):
    # Logged rather than raised as a warning, because INFERENCE_WARNINGS_DISABLED must not
    # be able to silence a security notice.
    logger.warning(
        "SECURITY: this server accepts requests without authentication and runs Workflows Custom Python "
        "blocks in its own process (ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS=True), so any client that can "
        "reach it can execute arbitrary code on this host. This is safe only while the server is reachable "
        "from trusted clients alone. Set ALLOW_CUSTOM_PYTHON_EXECUTION_IN_WORKFLOWS=False if you do not need "
        "custom Python, and set WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT (or put your own authentication "
        "in front of the server) if it is reachable from other machines. See "
        "https://docs.roboflow.com/deployment/self-hosted/inference-server/configuration/security"
    )


@dataclass(frozen=True)
class AuthorizationCacheEntry:
    expires_at: float
    workspace_id: Optional[str]
    workspace_db_id: Optional[str] = None
    status_code: int = 200
    message: Optional[str] = None


AuthorizationCacheKey = Tuple[str, bool]


def _get_request_param(
    req_params,
    json_params: Dict[str, Any],
    key: str,
) -> Optional[Any]:
    return json_params.get(key, req_params.get(key))


def _segmentation_refused(error: requests.HTTPError) -> None:
    """Preserve the status without forwarding the upstream body to the caller.

    Args:
        error: Refusal returned to a direct SAM3 route.

    Raises:
        WorkflowSegmentationError: A safe failure for the direct HTTP caller.
    """
    raise WorkflowSegmentationError(error.response.status_code) from None


# Workflow blocks use the platform client's typed authorization exceptions.
# Only direct SAM3 routes translate the response to a public HTTP status here.
_SEGMENTATION_REFUSALS = {
    status: _segmentation_refused for status in (400, 401, 402, 403, 404, 423, 429)
}


def _is_non_billable_internal_request(
    req_params,
    json_params: Dict[str, Any],
) -> bool:
    countinference = _get_request_param(
        req_params=req_params,
        json_params=json_params,
        key="countinference",
    )
    service_secret = _get_request_param(
        req_params=req_params, json_params=json_params, key="service_secret"
    )
    return non_billable_intent_is_authenticated(countinference, service_secret)


def _set_request_header(request: Request, header_name: str, header_value: str) -> None:
    header_key = header_name.lower().encode("latin-1")
    raw_headers = list(request.scope.get("headers", []))
    raw_headers = [(key, value) for key, value in raw_headers if key != header_key]
    raw_headers.append((header_key, header_value.encode("latin-1")))
    request.scope["headers"] = raw_headers


def _set_optional_context_var(context_var: Optional[Any], value: Optional[str]) -> None:
    if context_var is None or value is None:
        return
    try:
        context_var.set(value)
    except Exception:
        pass


def _prepare_serverless_observability_context(
    request: Request,
) -> Tuple[str, Optional[str]]:
    request_id = request.headers.get(CORRELATION_ID_HEADER) or uuid4().hex
    _set_request_header(
        request=request, header_name=CORRELATION_ID_HEADER, header_value=request_id
    )
    correlation_context_var = getattr(asgi_correlation_id, "correlation_id", None)
    _set_optional_context_var(correlation_context_var, request_id)
    execution_id_value = None
    if EXECUTION_ID_HEADER is not None:
        execution_id_value = request.headers.get(EXECUTION_ID_HEADER)
        if not execution_id_value:
            execution_id_value = f"{time.time_ns()}_{uuid4().hex[:4]}"
        _set_request_header(
            request=request,
            header_name=EXECUTION_ID_HEADER,
            header_value=execution_id_value,
        )
        _set_optional_context_var(execution_id, execution_id_value)
    return request_id, execution_id_value


def _attach_observability_headers_to_early_response(
    response: Response,
    request_id: str,
    execution_id_value: Optional[str],
    processing_time: float,
    workspace_id: Optional[str] = None,
) -> None:
    response.headers[CORRELATION_ID_HEADER] = request_id
    response.headers[PROCESSING_TIME_HEADER] = str(processing_time)
    if workspace_id_is_valid(workspace_id):
        response.headers[WORKSPACE_ID_HEADER] = workspace_id
    if EXECUTION_ID_HEADER is not None and execution_id_value is not None:
        response.headers[EXECUTION_ID_HEADER] = execution_id_value
    trace_id = get_trace_id()
    if trace_id is not None:
        response.headers[TRACE_ID_HEADER] = trace_id


async def _call_next_with_assume_identity_authorised_workspace_db_id(
    request: Request, call_next, workspace_db_id: Optional[str]
) -> Response:
    if not workspace_db_id_is_valid(workspace_db_id):
        return await call_next(request)
    token = assume_identity_authorised_workspace_db_id.set(workspace_db_id)
    try:
        return await call_next(request)
    finally:
        assume_identity_authorised_workspace_db_id.reset(token)


def _log_serverless_authorization_denial(
    request: Request,
    status_code: int,
    message: str,
    request_id: str,
    execution_id_value: Optional[str],
    workspace_id: Optional[str],
    cache_hit: bool,
) -> None:
    if not API_LOGGING_ENABLED:
        return
    log_fields = {
        "method": request.method,
        "path": request.url.path,
        "status_code": status_code,
        "denial_message": message,
        "request_id": request_id,
        "cache_hit": cache_hit,
    }
    if execution_id_value is not None:
        log_fields["execution_id"] = execution_id_value
    if workspace_id is not None:
        log_fields["workspace_id"] = workspace_id
    logger.info("Serverless authorization denied", **log_fields)


def _log_serverless_request_received(
    request: Request,
    request_id: str,
    execution_id_value: Optional[str],
) -> None:
    if not API_LOGGING_ENABLED:
        return
    log_fields = {
        "method": request.method,
        "path": request.url.path,
        "request_id": request_id,
    }
    if execution_id_value is not None:
        log_fields["execution_id"] = execution_id_value
    # Debug: one INFO line per request doubles serverless log volume; the
    # structured access log already records every request with the same ids.
    logger.debug(REQUEST_RECEIVED_LOG_MESSAGE, **log_fields)


def _parse_legacy_class_filter(class_filter: Optional[str]) -> Optional[List[str]]:
    """Read the comma separated class list the legacy route carries."""
    if not class_filter:
        return None
    classes = [entry.strip() for entry in class_filter.split(",") if entry.strip()]
    return classes or None


class HttpInterface(BaseInterface):
    """Roboflow defined HTTP interface for a general-purpose inference server.

    This class sets up the FastAPI application and adds necessary middleware,
    as well as initializes the model manager and model registry for the inference server.

    Attributes:
        app (FastAPI): The FastAPI application instance.
        model_manager (ModelManager): The manager for handling different models.
    """

    def __init__(
        self,
        model_manager: ModelManager,
        root_path: Optional[str] = None,
    ):
        """
        Initializes the HttpInterface with given model manager and model registry.

        Args:
            model_manager (ModelManager): The manager for handling different models.
            root_path (Optional[str]): The root path for the FastAPI application.

        Description:
            Deploy Roboflow trained models to nearly any compute environment!
        """

        if OFFLINE_MODE and (LAMBDA or GCP_SERVERLESS):
            raise RuntimeError(
                "OFFLINE_MODE is not supported together with LAMBDA / "
                "GCP_SERVERLESS deployments because authentication and usage "
                "accounting require API connectivity."
            )
        if OFFLINE_MODE and (
            DEDICATED_DEPLOYMENT_WORKSPACE_URL
            or WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT
        ):
            raise RuntimeError(
                "OFFLINE_MODE is not supported together with dedicated or "
                "workspace-whitelist authentication because API keys cannot be "
                "mapped to workspaces without API connectivity."
            )

        description = "Roboflow inference server"

        app = FastAPI(
            title="Roboflow Inference Server",
            description=description,
            version=__version__,
            terms_of_service="https://roboflow.com/terms",
            contact={
                "name": "Roboflow Inc.",
                "url": "https://roboflow.com/contact",
                "email": "help@roboflow.com",
            },
            license_info={
                "name": "Apache 2.0",
                "url": "https://www.apache.org/licenses/LICENSE-2.0.html",
            },
            root_path=root_path,
        )
        # Ensure in-memory logging is initialized as early as possible for all runtimes
        try:
            from inference.core.logging.memory_handler import setup_memory_logging

            setup_memory_logging()
        except Exception:
            pass

        app.mount(
            "/static",
            StaticFiles(directory="./inference/landing/out/static", html=True),
            name="static",
        )
        app.mount(
            "/_next/static",
            StaticFiles(directory="./inference/landing/out/_next/static", html=True),
            name="_next_static",
        )

        # OpenTelemetry: must be set up before any middleware is added
        # so the FastAPI instrumentor wraps at the outermost ASGI layer.
        if OTEL_TRACING_ENABLED:
            setup_telemetry(app)

        @app.middleware("http")
        async def set_request_path_context(request: Request, call_next):
            # CVE-2026-48710: prefer the raw ASGI scope path over
            # request.url.path. This ContextVar feeds downstream registry
            # metadata (_model_request_paths in ModelManagerBase), so a
            # Host-poisoned path would surface in model-info responses.
            token = current_request_path.set(request.scope["path"])
            # Usage tracking reads the batch rate from here on handlers that
            # do not bind `request`; it is trusted only with a valid secret.
            billing_token = request_billing_context_query.set(
                request.query_params.get("billing_context")
            )
            try:
                return await call_next(request)
            finally:
                request_billing_context_query.reset(billing_token)
                current_request_path.reset(token)

        @app.on_event("shutdown")
        async def on_shutdown():
            logger.info("Shutting down %s", description)
            await usage_collector.async_push_usage_payloads()
            if OTEL_TRACING_ENABLED:
                shutdown_telemetry()
            if self.cuda_memory_reclamation_daemon is not None:
                self.cuda_memory_reclamation_daemon.stop()

        if LAMBDA:
            app.add_middleware(LambdaMiddleware)
        if GCP_SERVERLESS:
            app.add_middleware(GCPServerlessMiddleware)

        if len(ALLOW_ORIGINS) > 0:
            # Add CORS Middleware (but not for /build**, which is controlled separately)
            app.add_middleware(
                PathAwareCORSMiddleware,
                match_paths=r"^(?!/build).*",
                allow_origins=ALLOW_ORIGINS,
                allow_credentials=True,
                allow_methods=["*"],
                allow_headers=["*"],
                expose_headers=[
                    PROCESSING_TIME_HEADER,
                    REMOTE_PROCESSING_TIME_HEADER,
                    REMOTE_PROCESSING_TIMES_HEADER,
                    MODEL_COLD_START_HEADER,
                    MODEL_COLD_START_COUNT_HEADER,
                    MODEL_LOAD_TIME_HEADER,
                    MODEL_LOAD_DETAILS_HEADER,
                    MODEL_ID_HEADER,
                    WORKFLOW_ID_HEADER,
                    WORKSPACE_ID_HEADER,
                    TRACE_ID_HEADER,
                ]
                + ([EXECUTION_ID_HEADER] if EXECUTION_ID_HEADER is not None else [])
                + ["traceparent", "tracestate"],
            )

        # Optionally add middleware for profiling the FastAPI server and underlying inference API code
        if PROFILE:
            app.add_middleware(
                CProfileMiddleware,
                enable=True,
                server_app=app,
                filename="/profile/output.pstats",
                strip_dirs=False,
                sort_by="cumulative",
            )
        if API_LOGGING_ENABLED:
            app.add_middleware(
                asgi_correlation_id.CorrelationIdMiddleware,
                header_name=CORRELATION_ID_HEADER,
                update_request_header=True,
                generator=lambda: uuid4().hex,
                validator=lambda a: True,
                transformer=lambda a: a,
            )
            if STRUCTURED_API_LOGGING:
                # Suppress uvicorn's default access log to avoid duplicate
                # unstructured entries — we replace it with a structured
                # access log middleware (see structured_access_log below).
                logging.getLogger("uvicorn.access").handlers = []
                logging.getLogger("uvicorn.access").propagate = False
        else:
            app.add_middleware(asgi_correlation_id.CorrelationIdMiddleware)

        if METRICS_ENABLED:

            @app.middleware("http")
            async def count_errors(request: Request, call_next):
                """Middleware to count errors.

                Args:
                    request (Request): The incoming request.
                    call_next (Callable): The next middleware or endpoint to call.

                Returns:
                    Response: The response from the next middleware or endpoint.
                """
                response = await call_next(request)
                if self.model_manager.pingback and response.status_code >= 400:
                    self.model_manager.num_errors += 1
                return response

        if not (LAMBDA or GCP_SERVERLESS):

            @app.get("/device/stats")
            def device_stats():
                not_configured_error_message = {
                    "error": "Device statistics endpoint is not enabled.",
                    "hint": "Mount the Docker socket and point its location when running the docker "
                    "container to collect device stats "
                    "(i.e. `docker run ... -v /var/run/docker.sock:/var/run/docker.sock "
                    "-e DOCKER_SOCKET_PATH=/var/run/docker.sock ...`).",
                }
                if not DOCKER_SOCKET_PATH:
                    return JSONResponse(
                        status_code=404,
                        content=not_configured_error_message,
                    )
                if not is_docker_socket_mounted(docker_socket_path=DOCKER_SOCKET_PATH):
                    return JSONResponse(
                        status_code=500,
                        content=not_configured_error_message,
                    )
                container_stats = get_container_stats(
                    docker_socket_path=DOCKER_SOCKET_PATH
                )
                return JSONResponse(status_code=200, content=container_stats)

            if SECURE_GATEWAY_HEALTH_ENDPOINT_ENABLED:

                @app.get(
                    "/secure-gateway/health",
                    response_model=SecureGatewayHealthResponse,
                    responses={
                        404: {
                            "model": SecureGatewayHealthResponse,
                            "description": "SECURE_GATEWAY is not configured on this server.",
                        },
                        502: {
                            "model": SecureGatewayHealthResponse,
                            "description": "Gateway answered, but not with 2xx (includes redirects).",
                        },
                        503: {
                            "model": SecureGatewayHealthResponse,
                            "description": "Gateway unreachable or TLS handshake failed.",
                        },
                        504: {
                            "model": SecureGatewayHealthResponse,
                            "description": "Gateway did not answer within SECURE_GATEWAY_HEALTH_CHECK_TIMEOUT.",
                        },
                    },
                    summary="Secure gateway health",
                    description="Probe the /health route of the configured SECURE_GATEWAY "
                    "(legacy LICENSE_SERVER) and report whether the proxy is reachable "
                    "from this server. Opt-in via SECURE_GATEWAY_HEALTH_ENDPOINT_ENABLED.",
                )
                @with_route_exceptions
                def secure_gateway_health():
                    status_code, payload = probe_secure_gateway_health(
                        gateway_base_url=get_secure_gateway_base_url(),
                        timeout=SECURE_GATEWAY_HEALTH_CHECK_TIMEOUT,
                        verify_ssl=ROBOFLOW_API_VERIFY_SSL,
                    )
                    return JSONResponse(
                        status_code=status_code, content=payload.model_dump()
                    )

        cached_api_keys: Dict[AuthorizationCacheKey, AuthorizationCacheEntry] = {}

        if GCP_SERVERLESS:

            @app.middleware("http")
            async def check_authorization_serverless(request: Request, call_next):
                request_id, execution_id_value = (
                    _prepare_serverless_observability_context(request=request)
                )
                _log_serverless_request_received(
                    request=request,
                    request_id=request_id,
                    execution_id_value=execution_id_value,
                )
                t1 = time.time()

                # exclusions
                # CVE-2026-48710: use the raw ASGI scope path so a malicious
                # Host header (e.g. `Host: x?/docs`) cannot poison request.url.path
                # and slip an authenticated route into the allowlist.
                scope_path = request.scope["path"]
                skip_check = (
                    request.method not in ["GET", "POST"]
                    or scope_path
                    in [
                        "/",
                        "/docs",
                        "/info",
                        "/healthz",  # health check endpoint for liveness probe
                        "/readiness",
                        "/metrics",
                        "/openapi.json",  # needed for /docs and /redoc
                        "/model/registry",  # dont auth this route, usually not used on serverlerless, but queue based serverless uses it internally (not accessible from outside)
                    ]
                    or scope_path.startswith("/static/")
                    or scope_path.startswith("/_next/")
                )

                dispatch_body = {}
                if (
                    not skip_check or scope_path.startswith("/workflows/")
                ) and inspect_dispatch_body(request.scope):
                    try:
                        parsed = await request.json()
                        if isinstance(parsed, dict):
                            dispatch_body = parsed
                    except ValueError:
                        pass
                delegated = has_workflow_credential(request.scope, dispatch_body)

                # for these routes we only want to auth if dynamic python modules are provided
                if scope_path in [
                    "/workflows/blocks/describe",
                    "/workflows/definition/schema",
                ]:
                    if request.method == "GET":
                        skip_check = True

                    elif (
                        get_content_type(request) == "application/json"
                        and int(request.headers.get("content-length", 0)) > 0
                    ):
                        dynamic_blocks_definitions = dispatch_body.get(
                            "dynamic_blocks_definitions", None
                        )
                        if not dynamic_blocks_definitions:
                            skip_check = True

                if skip_check and not delegated:
                    return await call_next(request)

                def _authorization_error_response(
                    status_code: int,
                    msg: str,
                    workspace_id: Optional[str] = None,
                    cache_hit: bool = False,
                ):
                    response = JSONResponse(
                        status_code=status_code,
                        content={
                            "status": status_code,
                            "message": msg,
                        },
                    )
                    _attach_observability_headers_to_early_response(
                        response=response,
                        request_id=request_id,
                        execution_id_value=execution_id_value,
                        processing_time=time.time() - t1,
                        workspace_id=workspace_id,
                    )
                    _log_serverless_authorization_denial(
                        request=request,
                        status_code=status_code,
                        message=msg,
                        request_id=request_id,
                        execution_id_value=execution_id_value,
                        workspace_id=workspace_id,
                        cache_hit=cache_hit,
                    )
                    return response

                try:
                    with start_span(
                        "serverless.authorization.check",
                        attributes={
                            "http.method": request.method,
                            # CVE-2026-48710: log the real ASGI path. The span
                            # records the auth decision, so it must not be
                            # forgeable via Host header.
                            "http.target": scope_path,
                        },
                    ) as auth_span:
                        req_params = request.query_params
                        json_params = dict()
                        api_key = req_params.get("api_key", None)
                        if api_key is None:
                            api_key = extract_api_key_from_headers(request.headers)
                        if (
                            api_key is None
                            and get_content_type(request) == "application/json"
                            and int(request.headers.get("content-length", 0)) > 0
                        ):
                            json_params = dispatch_body
                        api_key = json_params.get("api_key", api_key)

                        if not isinstance(api_key, str):
                            if auth_span is not None:
                                auth_span.set_attribute("http.status_code", 401)
                                auth_span.set_attribute(
                                    "auth.result", "missing_api_key"
                                )
                            return _authorization_error_response(
                                401, "Unauthorized api_key"
                            )

                        enforce_credits_verification = (
                            not _is_non_billable_internal_request(
                                req_params=req_params,
                                json_params=json_params,
                            )
                        )
                        cache_key = (api_key, enforce_credits_verification)
                        cache_entry = (
                            None if delegated else cached_api_keys.get(cache_key)
                        )
                        workspace_id = None
                        workspace_db_id = None
                        cache_entry_needs_workspace_db_refresh = (
                            bool(ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN)
                            and enforce_credits_verification
                            and cache_entry is not None
                            and cache_entry.expires_at >= time.time()
                            and cache_entry.status_code == 200
                            and cache_entry.workspace_db_id is None
                        )
                        if auth_span is not None:
                            auth_span.set_attribute(
                                "auth.enforce_credits_verification",
                                enforce_credits_verification,
                            )
                        if delegated:
                            proof = request.headers.get("x-roboflow-workflow-dispatch")
                            if not service_secret_is_valid(proof):
                                return _authorization_error_response(
                                    401, "Unauthorized api_key"
                                )

                            dispatch = resolve_dispatch(
                                scope=request.scope,
                                credential=api_key,
                                body=dispatch_body,
                                non_billable=not enforce_credits_verification,
                            )
                            if dispatch is None:
                                return _authorization_error_response(
                                    401, "Unauthorized api_key"
                                )

                            # The Modal quota watchdog needs session callbacks. A scoped
                            # dispatch does not authorize those workspace-wide calls.
                            modal_stream = (
                                dispatch.operation == "stream"
                                and WEBRTC_MODAL_TOKEN_ID
                                and WEBRTC_MODAL_TOKEN_SECRET
                            )
                            if modal_stream and WEBRTC_WORKSPACE_STREAM_QUOTA_ENABLED:
                                if auth_span is not None:
                                    auth_span.set_attribute("http.status_code", 503)
                                    auth_span.set_attribute(
                                        "auth.result", "stream_quota_unavailable"
                                    )
                                return _authorization_error_response(
                                    503, "Delegated stream admission unavailable"
                                )

                            # Stream workers check their own queue before starting.
                            # Stopping a pipeline needs approval but creates no usage.
                            if (
                                dispatch.operation == "run"
                                and not await asyncio.to_thread(
                                    usage_collector.can_report_workflow_usage
                                )
                            ):
                                if auth_span is not None:
                                    auth_span.set_attribute("http.status_code", 503)
                                    auth_span.set_attribute(
                                        "auth.result", "usage_reporting_unavailable"
                                    )
                                return _authorization_error_response(
                                    503, "Workflow usage reporting unavailable"
                                )

                            result = await get_workflow_dispatch_authorization(
                                dispatch=dispatch
                            )
                            if result.status_code != 200:
                                return _authorization_error_response(
                                    result.status_code,
                                    "Workflow authorization failed",
                                )
                            workspace_id = result.workspace_id
                            if dispatch.operation == "stream":
                                request.state.workflow_grant_expires_at = (
                                    result.grant_expires_at
                                )
                        elif (
                            cache_entry
                            and cache_entry.expires_at >= time.time()
                            and not cache_entry_needs_workspace_db_refresh
                        ):
                            if auth_span is not None:
                                auth_span.set_attribute("auth.cache_hit", True)
                            if cache_entry.status_code != 200:
                                if auth_span is not None:
                                    auth_span.set_attribute(
                                        "http.status_code", cache_entry.status_code
                                    )
                                    auth_span.set_attribute(
                                        "auth.result", "denied_from_cache"
                                    )
                                return _authorization_error_response(
                                    cache_entry.status_code,
                                    cache_entry.message or "Unauthorized api_key",
                                    workspace_id=cache_entry.workspace_id,
                                    cache_hit=True,
                                )
                            workspace_id = cache_entry.workspace_id
                            workspace_db_id = cache_entry.workspace_db_id
                        else:
                            if auth_span is not None:
                                auth_span.set_attribute("auth.cache_hit", False)
                            if not enforce_credits_verification:
                                try:
                                    workspace_id = await get_roboflow_workspace_async(
                                        api_key=api_key
                                    )
                                    cached_api_keys[cache_key] = (
                                        AuthorizationCacheEntry(
                                            expires_at=time.time()
                                            + AUTH_CACHE_TTL_SECONDS,
                                            workspace_id=workspace_id,
                                        )
                                    )
                                except (
                                    RoboflowAPINotAuthorizedError,
                                    WorkspaceLoadError,
                                ):
                                    cached_api_keys[cache_key] = (
                                        AuthorizationCacheEntry(
                                            expires_at=time.time()
                                            + SHORT_AUTH_CACHE_TTL_SECONDS,
                                            workspace_id=None,
                                            status_code=401,
                                            message="Unauthorized api_key",
                                        )
                                    )
                                    if auth_span is not None:
                                        auth_span.set_attribute("http.status_code", 401)
                                        auth_span.set_attribute(
                                            "auth.result", "unauthorized"
                                        )
                                    return _authorization_error_response(
                                        401,
                                        cached_api_keys[cache_key].message,
                                        cache_hit=False,
                                    )
                            else:
                                usage_check_result = (
                                    await get_serverless_usage_check_async(
                                        api_key=api_key
                                    )
                                )
                                if usage_check_result.status_code == 200:
                                    workspace_id = usage_check_result.workspace_id
                                    if (
                                        not workspace_id_is_valid(workspace_id)
                                        or (
                                            usage_check_result.workspace_db_id
                                            is not None
                                            and not workspace_db_id_is_valid(
                                                usage_check_result.workspace_db_id
                                            )
                                        )
                                        or (
                                            bool(
                                                ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN
                                            )
                                            and not workspace_db_id_is_valid(
                                                usage_check_result.workspace_db_id
                                            )
                                        )
                                        or usage_check_result.under_cap is not True
                                    ):
                                        if auth_span is not None:
                                            auth_span.set_attribute(
                                                "http.status_code", 500
                                            )
                                            auth_span.set_attribute(
                                                "auth.result",
                                                "invalid_usage_check_response",
                                            )
                                        return _authorization_error_response(
                                            500,
                                            (
                                                "Serverless authorization failed because "
                                                "the usage check returned incomplete data."
                                            ),
                                            cache_hit=False,
                                        )
                                    workspace_db_id = usage_check_result.workspace_db_id
                                    cached_api_keys[cache_key] = (
                                        AuthorizationCacheEntry(
                                            expires_at=time.time()
                                            + AUTH_CACHE_TTL_SECONDS,
                                            workspace_id=workspace_id,
                                            workspace_db_id=workspace_db_id,
                                        )
                                    )
                                elif usage_check_result.status_code == 401:
                                    cached_api_keys[cache_key] = (
                                        AuthorizationCacheEntry(
                                            expires_at=time.time()
                                            + SHORT_AUTH_CACHE_TTL_SECONDS,
                                            workspace_id=None,
                                            status_code=401,
                                            message=(
                                                "Unauthorized api_key. This key is not authorized "
                                                "for serverless inference."
                                            ),
                                        )
                                    )
                                    if auth_span is not None:
                                        auth_span.set_attribute("http.status_code", 401)
                                        auth_span.set_attribute(
                                            "auth.result",
                                            "serverless_inference_unauthorized",
                                        )
                                    return _authorization_error_response(
                                        401,
                                        cached_api_keys[cache_key].message,
                                        cache_hit=False,
                                    )
                                elif usage_check_result.status_code == 402:
                                    denied_workspace_id = (
                                        usage_check_result.workspace_id
                                        if workspace_id_is_valid(
                                            usage_check_result.workspace_id
                                        )
                                        else None
                                    )
                                    denied_workspace_db_id = (
                                        usage_check_result.workspace_db_id
                                        if workspace_db_id_is_valid(
                                            usage_check_result.workspace_db_id
                                        )
                                        else None
                                    )
                                    message = (
                                        "This workspace cannot currently spend credits for serverless inference. "
                                        "Verify billing or credit cap settings."
                                    )
                                    if usage_check_result.error:
                                        message = (
                                            f"{message} {usage_check_result.error}"
                                        )
                                    cached_api_keys[cache_key] = (
                                        AuthorizationCacheEntry(
                                            expires_at=time.time()
                                            + SHORT_AUTH_CACHE_TTL_SECONDS,
                                            workspace_id=denied_workspace_id,
                                            workspace_db_id=denied_workspace_db_id,
                                            status_code=402,
                                            message=message,
                                        )
                                    )
                                    if auth_span is not None:
                                        auth_span.set_attribute("http.status_code", 402)
                                        auth_span.set_attribute(
                                            "auth.result",
                                            "credits_verification_failed",
                                        )
                                    return _authorization_error_response(
                                        402,
                                        cached_api_keys[cache_key].message,
                                        workspace_id=denied_workspace_id,
                                        cache_hit=False,
                                    )
                                else:
                                    if auth_span is not None:
                                        auth_span.set_attribute("http.status_code", 500)
                                        auth_span.set_attribute(
                                            "auth.result",
                                            "unexpected_usage_check_status",
                                        )
                                    return _authorization_error_response(
                                        500,
                                        (
                                            "Serverless authorization failed because "
                                            "the usage check returned an unexpected "
                                            f"status ({usage_check_result.status_code})."
                                        ),
                                        cache_hit=False,
                                    )

                        if not workspace_id_is_valid(workspace_id):
                            # Never preserve an incomplete success returned by
                            # an auth-only lookup or left in the in-process
                            # cache by older code. Retrying is preferable to a
                            # poisoned authorization grant.
                            cached_api_keys.pop(cache_key, None)
                            if auth_span is not None:
                                auth_span.set_attribute("http.status_code", 500)
                                auth_span.set_attribute(
                                    "auth.result",
                                    "invalid_workspace_response",
                                )
                            return _authorization_error_response(
                                500,
                                (
                                    "Serverless authorization failed because "
                                    "workspace lookup returned an invalid identity."
                                ),
                                cache_hit=cache_entry is not None,
                            )
                        if (
                            workspace_db_id is not None
                            and not workspace_db_id_is_valid(workspace_db_id)
                        ):
                            cached_api_keys.pop(cache_key, None)
                            if auth_span is not None:
                                auth_span.set_attribute("http.status_code", 500)
                                auth_span.set_attribute(
                                    "auth.result",
                                    "invalid_workspace_db_response",
                                )
                            return _authorization_error_response(
                                500,
                                (
                                    "Serverless authorization failed because "
                                    "workspace lookup returned an invalid internal identity."
                                ),
                                cache_hit=cache_entry is not None,
                            )

                        if auth_span is not None:
                            auth_span.set_attribute("http.status_code", 200)
                            auth_span.set_attribute("auth.result", "authorized")
                            if workspace_id is not None:
                                auth_span.set_attribute("workspace.id", workspace_id)
                except Exception as error:
                    record_error(error)
                    raise

                response = (
                    await _call_next_with_assume_identity_authorised_workspace_db_id(
                        request=request,
                        call_next=call_next,
                        workspace_db_id=workspace_db_id,
                    )
                )
                if workspace_id_is_valid(workspace_id):
                    response.headers[WORKSPACE_ID_HEADER] = workspace_id
                return response

        if (
            DEDICATED_DEPLOYMENT_WORKSPACE_URL
            or WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT
        ):

            @app.middleware("http")
            async def check_authorization(request: Request, call_next):
                # exclusions
                # CVE-2026-48710: use the raw ASGI scope path so a malicious
                # Host header (e.g. `Host: x?/docs`) cannot poison request.url.path
                # and slip an authenticated route into the allowlist.
                scope_path = request.scope["path"]
                skip_check = (
                    request.method not in ["GET", "POST"]
                    or scope_path
                    in [
                        "/",
                        "/docs",
                        "/redoc",
                        "/info",
                        "/healthz",  # health check endpoint for liveness probe
                        "/readiness",
                        "/secure-gateway/health",  # opt-in proxy probe, liveness-class
                        "/metrics",
                        "/openapi.json",  # needed for /docs and /redoc
                    ]
                    or scope_path.startswith("/static/")
                    or scope_path.startswith("/_next/")
                )
                if skip_check:
                    return await call_next(request)

                def _unauthorized_response(msg):
                    return JSONResponse(
                        status_code=401,
                        content={
                            "status": 401,
                            "message": msg,
                        },
                    )

                # check api_key
                req_params = request.query_params
                json_params = dict()
                api_key = req_params.get("api_key", None)
                if api_key is None:
                    api_key = extract_api_key_from_headers(request.headers)
                use_body_key = (
                    api_key is None
                    and get_content_type(request) == "application/json"
                    and int(request.headers.get("content-length", 0)) > 0
                )
                # A route can read a different key than the one selected here.
                # Preserve ordinary key precedence while refusing every grant.
                if use_body_key or inspect_dispatch_body(request.scope):
                    try:
                        parsed = await request.json()
                        if isinstance(parsed, dict):
                            json_params = parsed
                    except ValueError:
                        pass  # Some legacy clients label binary data as JSON.
                if use_body_key:
                    api_key = json_params.get("api_key")

                if api_key is None or has_workflow_credential(
                    request.scope, json_params
                ):
                    return _unauthorized_response("Unauthorized api_key")

                cache_entry = cached_api_keys.get(api_key)
                workspace_id = None
                if cache_entry and cache_entry.expires_at >= time.time():
                    if cache_entry.status_code != 200:
                        return _unauthorized_response("Unauthorized api_key")
                    workspace_id = cache_entry.workspace_id
                else:
                    try:
                        if api_key is None:
                            workspace_id = None
                        else:
                            workspace_id = await get_roboflow_workspace_async(
                                api_key=api_key
                            )
                        allowed_workspaces = set()
                        if DEDICATED_DEPLOYMENT_WORKSPACE_URL:
                            allowed_workspaces.add(DEDICATED_DEPLOYMENT_WORKSPACE_URL)
                        if WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT:
                            allowed_workspaces.update(
                                WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT
                            )
                        if workspace_id not in allowed_workspaces:
                            return _unauthorized_response("Unauthorized api_key")

                        cached_api_keys[api_key] = AuthorizationCacheEntry(
                            expires_at=time.time() + AUTH_CACHE_TTL_SECONDS,
                            workspace_id=workspace_id,
                        )
                    except (RoboflowAPINotAuthorizedError, WorkspaceLoadError):
                        return _unauthorized_response("Unauthorized api_key")
                    except API_KEY_CHECK_FAILED_ERRORS as error:
                        # Fail closed: no route runs and nothing is cached, so
                        # the next request checks the key again.
                        failed_check_response = api_key_check_failed_response(error)
                        if failed_check_response is None:
                            raise
                        return failed_check_response

                response = (
                    await _call_next_with_assume_identity_authorised_workspace_db_id(
                        request=request,
                        call_next=call_next,
                        workspace_db_id=None,
                    )
                )
                if workspace_id:
                    response.headers[WORKSPACE_ID_HEADER] = workspace_id
                return response

        @app.middleware("http")
        async def extract_header_api_key(request: Request, call_next):
            # Captures the `Authorization: Bearer <api_key>` value into a
            # request-scoped ContextVar consumed via `api_key_fallback` where
            # the effective API key is materialized onto request models. The
            # header is a last-resort channel - explicit query/body values win.
            token = header_api_key.set(extract_api_key_from_headers(request.headers))
            try:
                return await call_next(request)
            finally:
                header_api_key.reset(token)

        @app.middleware("http")
        async def add_inference_engine_headers(request: Request, call_next):
            response = await call_next(request)
            inference_engine = (
                "inference-models" if USE_INFERENCE_MODELS else "old-inference"
            )
            response.headers["x-inference-engine"] = inference_engine
            return response

        @app.middleware("http")
        async def track_model_load(request: Request, call_next):
            load_collector = ModelLoadCollector()
            model_load_info.set(load_collector)
            ids_collector = RequestModelIds()
            request_model_ids.set(ids_collector)
            response = await call_next(request)
            remote_processing_collector = getattr(
                request.state, "remote_processing_time_collector", None
            )
            if remote_processing_collector is not None:
                remote_model_ids = remote_processing_collector.snapshot_model_ids()
                remote_cold_start_entries = (
                    remote_processing_collector.snapshot_cold_start_entries()
                )
                remote_cold_start_count = (
                    remote_processing_collector.snapshot_cold_start_count()
                )
                remote_cold_start_total_load_time = (
                    remote_processing_collector.snapshot_cold_start_total_load_time()
                )
            else:
                remote_model_ids = set()
                remote_cold_start_entries = []
                remote_cold_start_count = 0
                remote_cold_start_total_load_time = 0.0
            response.headers.update(
                build_model_response_headers(
                    local_model_ids=ids_collector.get_ids(),
                    local_cold_start_entries=load_collector.snapshot_entries(),
                    remote_model_ids=remote_model_ids,
                    remote_cold_start_entries=remote_cold_start_entries,
                    remote_cold_start_count=remote_cold_start_count,
                    remote_cold_start_total_load_time=remote_cold_start_total_load_time,
                )
            )
            wf_id = request_workflow_id.get(None)
            if wf_id:
                response.headers[WORKFLOW_ID_HEADER] = wf_id
            return response

        if API_LOGGING_ENABLED and STRUCTURED_API_LOGGING:

            @app.middleware("http")
            async def structured_access_log(request: Request, call_next):
                response = await call_next(request)
                log_fields = {
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                }

                # Read request_id and execution_id from response headers
                # instead of ContextVars — @app.middleware("http") uses
                # BaseHTTPMiddleware which runs the inner chain in a
                # separate asyncio task, so ContextVars set by inner
                # middlewares are not visible here.
                header_fields = {
                    "request_id": CORRELATION_ID_HEADER,
                    "processing_time": PROCESSING_TIME_HEADER,
                    "model_cold_start": MODEL_COLD_START_HEADER,
                    "model_cold_start_count": MODEL_COLD_START_COUNT_HEADER,
                    "model_load_time": MODEL_LOAD_TIME_HEADER,
                    "model_id": MODEL_ID_HEADER,
                    "workflow_id": WORKFLOW_ID_HEADER,
                    "workspace_id": WORKSPACE_ID_HEADER,
                }
                if EXECUTION_ID_HEADER is not None:
                    header_fields["execution_id"] = EXECUTION_ID_HEADER
                for field_name, header_name in header_fields.items():
                    value = response.headers.get(header_name)
                    if value is not None:
                        log_fields[field_name] = value

                # Extract trace_id from traceparent header if present
                # (reading from header due to ContextVar isolation in BaseHTTPMiddleware)
                traceparent = request.headers.get("traceparent")
                if traceparent:
                    parts = traceparent.split("-")
                    if len(parts) >= 3:
                        log_fields["trace_id"] = parts[1]

                # Health/probe endpoints log at DEBUG: kube-probe and LB
                # health traffic otherwise dominates access-log volume.
                # Real request paths MUST stay at INFO — the dedicated
                # deployment auto-pause daemon reads these lines as its
                # activity signal (see GEV-28).
                access_log = (
                    logger.debug
                    if request.url.path in HEALTH_CHECK_LOG_PATHS
                    else logger.info
                )
                access_log(
                    f"{request.method} {request.url.path} {response.status_code}",
                    **log_fields,
                )
                return response

        self.app = app
        self.model_manager = model_manager
        self.stream_manager_client: Optional[StreamManagerClient] = None
        self.shared_thread_pool_executor: Optional[ThreadPoolExecutor] = None
        if HTTP_API_SHARED_WORKFLOWS_THREAD_POOL_ENABLED:
            self.shared_thread_pool_executor = ThreadPoolExecutor(
                max_workers=HTTP_API_SHARED_WORKFLOWS_THREAD_POOL_WORKERS
            )
        self.inference_models_cache_daemon: Optional[InferenceModelsCacheWatchdog] = (
            None
        )
        if (
            USE_INFERENCE_MODELS
            and MAX_INFERENCE_MODELS_CACHE_SIZE_MB > 0
            and not OFFLINE_MODE
        ):
            from inference_models.configuration import INFERENCE_HOME

            self.inference_models_cache_daemon = InferenceModelsCacheWatchdog(
                inference_home=INFERENCE_HOME,
                max_cache_size_mb=MAX_INFERENCE_MODELS_CACHE_SIZE_MB,
                interval_minutes=INFERENCE_MODELS_CACHE_WATCHDOG_INTERVAL_MINUTES,
            )
            self.inference_models_cache_daemon.start()

        self.cuda_memory_reclamation_daemon: Optional[CudaMemoryReclamationWatchdog] = (
            None
        )
        if ENABLE_CUDA_MEMORY_RECLAMATION_WATCHDOG:
            self.cuda_memory_reclamation_daemon = CudaMemoryReclamationWatchdog(
                interval_seconds=CUDA_MEMORY_RECLAMATION_WATCHDOG_INTERVAL_SECONDS,
            )
            self.cuda_memory_reclamation_daemon.start()

        if ENABLE_STREAM_API:
            operations_timeout = os.getenv("STREAM_MANAGER_OPERATIONS_TIMEOUT")
            if operations_timeout is not None:
                operations_timeout = float(operations_timeout)
            self.stream_manager_client = StreamManagerClient.init(
                host=os.getenv("STREAM_MANAGER_HOST", "127.0.0.1"),
                port=int(os.getenv("STREAM_MANAGER_PORT", "7070")),
                operations_timeout=operations_timeout,
            )

        def process_inference_request(
            inference_request: InferenceRequest,
            api_key: Optional[str] = None,
            countinference: Optional[bool] = None,
            service_secret: Optional[str] = None,
            **kwargs,
        ) -> InferenceResponse:
            """Processes an inference request by calling the appropriate model.

            Args:
                inference_request (InferenceRequest): The request containing model ID and other inference details.
                countinference (Optional[bool]): Whether to count inference for usage.
                service_secret (Optional[str]): The service secret.

            Returns:
                InferenceResponse: The response containing the inference results.
            """
            api_key = api_key_fallback(api_key)
            if api_key is not None:
                inference_request.api_key = api_key
            ensure_wire_safe_mask_format(inference_request)
            requested_model_id = inference_request.model_id
            de_aliased_model_id = resolve_roboflow_model_alias(
                model_id=requested_model_id
            )
            model_id_alias = (
                requested_model_id
                if de_aliased_model_id != requested_model_id
                else None
            )
            self.model_manager.add_model(
                de_aliased_model_id,
                inference_request.api_key,
                model_id_alias=model_id_alias,
                countinference=countinference,
                service_secret=service_secret,
                **(
                    {
                        "required_capabilities": [IMAGE_EMBEDDINGS],
                        "output_type": inference_request.output_type,
                    }
                    if isinstance(inference_request, ImageEmbeddingRequest)
                    else {}
                ),
            )
            inference_model_id = (
                requested_model_id
                if model_id_alias is not None
                else de_aliased_model_id
            )
            resp = self.model_manager.infer_from_request_sync(
                (
                    model_cache_key(
                        inference_model_id,
                        [IMAGE_EMBEDDINGS],
                        inference_request.output_type,
                    )
                    if isinstance(inference_request, ImageEmbeddingRequest)
                    else inference_model_id
                ),
                inference_request,
                **kwargs,
            )
            return orjson_response(resp)

        def process_workflow_inference_request(
            workflow_request: WorkflowInferenceRequest,
            workflow_specification: dict,
            background_tasks: Optional[BackgroundTasks],
            profiler: WorkflowsProfiler,
        ) -> WorkflowInferenceResponse:
            workflow_request.api_key = api_key_override(workflow_request.api_key)
            if workflow_request.workflow_id:
                request_workflow_id.set(workflow_request.workflow_id)

            workflow_init_parameters = install_workflows_platform_bindings(
                {
                    "workflows_core.model_manager": ModelManagerModelsProvider(
                        model_manager
                    ),
                    "workflows_core.api_key": workflow_request.api_key,
                    "workflows_core.background_tasks": background_tasks,
                    "workflows_core.disable_sinks": workflow_request.disable_sinks,
                    "workflows_core.inner_workflow_dispatch_depth": (
                        workflow_request.inner_workflow_dispatch_depth
                    ),
                    "workflows_core.execution_observer": UsageTrackingExecutionObserver(),
                    "workflows_core.configuration": server_workflows_configuration(),
                }
            )
            # One codec for both injection paths - the engine deserializes the
            # input with it, and WorkflowImageData / the block-level loaders
            # re-load any stored reference with it (see
            # workflows/prototypes/image_codec.py). Idempotent per request.
            bind_image_codec(workflow_init_parameters)
            with start_span(
                "workflow.init",
                {"workflow.id": workflow_request.workflow_id or ""},
            ):
                execution_engine = ExecutionEngine.init(
                    workflow_definition=workflow_specification,
                    init_parameters=workflow_init_parameters,
                    max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
                    prevent_local_images_loading=True,
                    profiler=profiler,
                    executor=self.shared_thread_pool_executor,
                    workflow_id=workflow_request.workflow_id,
                    step_error_handler=resolve_step_error_handler(),
                )
            try:
                is_preview = False
                if hasattr(workflow_request, "is_preview"):
                    is_preview = workflow_request.is_preview
                # Capture python-block stdout/stderr only when the caller explicitly
                # opts in via `debug=True` (clients must set the flag - preview runs
                # do not enable it implicitly).
                debug_requested = getattr(workflow_request, "debug", False)
                if debug_requested:
                    # Session state is published via ContextVars; the execution engine
                    # re-binds them inside every worker thread spawned by its
                    # ThreadPoolExecutor (see `safe_execute_step`).
                    debug_ctx = register_debug_session()
                else:
                    debug_ctx = nullcontext()
                with debug_ctx as debug_session:
                    try:
                        workflow_results = execution_engine.run(
                            runtime_parameters=workflow_request.inputs,
                            serialize_results=True,
                            _is_preview=is_preview,
                        )
                    except Exception as error:
                        # The error response is built outside this route (see
                        # `with_route_exceptions`), after the session ContextVars
                        # scope is gone - so carry snapshots on the exception to
                        # surface debug output from steps that ran before the failure.
                        if debug_session is not None:
                            logs_snapshot = debug_session.output_streams.snapshot()
                            if logs_snapshot:
                                error.python_blocks_output_streams = logs_snapshot
                            trace_entries = debug_session.debug_traces.snapshot()
                            if trace_entries:
                                error.python_blocks_debug_traces = trace_entries
                        raise
                    # Empty snapshots serialize as null in the response.
                    python_blocks_output_streams = (
                        debug_session.output_streams.snapshot()
                        if debug_requested and debug_session is not None
                        else None
                    ) or None
                    python_blocks_debug_traces = (
                        debug_session.debug_traces.snapshot()
                        if debug_requested and debug_session is not None
                        else None
                    ) or None
                with profiler.profile_execution_phase(
                    name="workflow_results_filtering",
                    categories=["inference_package_operation"],
                ):
                    outputs = filter_out_unwanted_workflow_outputs(
                        workflow_results=workflow_results,
                        excluded_fields=workflow_request.excluded_fields,
                    )
                profiler_trace = profiler.export_trace()
                response = WorkflowInferenceResponse(
                    outputs=outputs,
                    profiler_trace=profiler_trace,
                    python_blocks_output_streams=python_blocks_output_streams,
                    python_blocks_debug_traces=python_blocks_debug_traces,
                )
                return orjson_response(response=response)
            finally:
                # after the run, so the close is queued behind the sink tasks it added
                schedule_execution_engine_close(
                    execution_engine=execution_engine,
                    background_tasks=background_tasks,
                )

        def load_core_model(
            inference_request: InferenceRequest,
            api_key: Optional[str] = None,
            core_model: str = None,
            countinference: Optional[bool] = None,
            service_secret: Optional[str] = None,
        ) -> None:
            """Loads a core model (e.g., "clip" or "sam") into the model manager.

            Args:
                inference_request (InferenceRequest): The request containing version and other details.
                api_key (Optional[str]): The API key for the request.
                core_model (str): The core model type, e.g., "clip" or "sam".
                countinference (Optional[bool]): Whether to count inference or not.
                service_secret (Optional[str]): The service secret for the request.

            Returns:
                str: The core model ID.
            """
            api_key = api_key_fallback(api_key)
            if api_key:
                inference_request.api_key = api_key
            version_id_field = f"{core_model}_version_id"
            core_model_id = (
                f"{core_model}/{inference_request.__getattribute__(version_id_field)}"
            )
            self.model_manager.add_model(
                core_model_id,
                inference_request.api_key,
                endpoint_type=ModelEndpointType.CORE_MODEL,
                countinference=countinference,
                service_secret=service_secret,
            )
            return core_model_id

        load_clip_model = partial(load_core_model, core_model="clip")
        """Loads the CLIP model into the model manager.

        Args:
        Same as `load_core_model`.

        Returns:
        The CLIP model ID.
        """

        load_pe_model = partial(load_core_model, core_model="perception_encoder")
        """Loads the Perception Encoder model into the model manager.

        Args:
        Same as `load_core_model`.

        Returns:
        The Perception Encoder model ID.
        """

        load_sam_model = partial(load_core_model, core_model="sam")
        """Loads the SAM model into the model manager.

        Args:
        Same as `load_core_model`.

        Returns:
        The SAM model ID.
        """
        load_sam2_model = partial(load_core_model, core_model="sam2")
        """Loads the SAM2 model into the model manager.

        Args:
        Same as `load_core_model`.

        Returns:
        The SAM2 model ID.
        """

        load_doctr_model = partial(load_core_model, core_model="doctr")
        """Loads the DocTR model into the model manager.

        Args:
        Same as `load_core_model`.

        Returns:
        The DocTR model ID.
        """

        load_easy_ocr_model = partial(load_core_model, core_model="easy_ocr")
        """Loads the EasyOCR model into the model manager.

        Args:
        Same as `load_core_model`.

        Returns:
        The EasyOCR model ID.
        """

        load_paligemma_model = partial(load_core_model, core_model="paligemma")

        load_grounding_dino_model = partial(
            load_core_model, core_model="grounding_dino"
        )
        """Loads the Grounding DINO model into the model manager.

        Args:
        Same as `load_core_model`.

        Returns:
        The Grounding DINO model ID.
        """

        load_yolo_world_model = partial(load_core_model, core_model="yolo_world")
        load_owlv2_model = partial(load_core_model, core_model="owlv2")
        """Loads the YOLO World model into the model manager.

        Args:
        Same as `load_core_model`.

        Returns:
        The YOLO World model ID.
        """

        load_trocr_model = partial(load_core_model, core_model="trocr")
        """Loads the TrOCR model into the model manager.

        Args:
        Same as `load_core_model`.

        Returns:
        The TrOCR model ID.
        """

        load_pp_ocr_model = partial(load_core_model, core_model="pp_ocr")
        """Loads the PP-OCRv6 model into the model manager.

        Args:
        Same as `load_core_model`.

        Returns:
        The PP-OCRv6 model ID.
        """

        @app.get(
            "/info",
            response_model=ServerVersionInfo,
            summary="Info",
            description="Get the server name and version number",
        )
        def root():
            """Endpoint to get the server name and version number.

            Returns:
                ServerVersionInfo: The server version information.
            """
            return ServerVersionInfo(
                name="Roboflow Inference Server",
                version=__version__,
                uuid=GLOBAL_INFERENCE_SERVER_ID,
            )

        @app.get(
            "/logs",
            summary="Get Recent Logs",
            description="Get recent application logs for debugging",
        )
        def get_logs(
            limit: Optional[int] = Query(
                100, description="Maximum number of log entries to return"
            ),
            level: Optional[str] = Query(
                None,
                description="Filter by log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
            ),
            since: Optional[str] = Query(
                None, description="Return logs since this ISO timestamp"
            ),
        ):
            """Get recent application logs from memory.

            Only available when ENABLE_IN_MEMORY_LOGS environment variable is set to 'true'.

            Args:
                limit: Maximum number of log entries (default 100)
                level: Filter by log level
                since: ISO timestamp to filter logs since

            Returns:
                List of log entries with timestamp, level, logger, and message
            """
            # Check if in-memory logging is enabled
            from inference.core.logging.memory_handler import (
                get_recent_logs,
                is_memory_logging_enabled,
            )

            if not is_memory_logging_enabled():
                raise HTTPException(
                    status_code=404, detail="Logs endpoint not available"
                )

            try:
                logs = get_recent_logs(limit=limit or 100, level=level, since=since)
                return {"logs": logs, "total_count": len(logs)}
            except (ImportError, ModuleNotFoundError):
                raise HTTPException(
                    status_code=500, detail="Logging system not properly initialized"
                )

        if not LAMBDA and GET_MODEL_REGISTRY_ENABLED:

            @app.get(
                "/model/registry",
                response_model=ModelsDescriptions,
                summary="Get model keys",
                description="Get the ID of each loaded model",
            )
            def registry():
                """Get the ID of each loaded model in the registry.

                Returns:
                    ModelsDescriptions: The object containing models descriptions
                """
                logger.debug(f"Reached /model/registry")
                models_descriptions = self.model_manager.describe_models()
                return ModelsDescriptions.from_models_descriptions(
                    models_descriptions=models_descriptions
                )

        # The current AWS Lambda authorizer only supports path parameters, therefore we can only use the legacy infer route. This case statement excludes routes which won't work for the current Lambda authorizer.
        if not (LAMBDA or GCP_SERVERLESS):

            @app.post(
                "/model/add",
                response_model=ModelsDescriptions,
                summary="Load a model",
                description="Load the model with the given model ID",
            )
            @with_route_exceptions
            def model_add(
                request: AddModelRequest,
                countinference: Optional[bool] = None,
                service_secret: Optional[str] = None,
            ):
                """Load the model with the given model ID into the model manager.

                Args:
                    request (AddModelRequest): The request containing the model ID and optional API key.
                    countinference (Optional[bool]): Whether to count inference or not.
                    service_secret (Optional[str]): The service secret for the request.

                Returns:
                    ModelsDescriptions: The object containing models descriptions
                """
                logger.debug(f"Reached /model/add")
                request.api_key = api_key_override(request.api_key)
                de_aliased_model_id = resolve_roboflow_model_alias(
                    model_id=request.model_id
                )
                logger.info(f"Loading model: {de_aliased_model_id}")
                self.model_manager.add_model(
                    de_aliased_model_id,
                    request.api_key,
                    countinference=countinference,
                    service_secret=service_secret,
                )
                models_descriptions = self.model_manager.describe_models()
                return ModelsDescriptions.from_models_descriptions(
                    models_descriptions=models_descriptions
                )

            @app.post(
                "/model/remove",
                response_model=ModelsDescriptions,
                summary="Remove a model",
                description="Remove the model with the given model ID",
            )
            @with_route_exceptions
            def model_remove(request: ClearModelRequest):
                """Remove the model with the given model ID from the model manager.

                Args:
                    request (ClearModelRequest): The request containing the model ID to be removed.

                Returns:
                    ModelsDescriptions: The object containing models descriptions
                """
                logger.debug(f"Reached /model/remove")
                de_aliased_model_id = resolve_roboflow_model_alias(
                    model_id=request.model_id
                )
                self.model_manager.remove(de_aliased_model_id)
                models_descriptions = self.model_manager.describe_models()
                return ModelsDescriptions.from_models_descriptions(
                    models_descriptions=models_descriptions
                )

            @app.post(
                "/model/clear",
                response_model=ModelsDescriptions,
                summary="Remove all models",
                description=(
                    "Remove all loaded models. Cached weights stay on disk "
                    "when DISK_CACHE_CLEANUP=False."
                ),
            )
            @with_route_exceptions
            def model_clear():
                """Remove all loaded models from the model manager.

                Returns:
                    ModelsDescriptions: The object containing models descriptions
                """
                logger.debug(f"Reached /model/clear")
                self.model_manager.clear()
                models_descriptions = self.model_manager.describe_models()
                return ModelsDescriptions.from_models_descriptions(
                    models_descriptions=models_descriptions
                )

        # these NEW endpoints need authentication protection
        if not LAMBDA and not GCP_SERVERLESS:

            @app.post(
                "/infer/object_detection",
                response_model=Union[
                    ObjectDetectionInferenceResponse,
                    List[ObjectDetectionInferenceResponse],
                    StubResponse,
                ],
                summary="Object detection infer",
                description="Run inference with the specified object detection model",
                response_model_exclude_none=True,
            )
            @with_route_exceptions
            @usage_collector("request")
            def infer_object_detection(
                inference_request: ObjectDetectionInferenceRequest,
                background_tasks: BackgroundTasks,
                countinference: Optional[bool] = None,
                service_secret: Optional[str] = None,
            ):
                """Run inference with the specified object detection model.

                Args:
                    inference_request (ObjectDetectionInferenceRequest): The request containing the necessary details for object detection.
                    background_tasks: (BackgroundTasks) pool of fastapi background tasks

                Returns:
                    Union[ObjectDetectionInferenceResponse, List[ObjectDetectionInferenceResponse]]: The response containing the inference results.
                """
                logger.debug(f"Reached /infer/object_detection")
                return process_inference_request(
                    inference_request,
                    active_learning_eligible=True,
                    background_tasks=background_tasks,
                    countinference=countinference,
                    service_secret=service_secret,
                )

            @app.post(
                "/infer/instance_segmentation",
                response_model=Union[
                    InstanceSegmentationInferenceResponse, StubResponse
                ],
                summary="Instance segmentation infer",
                description="Run inference with the specified instance segmentation model",
            )
            @with_route_exceptions
            @usage_collector("request")
            def infer_instance_segmentation(
                inference_request: InstanceSegmentationInferenceRequest,
                background_tasks: BackgroundTasks,
                countinference: Optional[bool] = None,
                service_secret: Optional[str] = None,
            ):
                """Run inference with the specified instance segmentation model.

                Args:
                    inference_request (InstanceSegmentationInferenceRequest): The request containing the necessary details for instance segmentation.
                    background_tasks: (BackgroundTasks) pool of fastapi background tasks

                Returns:
                    InstanceSegmentationInferenceResponse: The response containing the inference results.
                """
                logger.debug(f"Reached /infer/instance_segmentation")
                return process_inference_request(
                    inference_request,
                    active_learning_eligible=True,
                    background_tasks=background_tasks,
                    countinference=countinference,
                    service_secret=service_secret,
                )

            @app.post(
                "/infer/semantic_segmentation",
                response_model=Union[
                    SemanticSegmentationInferenceResponse, StubResponse
                ],
                summary="Semantic segmentation infer",
                description="Run inference with the specified semantic segmentation model",
            )
            @with_route_exceptions
            @usage_collector("request")
            def infer_semantic_segmentation(
                inference_request: SemanticSegmentationInferenceRequest,
                background_tasks: BackgroundTasks,
                countinference: Optional[bool] = None,
                service_secret: Optional[str] = None,
            ):
                """Run inference with the specified semantic segmentation model.

                Args:
                    inference_request (SemanticSegmentationInferenceRequest): The request containing the necessary details for semantic segmentation.
                    background_tasks: (BackgroundTasks) pool of fastapi background tasks

                Returns:
                    SemanticSegmentationInferenceResponse: The response containing the inference results.
                """
                logger.debug(f"Reached /infer/semantic_segmentation")
                return process_inference_request(
                    inference_request,
                    active_learning_eligible=True,
                    background_tasks=background_tasks,
                    countinference=countinference,
                    service_secret=service_secret,
                )

            @app.post(
                "/infer/classification",
                response_model=Union[
                    AnomalyDetectionResponse,
                    ClassificationInferenceResponse,
                    MultiLabelClassificationInferenceResponse,
                    StubResponse,
                ],
                summary="Classification infer",
                description="Run inference with the specified classification model",
            )
            @with_route_exceptions
            @usage_collector("request")
            def infer_classification(
                inference_request: ClassificationInferenceRequest,
                background_tasks: BackgroundTasks,
                countinference: Optional[bool] = None,
                service_secret: Optional[str] = None,
            ):
                """Run inference with the specified classification model.

                Args:
                    inference_request (ClassificationInferenceRequest): The request containing the necessary details for classification.
                    background_tasks: (BackgroundTasks) pool of fastapi background tasks

                Returns:
                    Union[ClassificationInferenceResponse, MultiLabelClassificationInferenceResponse]: The response containing the inference results.
                """
                logger.debug(f"Reached /infer/classification")
                return process_inference_request(
                    inference_request,
                    active_learning_eligible=True,
                    background_tasks=background_tasks,
                    countinference=countinference,
                    service_secret=service_secret,
                )

            @app.post(
                "/infer/oriented_object_detection",
                response_model=Union[
                    OrientedObjectDetectionInferenceResponse,
                    List[OrientedObjectDetectionInferenceResponse],
                ],
                summary="Native oriented object detection",
            )
            @with_route_exceptions
            @usage_collector("request")
            def infer_oriented_objects(
                inference_request: OrientedObjectDetectionInferenceRequest,
                countinference: Optional[bool] = None,
                service_secret: Optional[str] = None,
            ):
                return process_inference_request(
                    inference_request,
                    countinference=countinference,
                    service_secret=service_secret,
                )

            @app.post(
                "/infer/keypoints_detection",
                response_model=Union[KeypointsDetectionInferenceResponse, StubResponse],
                summary="Keypoints detection infer",
                description="Run inference with the specified keypoints detection model",
            )
            @with_route_exceptions
            @usage_collector("request")
            def infer_keypoints(
                inference_request: KeypointsDetectionInferenceRequest,
                countinference: Optional[bool] = None,
                service_secret: Optional[str] = None,
            ):
                """Run inference with the specified keypoints detection model.

                Args:
                    inference_request (KeypointsDetectionInferenceRequest): The request containing the necessary details for keypoints detection.

                Returns:
                    Union[ClassificationInferenceResponse, MultiLabelClassificationInferenceResponse]: The response containing the inference results.
                """
                logger.debug(f"Reached /infer/keypoints_detection")
                return process_inference_request(
                    inference_request,
                    countinference=countinference,
                    service_secret=service_secret,
                )

        # Unlike the /infer/<task> routes above, this one can be enabled on
        # GCP_SERVERLESS deployments.
        if not LAMBDA and (
            not GCP_SERVERLESS or SERVERLESS_IMAGE_EMBEDDINGS_ENDPOINT_ENABLED
        ):

            @app.post(
                "/infer/embeddings",
                response_model=ImageEmbeddingResponse,
                summary="Image embeddings",
                description="Extract raw features or logits from a ResNet, ConvNeXt, ViT "
                "or DINOv3 classification model, or raw features from a pretrained "
                "embedding model (CLIP, DINOv2, DINOv3, SigLIP2)",
            )
            @with_route_exceptions
            @usage_collector("request")
            def infer_embeddings(
                inference_request: ImageEmbeddingRequest,
                api_key: Optional[str] = Query(
                    default=None, description="Roboflow API key"
                ),
                countinference: Optional[bool] = None,
                service_secret: Optional[str] = None,
            ):
                if (
                    GCP_SERVERLESS
                    and SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE > 0
                    and isinstance(inference_request.image, list)
                    and len(inference_request.image)
                    > SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE
                ):
                    message = (
                        "The maximum number of images that can be embedded at once "
                        f"is {SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE}"
                    )
                    raise PayloadTooLargeError(message=message, public_message=message)

                request_path = (
                    body_routed_request_path(
                        endpoint="/infer/embeddings",
                        model_id=inference_request.model_id,
                    )
                    if GCP_SERVERLESS
                    else None
                )
                token = (
                    current_request_path.set(request_path)
                    if request_path is not None
                    else None
                )
                # The model row of a call that fails with a server error
                # reports its status, so the platform does not bill it.
                failure_status_token = usage_failure_status.set(
                    model_call_server_error_status
                )
                try:
                    response = process_inference_request(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                finally:
                    usage_failure_status.reset(failure_status_token)
                    if token is not None:
                        current_request_path.reset(token)

                return response

        if not LAMBDA and (LMM_ENABLED or MOONDREAM2_ENABLED):

            @app.post(
                "/infer/lmm",
                response_model=Union[
                    LMMInferenceResponse,
                    List[LMMInferenceResponse],
                    StubResponse,
                ],
                summary="Large multi-modal model infer",
                description="Run inference with the specified large multi-modal model",
                response_model_exclude_none=True,
            )
            @with_route_exceptions
            @usage_collector("request")
            def infer_lmm(
                inference_request: LMMInferenceRequest,
                api_key: Optional[str] = Query(
                    None,
                    description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                ),
                countinference: Optional[bool] = None,
                service_secret: Optional[str] = None,
            ):
                """Run inference with the specified large multi-modal model.

                Args:
                    inference_request (LMMInferenceRequest): The request containing the necessary details for LMM inference.

                Returns:
                    Union[LMMInferenceResponse, List[LMMInferenceResponse]]: The response containing the inference results.
                """
                logger.debug(f"Reached /infer/lmm")
                return process_inference_request(
                    inference_request,
                    api_key=api_key,
                    countinference=countinference,
                    service_secret=service_secret,
                )

            @app.post(
                "/infer/lmm/{model_id:path}",
                response_model=Union[
                    LMMInferenceResponse,
                    List[LMMInferenceResponse],
                    StubResponse,
                ],
                summary="Large multi-modal model infer with model ID in path",
                description="Run inference with the specified large multi-modal model. Model ID is specified in the URL path (can contain slashes).",
                response_model_exclude_none=True,
            )
            @with_route_exceptions
            @usage_collector("request")
            def infer_lmm_with_model_id(
                model_id: str,
                inference_request: LMMInferenceRequest,
                api_key: Optional[str] = Query(
                    None,
                    description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                ),
                countinference: Optional[bool] = None,
                service_secret: Optional[str] = None,
            ):
                """Run inference with the specified large multi-modal model.

                The model_id can be specified in the URL path. If model_id is also provided
                in the request body, it must match the path parameter.

                Args:
                    model_id (str): The model identifier from the URL path.
                    inference_request (LMMInferenceRequest): The request containing the necessary details for LMM inference.

                Returns:
                    Union[LMMInferenceResponse, List[LMMInferenceResponse]]: The response containing the inference results.

                Raises:
                    HTTPException: If model_id in path and request body don't match.
                """
                logger.debug(f"Reached /infer/lmm/{model_id}")

                # Validate model_id consistency between path and request body
                if (
                    inference_request.model_id is not None
                    and inference_request.model_id != model_id
                ):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Model ID mismatch: path specifies '{model_id}' but request body specifies '{inference_request.model_id}'",
                    )

                # Set the model_id from path if not in request body
                inference_request.model_id = model_id

                return process_inference_request(
                    inference_request,
                    api_key=api_key,
                    countinference=countinference,
                    service_secret=service_secret,
                )

        if not DISABLE_WORKFLOW_ENDPOINTS:

            @app.post(
                "/{workspace_name}/workflows/{workflow_id}/describe_interface",
                response_model=DescribeInterfaceResponse,
                summary="Endpoint to describe interface of predefined workflow",
                description="Checks Roboflow API for workflow definition, once acquired - describes workflow inputs and outputs",
            )
            @with_route_exceptions
            def describe_predefined_workflow_interface(
                workspace_name: str,
                workflow_id: str,
                workflow_request: PredefinedWorkflowDescribeInterfaceRequest,
            ) -> DescribeInterfaceResponse:
                workflow_request.api_key = api_key_override(workflow_request.api_key)
                if workflow_request.api_key is None:
                    raise MissingApiKeyError(
                        "Required Roboflow API key is missing. Pass it as the "
                        "`api_key` field of the request payload or as the "
                        "`Authorization: Bearer <api_key>` header."
                    )
                workflow_specification = get_workflow_specification(
                    api_key=workflow_request.api_key,
                    workspace_id=workspace_name,
                    workflow_id=workflow_id,
                    use_cache=workflow_request.use_cache,
                    workflow_version_id=workflow_request.workflow_version_id,
                )
                return handle_describe_workflows_interface(
                    definition=workflow_specification,
                )

            @app.post(
                "/workflows/describe_interface",
                response_model=DescribeInterfaceResponse,
                summary="Endpoint to describe interface of workflow given in request",
                description="Parses workflow definition and retrieves describes inputs and outputs",
            )
            @with_route_exceptions
            def describe_workflow_interface(
                workflow_request: WorkflowSpecificationDescribeInterfaceRequest,
            ) -> DescribeInterfaceResponse:
                # The handler does not consume the key, but the field was
                # required before it became Optional (header-based auth), so
                # the "key required" contract is preserved explicitly.
                workflow_request.api_key = api_key_override(workflow_request.api_key)
                if workflow_request.api_key is None:
                    raise MissingApiKeyError(
                        "Required Roboflow API key is missing. Pass it as the "
                        "`api_key` field of the request payload or as the "
                        "`Authorization: Bearer <api_key>` header."
                    )
                return handle_describe_workflows_interface(
                    definition=workflow_request.specification,
                )

            if not DISABLE_WORKFLOW_WORKLOAD_ENDPOINTS:

                @app.post(
                    "/{workspace_name}/workflows/{workflow_id}/describe_workload",
                    response_model=WorkflowIntrospection,
                    summary="[EXPERIMENTAL] Endpoint to describe compile-time workload of predefined workflow",
                    description="[EXPERIMENTAL] Checks Roboflow API for workflow definition, once acquired - inspects it structurally "
                    "and describes the graph, per-step work operations, restrictions, dependent resources and model "
                    "inventory. Nothing is executed: no block is initialised, no model is loaded and no custom Python "
                    "code is evaluated.",
                )
                @with_route_exceptions
                def describe_predefined_workflow_workload(
                    workspace_name: str,
                    workflow_id: str,
                    workflow_request: PredefinedWorkflowDescribeWorkloadRequest,
                ) -> WorkflowIntrospection:
                    workflow_request.api_key = api_key_override(
                        workflow_request.api_key
                    )
                    if workflow_request.api_key is None:
                        raise MissingApiKeyError(
                            "Required Roboflow API key is missing. Pass it as the "
                            "`api_key` field of the request payload or as the "
                            "`Authorization: Bearer <api_key>` header."
                        )
                    workflow_specification = get_workflow_specification(
                        api_key=workflow_request.api_key,
                        workspace_id=workspace_name,
                        workflow_id=workflow_id,
                        use_cache=workflow_request.use_cache,
                        workflow_version_id=workflow_request.workflow_version_id,
                    )
                    return handle_describe_workflow_workload(
                        definition=workflow_specification,
                        api_key=workflow_request.api_key,
                    )

                @app.post(
                    "/workflows/describe_workload",
                    response_model=WorkflowIntrospection,
                    summary="[EXPERIMENTAL] Endpoint to describe compile-time workload of workflow given in request",
                    description="[EXPERIMENTAL] Parses and structurally inspects the workflow definition, describing the graph, "
                    "per-step work operations, restrictions, dependent resources and model inventory. Nothing is "
                    "executed: no block is initialised, no model is loaded and no custom Python code is evaluated.",
                )
                @with_route_exceptions
                def describe_workflow_workload_route(
                    workflow_request: WorkflowSpecificationDescribeWorkloadRequest,
                ) -> WorkflowIntrospection:
                    # Mirrors `describe_workflow_interface`: the key may arrive in
                    # the body or the Bearer header, and one of the two channels is
                    # required. Here the key is also the credential the optional
                    # model-metadata lookup runs under.
                    workflow_request.api_key = api_key_override(
                        workflow_request.api_key
                    )
                    if workflow_request.api_key is None:
                        raise MissingApiKeyError(
                            "Required Roboflow API key is missing. Pass it as the "
                            "`api_key` field of the request payload or as the "
                            "`Authorization: Bearer <api_key>` header."
                        )
                    return handle_describe_workflow_workload(
                        definition=workflow_request.specification,
                        api_key=workflow_request.api_key,
                    )

            @app.post(
                "/{workspace_name}/workflows/{workflow_id}",
                response_model=WorkflowInferenceResponse,
                summary="Endpoint to run predefined workflow",
                description="Checks Roboflow API for workflow definition, once acquired - parses and executes injecting runtime parameters from request body",
            )
            @app.post(
                "/infer/workflows/{workspace_name}/{workflow_id}",
                response_model=WorkflowInferenceResponse,
                summary="[LEGACY] Endpoint to run predefined workflow",
                description="Checks Roboflow API for workflow definition, once acquired - parses and executes injecting runtime parameters from request body. This endpoint is deprecated and will be removed end of Q2 2024",
                deprecated=True,
            )
            @with_route_exceptions
            @usage_collector("request")
            def infer_from_predefined_workflow(
                workspace_name: str,
                workflow_id: str,
                workflow_request: PredefinedWorkflowInferenceRequest,
                background_tasks: BackgroundTasks,
                # Declared so FastAPI binds them and the usage decorator can read
                # the caller's billing intent - the workflow run itself needs
                # neither.
                countinference: Optional[bool] = None,
                service_secret: Optional[str] = None,
                request_source: Optional[str] = Query(
                    None,
                    alias="source",
                    description="The source of the inference request",
                ),
                request_source_info: Optional[str] = Query(
                    None,
                    alias="source_info",
                    description="The detailed source information of the inference request",
                ),
            ) -> WorkflowInferenceResponse:
                """Fetch and execute a saved workflow with request usage attribution.

                Args:
                    workspace_name (str): Workspace containing the saved workflow.
                    workflow_id (str): Identifier of the saved workflow to execute.
                    workflow_request (PredefinedWorkflowInferenceRequest):
                        Workflow inputs and execution options.
                    background_tasks (BackgroundTasks): Tasks for deferred execution
                        outside serverless environments.
                    countinference (Optional[bool]): Caller billing intent, read by
                        the usage collector.
                    service_secret (Optional[str]): Internal service credential used
                        by the usage collector to validate billing intent.
                    request_source (Optional[str]): Usage source from the ``source``
                        query parameter.
                    request_source_info (Optional[str]): Detailed usage attribution
                        from the ``source_info`` query parameter.

                Returns:
                    WorkflowInferenceResponse: Workflow outputs and execution metadata.
                """
                # TODO: get rid of async: https://github.com/roboflow/inference/issues/569
                workflow_request.api_key = api_key_override(workflow_request.api_key)
                if ENABLE_WORKFLOWS_PROFILING and workflow_request.enable_profiling:
                    profiler = BaseWorkflowsProfiler.init(
                        max_runs_in_buffer=WORKFLOWS_PROFILER_BUFFER_SIZE,
                    )
                else:
                    profiler = NullWorkflowsProfiler.init()
                with profiler.profile_execution_phase(
                    name="workflow_definition_fetching",
                    categories=["inference_package_operation"],
                ):
                    workflow_specification = get_workflow_specification(
                        api_key=workflow_request.api_key,
                        workspace_id=workspace_name,
                        workflow_id=workflow_id,
                        use_cache=workflow_request.use_cache,
                        workflow_version_id=workflow_request.workflow_version_id,
                    )
                if not workflow_request.workflow_id:
                    workflow_request.workflow_id = workflow_id
                if not workflow_specification.get("id"):
                    logger.warning(
                        "Internal workflow ID missing in specification for '%s'",
                        workflow_id,
                    )
                return process_workflow_inference_request(
                    workflow_request=workflow_request,
                    workflow_specification=workflow_specification,
                    background_tasks=(
                        background_tasks if not (LAMBDA or GCP_SERVERLESS) else None
                    ),
                    profiler=profiler,
                )

            @app.post(
                "/workflows/run",
                response_model=WorkflowInferenceResponse,
                summary="Endpoint to run workflow specification provided in payload",
                description="Parses and executes workflow specification, injecting runtime parameters from request body.",
            )
            @app.post(
                "/infer/workflows",
                response_model=WorkflowInferenceResponse,
                summary="[LEGACY] Endpoint to run workflow specification provided in payload",
                description="Parses and executes workflow specification, injecting runtime parameters from request body. This endpoint is deprecated and will be removed end of Q2 2024.",
                deprecated=True,
            )
            @with_route_exceptions
            @usage_collector("request")
            def infer_from_workflow(
                workflow_request: WorkflowSpecificationInferenceRequest,
                background_tasks: BackgroundTasks,
                # Declared so FastAPI binds them and the usage decorator can read
                # the caller's billing intent - the workflow run itself needs
                # neither.
                countinference: Optional[bool] = None,
                service_secret: Optional[str] = None,
                request_source: Optional[str] = Query(
                    None,
                    alias="source",
                    description="The source of the inference request",
                ),
                request_source_info: Optional[str] = Query(
                    None,
                    alias="source_info",
                    description="The detailed source information of the inference request",
                ),
            ) -> WorkflowInferenceResponse:
                """Execute an inline workflow with request usage attribution.

                Args:
                    workflow_request (WorkflowSpecificationInferenceRequest):
                        Workflow inputs and execution options.
                    background_tasks (BackgroundTasks): Tasks for deferred execution
                        outside serverless environments.
                    countinference (Optional[bool]): Caller billing intent, read by
                        the usage collector.
                    service_secret (Optional[str]): Internal service credential used
                        by the usage collector to validate billing intent.
                    request_source (Optional[str]): Usage source from the ``source``
                        query parameter.
                    request_source_info (Optional[str]): Detailed usage attribution
                        from the ``source_info`` query parameter.

                Returns:
                    WorkflowInferenceResponse: Workflow outputs and execution metadata.
                """
                # TODO: get rid of async: https://github.com/roboflow/inference/issues/569
                if ENABLE_WORKFLOWS_PROFILING and workflow_request.enable_profiling:
                    profiler = BaseWorkflowsProfiler.init(
                        max_runs_in_buffer=WORKFLOWS_PROFILER_BUFFER_SIZE,
                    )
                else:
                    profiler = NullWorkflowsProfiler.init()
                return process_workflow_inference_request(
                    workflow_request=workflow_request,
                    workflow_specification=workflow_request.specification,
                    background_tasks=(
                        background_tasks if not (LAMBDA or GCP_SERVERLESS) else None
                    ),
                    profiler=profiler,
                )

            @app.get(
                "/workflows/execution_engine/versions",
                response_model=ExecutionEngineVersions,
                summary="Returns available Execution Engine versions sorted from oldest to newest",
                description="Returns available Execution Engine versions sorted from oldest to newest",
            )
            @with_route_exceptions
            def get_execution_engine_versions() -> ExecutionEngineVersions:
                # TODO: get rid of async: https://github.com/roboflow/inference/issues/569
                versions = get_available_versions()
                return ExecutionEngineVersions(versions=versions)

            @app.get(
                "/workflows/blocks/describe",
                response_model=WorkflowsBlocksDescription,
                summary="[LEGACY] Endpoint to get definition of workflows blocks that are accessible",
                description="Endpoint provides detailed information about workflows building blocks that are "
                "accessible in the inference server. This information could be used to programmatically "
                "build / display workflows.",
                deprecated=True,
            )
            @with_route_exceptions
            def describe_workflows_blocks(
                request: Request,
                air_gapped: bool = Query(False),
            ) -> Union[WorkflowsBlocksDescription, Response]:
                result = handle_describe_workflows_blocks_request(
                    air_gapped=air_gapped,
                )
                return gzip_response_if_requested(request=request, response=result)

            @app.post(
                "/workflows/blocks/describe",
                response_model=WorkflowsBlocksDescription,
                summary="[EXPERIMENTAL] Endpoint to get definition of workflows blocks that are accessible",
                description="Endpoint provides detailed information about workflows building blocks that are "
                "accessible in the inference server. This information could be used to programmatically "
                "build / display workflows. Additionally - in request body one can specify list of "
                "dynamic blocks definitions which will be transformed into blocks and used to generate "
                "schemas and definitions of connections",
            )
            @with_route_exceptions
            def describe_workflows_blocks(
                request: Request,
                request_payload: Optional[DescribeBlocksRequest] = None,
                air_gapped: bool = Query(False),
            ) -> Union[WorkflowsBlocksDescription, Response]:
                # TODO: get rid of async: https://github.com/roboflow/inference/issues/569
                dynamic_blocks_definitions = None
                requested_execution_engine_version = None
                body_api_key = None
                if request_payload is not None:
                    dynamic_blocks_definitions = (
                        request_payload.dynamic_blocks_definitions
                    )
                    requested_execution_engine_version = (
                        request_payload.execution_engine_version
                    )
                    body_api_key = request_payload.api_key
                api_key = api_key_fallback(request.query_params.get("api_key", None))
                if api_key is None:
                    api_key = body_api_key
                result = handle_describe_workflows_blocks_request(
                    dynamic_blocks_definitions=dynamic_blocks_definitions,
                    requested_execution_engine_version=requested_execution_engine_version,
                    api_key=api_key,
                    air_gapped=air_gapped,
                )
                return gzip_response_if_requested(request=request, response=result)

            @app.get(
                "/workflows/definition/schema",
                response_model=WorkflowsBlocksSchemaDescription,
                summary="Endpoint to fetch the workflows block schema",
                description="Endpoint to fetch the schema of all available blocks. This information can be "
                "used to validate workflow definitions and suggest syntax in the JSON editor.",
            )
            @with_route_exceptions
            def get_workflow_schema(
                request: Request,
            ) -> WorkflowsBlocksSchemaDescription:
                result = WorkflowsBlocksSchemaDescription(
                    schema=build_workflow_blocks_schema()
                )
                return gzip_response_if_requested(request, response=result)

            @app.post(
                "/workflows/blocks/dynamic_outputs",
                response_model=List[OutputDefinition],
                summary="[EXPERIMENTAL] Endpoint to get definition of dynamic output for workflow step",
                description="Endpoint to be used when step outputs can be discovered only after "
                "filling manifest with data.",
            )
            @with_route_exceptions
            def get_dynamic_block_outputs(
                step_manifest: Dict[str, Any],
            ) -> List[OutputDefinition]:
                # TODO: get rid of async: https://github.com/roboflow/inference/issues/569
                # Potentially TODO: dynamic blocks do not support dynamic outputs, but if it changes
                # we need to provide dynamic blocks manifests here
                dummy_workflow_definition = {
                    "version": "1.0",
                    "inputs": [],
                    "steps": [step_manifest],
                    "outputs": [],
                }
                available_blocks = load_workflow_blocks()
                parsed_definition = parse_workflow_definition(
                    raw_workflow_definition=dummy_workflow_definition,
                    available_blocks=available_blocks,
                )
                parsed_manifest = parsed_definition.steps[0]
                return parsed_manifest.get_actual_outputs()

            @app.post(
                "/workflows/validate",
                response_model=WorkflowValidationStatus,
                summary="[EXPERIMENTAL] Endpoint to validate",
                description="Endpoint provides a way to check validity of JSON workflow definition.",
            )
            @with_route_exceptions
            def validate_workflow(
                specification: dict,
                api_key: Optional[str] = Query(
                    None,
                    description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                ),
            ) -> WorkflowValidationStatus:
                # TODO: get rid of async: https://github.com/roboflow/inference/issues/569
                api_key = api_key_fallback(api_key)
                step_execution_mode = StepExecutionMode(WORKFLOWS_STEP_EXECUTION_MODE)
                workflow_init_parameters = install_workflows_platform_bindings(
                    {
                        "workflows_core.model_manager": ModelManagerModelsProvider(
                            model_manager
                        ),
                        "workflows_core.api_key": api_key,
                        "workflows_core.background_tasks": None,
                        "workflows_core.step_execution_mode": step_execution_mode,
                        "workflows_core.execution_observer": UsageTrackingExecutionObserver(),
                        "workflows_core.configuration": server_workflows_configuration(),
                    }
                )
                bind_image_codec(workflow_init_parameters)
                execution_engine = ExecutionEngine.init(
                    workflow_definition=specification,
                    init_parameters=workflow_init_parameters,
                    max_concurrent_steps=WORKFLOWS_MAX_CONCURRENT_STEPS,
                    prevent_local_images_loading=True,
                    step_error_handler=resolve_step_error_handler(),
                )
                # Validation never runs the workflow, so no sink task can still need
                # a block: release what the initialised blocks hold right away.
                execution_engine.close()
                return WorkflowValidationStatus(status="ok")

        if WEBRTC_WORKER_ENABLED:

            @app.post(
                "/initialise_webrtc_worker",
                response_model=InitializeWebRTCResponse,
                summary="[EXPERIMENTAL] Establishes WebRTC peer connection and processes video stream in spawned process or modal function",
                description="[EXPERIMENTAL] Establishes WebRTC peer connection and processes video stream in spawned process or modal function",
            )
            @with_route_exceptions_async
            async def initialise_webrtc_worker(
                request: WebRTCWorkerRequest,
                r: Request,
            ) -> InitializeWebRTCResponse:
                request.api_key = api_key_override(request.api_key)
                if str(r.headers.get("origin")).lower() == BUILDER_ORIGIN.lower():
                    if re.search(
                        r"^https://[^.]+\.roboflow\.[^./]+/", str(r.url).lower()
                    ):
                        request.is_preview = True

                expiry = getattr(r.state, "workflow_grant_expires_at", None)
                if request.api_key and request.api_key.startswith("wfgr_"):
                    # Older streamvision packages cannot enforce the deadline.
                    bind = getattr(request, "bind_workflow_grant", None)
                    if bind is None or not bind(expiry):
                        raise RoboflowAPINotAuthorizedError(
                            "Invalid stream authorization"
                        )

                logger.debug("Received initialise_webrtc_worker request")
                worker_result: WebRTCWorkerResult = await start_worker(
                    webrtc_request=request,
                )
                if expiry is not None and expiry <= time.time():
                    raise RoboflowAPINotAuthorizedError("Stream authorization expired")

                if worker_result.exception_type is not None:
                    if (
                        worker_result.exception_type
                        == "WorkflowUsageReportingUnavailable"
                    ):
                        raise HTTPException(
                            status_code=503,
                            detail="Workflow usage reporting unavailable.",
                        )
                    if worker_result.exception_type == "WorkflowSyntaxError":
                        # Reconstruct exception from serialized worker result.
                        # We dynamically create an exception class to preserve
                        # the original type name (e.g., "ValidationError") for
                        # the inner_error_type property, since exceptions can't
                        # be pickled across the worker process boundary.
                        inner_error = None
                        if worker_result.inner_error and worker_result.inner_error_type:
                            inner_error = type(
                                worker_result.inner_error_type,
                                (Exception,),
                                {},
                            )(worker_result.inner_error)

                        blocks_errors = None
                        if worker_result.blocks_errors:
                            blocks_errors = [
                                WorkflowBlockError(**be)
                                for be in worker_result.blocks_errors
                            ]
                        raise WorkflowSyntaxError(
                            public_message=worker_result.error_message,
                            context=worker_result.error_context,
                            inner_error=inner_error,
                            blocks_errors=blocks_errors,
                        )
                    if worker_result.exception_type == "WorkflowError":
                        raise WorkflowError(
                            public_message=worker_result.error_message,
                            context=worker_result.error_context,
                        )
                    expected_exceptions = {
                        "Exception": Exception,
                        "KeyError": KeyError,
                        "MissingApiKeyError": MissingApiKeyError,
                        "NotImplementedError": NotImplementedError,
                        "RoboflowAPINotAuthorizedError": RoboflowAPINotAuthorizedError,
                        "RoboflowAPINotNotFoundError": RoboflowAPINotNotFoundError,
                        "ValidationError": ValidationError,
                        "WebRTCConfigurationError": WebRTCConfigurationError,
                    }
                    exc = expected_exceptions.get(
                        worker_result.exception_type, Exception
                    )(worker_result.error_message)
                    logger.error(
                        f"Initialise webrtc worker failed with %s: %s",
                        worker_result.exception_type,
                        worker_result.error_message,
                    )
                    raise exc
                logger.debug("Returning initialise_webrtc_worker response")
                return InitializeWebRTCResponse(
                    context=CommandContext(),
                    status=OperationStatus.SUCCESS,
                    sdp=worker_result.answer.sdp,
                    type=worker_result.answer.type,
                )

            @app.post(
                "/webrtc/session/heartbeat",
                summary="WebRTC session heartbeat",
            )
            @with_route_exceptions_async
            async def webrtc_session_heartbeat(
                request: WebRTCSessionHeartbeatRequest,
            ) -> dict:
                """Receive heartbeat for an active WebRTC session.

                This endpoint is called periodically to indicate
                that their session is still active. The session will be removed from
                the quota count if no heartbeat is received within the TTL period.

                Requires api_key for authentication.
                """
                request.api_key = api_key_override(request.api_key)
                if request.api_key is None:
                    raise HTTPException(
                        status_code=401,
                        detail={"status": "error", "message": "unauthorized"},
                    )
                try:
                    workspace_id = await get_roboflow_workspace_async(
                        api_key=request.api_key
                    )
                except (RoboflowAPINotAuthorizedError, WorkspaceLoadError):
                    raise HTTPException(
                        status_code=401,
                        detail={"status": "error", "message": "unauthorized"},
                    )
                if not workspace_id:
                    raise HTTPException(
                        status_code=500,
                        detail={
                            "status": "error",
                            "message": "failed to retrieve workspace",
                        },
                    )

                session_refreshed = refresh_webrtc_session(
                    workspace_id=workspace_id,
                    session_id=request.session_id,
                )
                if not session_refreshed:
                    raise HTTPException(
                        status_code=404,
                        detail={"status": "error", "message": "session not found"},
                    )
                return {"status": "ok"}

            @app.post(
                "/webrtc/session/heartbeat/end",
                summary="End WebRTC session",
            )
            @with_route_exceptions_async
            async def webrtc_session_end(
                request: WebRTCSessionHeartbeatRequest,
            ) -> dict:
                """End a WebRTC session and immediately free the quota slot.

                Requires api_key for authentication.
                """
                request.api_key = api_key_override(request.api_key)
                if request.api_key is None:
                    raise HTTPException(
                        status_code=401,
                        detail={"status": "error", "message": "unauthorized"},
                    )
                try:
                    workspace_id = await get_roboflow_workspace_async(
                        api_key=request.api_key
                    )
                except (RoboflowAPINotAuthorizedError, WorkspaceLoadError):
                    raise HTTPException(
                        status_code=401,
                        detail={"status": "error", "message": "unauthorized"},
                    )
                if not workspace_id:
                    raise HTTPException(
                        status_code=500,
                        detail={
                            "status": "error",
                            "message": "failed to retrieve workspace",
                        },
                    )

                deregister_webrtc_session(
                    workspace_id=workspace_id,
                    session_id=request.session_id,
                )
                return {"status": "ok"}

        if ENABLE_STREAM_API:

            @app.get(
                "/inference_pipelines/list",
                response_model=ListPipelinesResponse,
                summary="[EXPERIMENTAL] List active InferencePipelines",
                description="[EXPERIMENTAL] Listing all active InferencePipelines processing videos",
            )
            @with_route_exceptions_async
            async def list_pipelines(_: Request) -> ListPipelinesResponse:
                return await self.stream_manager_client.list_pipelines()

            @app.get(
                "/inference_pipelines/{pipeline_id}/status",
                response_model=InferencePipelineStatusResponse,
                summary="[EXPERIMENTAL] Get status of InferencePipeline",
                description="[EXPERIMENTAL] Get status of InferencePipeline",
            )
            @with_route_exceptions_async
            async def get_status(pipeline_id: str) -> InferencePipelineStatusResponse:
                return await self.stream_manager_client.get_status(
                    pipeline_id=pipeline_id
                )

            @app.post(
                "/inference_pipelines/initialise",
                response_model=CommandResponse,
                summary="[EXPERIMENTAL] Starts new InferencePipeline",
                description="[EXPERIMENTAL] Starts new InferencePipeline",
            )
            @with_route_exceptions_async
            async def initialise(request: InitialisePipelinePayload) -> CommandResponse:
                request.api_key = api_key_override(request.api_key)
                return await self.stream_manager_client.initialise_pipeline(
                    initialisation_request=request
                )

            @app.post(
                "/inference_pipelines/initialise_webrtc",
                response_model=InitializeWebRTCPipelineResponse,
                summary="[EXPERIMENTAL] Establishes WebRTC peer connection and starts new InferencePipeline consuming video track",
                description="[EXPERIMENTAL] Establishes WebRTC peer connection and starts new InferencePipeline consuming video track",
            )
            @with_route_exceptions_async
            async def initialise_webrtc_inference_pipeline(
                request: InitialiseWebRTCPipelinePayload,
            ) -> CommandResponse:
                request.api_key = api_key_override(request.api_key)
                logger.debug("Received initialise webrtc inference pipeline request")
                resp = await self.stream_manager_client.initialise_webrtc_pipeline(
                    initialisation_request=request
                )
                logger.debug("Returning initialise webrtc inference pipeline response")
                return resp

            @app.post(
                "/inference_pipelines/{pipeline_id}/pause",
                response_model=CommandResponse,
                summary="[EXPERIMENTAL] Pauses the InferencePipeline",
                description="[EXPERIMENTAL] Pauses the InferencePipeline",
            )
            @with_route_exceptions_async
            async def pause(pipeline_id: str) -> CommandResponse:
                return await self.stream_manager_client.pause_pipeline(
                    pipeline_id=pipeline_id
                )

            @app.post(
                "/inference_pipelines/{pipeline_id}/resume",
                response_model=CommandResponse,
                summary="[EXPERIMENTAL] Resumes the InferencePipeline",
                description="[EXPERIMENTAL] Resumes the InferencePipeline",
            )
            @with_route_exceptions_async
            async def resume(pipeline_id: str) -> CommandResponse:
                return await self.stream_manager_client.resume_pipeline(
                    pipeline_id=pipeline_id
                )

            @app.post(
                "/inference_pipelines/{pipeline_id}/terminate",
                response_model=CommandResponse,
                summary="[EXPERIMENTAL] Terminates the InferencePipeline",
                description="[EXPERIMENTAL] Terminates the InferencePipeline",
            )
            @with_route_exceptions_async
            async def terminate(pipeline_id: str) -> CommandResponse:
                return await self.stream_manager_client.terminate_pipeline(
                    pipeline_id=pipeline_id
                )

            @app.get(
                "/inference_pipelines/{pipeline_id}/consume",
                response_model=ConsumePipelineResponse,
                summary="[EXPERIMENTAL] Consumes InferencePipeline result",
                description="[EXPERIMENTAL] Consumes InferencePipeline result",
            )
            @with_route_exceptions_async
            async def consume(
                pipeline_id: str,
                request: Optional[ConsumeResultsPayload] = None,
            ) -> ConsumePipelineResponse:
                if request is None:
                    request = ConsumeResultsPayload()
                return await self.stream_manager_client.consume_pipeline_result(
                    pipeline_id=pipeline_id,
                    excluded_fields=request.excluded_fields,
                )

        class ModelInitState:
            """Class to track model initialization state."""

            def __init__(self):
                self.is_ready = False
                self.lock = Lock()  # For thread-safe updates
                self.initialization_errors = []  # Track errors per model

        model_init_state = ModelInitState()

        should_preload = PRELOAD_MODELS or PINNED_MODELS
        if not should_preload:
            model_init_state.is_ready = True

        # Enable preloading models at startup
        if should_preload:

            def initialize_models(state: ModelInitState):
                """Perform asynchronous initialization tasks to load models."""

                def load_model(model_id):
                    t_start = time.perf_counter()
                    de_aliased = resolve_roboflow_model_alias(model_id=model_id)
                    model_id_alias = model_id if de_aliased != model_id else None
                    loaded_model_id = model_id_alias or de_aliased
                    logger.info(
                        f"Preload: starting model load for '{model_id}' (resolved: '{de_aliased}')"
                    )
                    if (
                        PINNED_MODELS
                        and model_id in PINNED_MODELS
                        and hasattr(self.model_manager, "pin_model")
                    ):
                        self.model_manager.pin_model(loaded_model_id)

                    try:
                        self.model_manager.add_model(
                            de_aliased,
                            PRELOAD_API_KEY,
                            model_id_alias=model_id_alias,
                        )
                        load_time = time.perf_counter() - t_start
                        logger.info(
                            f"Preload: model '{model_id}' loaded successfully in {load_time:.1f}s"
                        )
                    except Exception as e:
                        load_time = time.perf_counter() - t_start
                        reason = _redact_credentials(
                            str(e),
                            credentials=(
                                PRELOAD_API_KEY,
                                ROBOFLOW_INTERNAL_SERVICE_SECRET,
                            ),
                        )
                        error_msg = f"Preload: error loading model '{model_id}' after {load_time:.1f}s: {reason}"
                        logger.error(error_msg)
                        with state.lock:
                            state.initialization_errors.append((model_id, reason))
                        return

                all_models = list(
                    dict.fromkeys((PRELOAD_MODELS or []) + (PINNED_MODELS or []))
                )
                if all_models:
                    # Create tasks for each model to be loaded
                    model_loading_executor = ThreadPoolExecutor(max_workers=2)
                    loaded_futures: List[Tuple[str, Future]] = []
                    for model_id in all_models:
                        future = model_loading_executor.submit(
                            load_model, model_id=model_id
                        )
                        loaded_futures.append((model_id, future))

                    for model_id, future in loaded_futures:
                        try:
                            future.result(timeout=300)
                        except (
                            TimeoutError,
                            CancelledError,
                            concurrent.futures.TimeoutError,
                        ):
                            state.initialization_errors.append(
                                (
                                    model_id,
                                    "Could not finalise model loading before timeout",
                                )
                            )
                            future.cancel()
                        except Exception as e:
                            reason = _redact_credentials(
                                str(e),
                                credentials=(
                                    PRELOAD_API_KEY,
                                    ROBOFLOW_INTERNAL_SERVICE_SECRET,
                                ),
                            )
                            logger.error(
                                f"Preload: unexpected error for model '{model_id}': {reason}"
                            )
                            with state.lock:
                                state.initialization_errors.append((model_id, reason))

                # Update the readiness state in a thread-safe manner
                with state.lock:
                    state.is_ready = True

            @app.on_event("startup")
            def startup_model_init():
                """Initialize the models on startup."""
                startup_thread = Thread(
                    target=initialize_models, args=(model_init_state,), daemon=True
                )
                startup_thread.start()
                logger.info("Model initialization started in the background.")

        if HTTP_API_THREADPOOL_WORKERS:

            @app.on_event("startup")
            async def adjust_http_threadpool_size():
                """Resize the anyio thread pool serving sync HTTP handlers."""
                import anyio.to_thread

                limiter = anyio.to_thread.current_default_thread_limiter()
                limiter.total_tokens = HTTP_API_THREADPOOL_WORKERS
                logger.info(
                    "HTTP API thread pool resized to %s threads",
                    HTTP_API_THREADPOOL_WORKERS,
                )

        # Attach health/readiness endpoints
        @app.get("/readiness", status_code=200)
        def readiness(
            state: ModelInitState = Depends(lambda: model_init_state),
        ):
            """Readiness endpoint for Kubernetes readiness probe."""
            with state.lock:
                if state.is_ready:
                    return {"status": "ready"}
                else:
                    return JSONResponse(
                        content={"status": "not ready"}, status_code=503
                    )

        @app.get("/healthz", status_code=200)
        def healthz():
            """Health endpoint for Kubernetes liveness probe.

            Verifies CUDA context health when running on GPU. Returns 503 if
            CUDA is corrupted (unrecoverable - requires process restart).
            """
            from inference.core.utils.cuda_health import check_cuda_health

            is_healthy, error = check_cuda_health()
            if is_healthy:
                return {"status": "healthy"}
            else:
                logger.error("CUDA health check failed: %s", error)
                return JSONResponse(
                    content={
                        "status": "unhealthy",
                        "reason": "cuda_error",
                    },
                    status_code=503,
                )

        if CORE_MODELS_ENABLED:
            if CORE_MODEL_CLIP_ENABLED:

                @app.post(
                    "/clip/embed_image",
                    response_model=ClipEmbeddingResponse,
                    summary="CLIP Image Embeddings",
                    description="Run the Open AI CLIP model to embed image data.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def clip_embed_image(
                    inference_request: ClipImageEmbeddingRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Embeds image data using the OpenAI CLIP model.

                    Args:
                        inference_request (ClipImageEmbeddingRequest): The request containing the image to be embedded.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        ClipEmbeddingResponse: The response containing the embedded image.
                    """
                    logger.debug(f"Reached /clip/embed_image")
                    clip_model_id = load_clip_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    response = self.model_manager.infer_from_request_sync(
                        clip_model_id, inference_request
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(clip_model_id, actor)
                    return response

                @app.post(
                    "/clip/embed_text",
                    response_model=ClipEmbeddingResponse,
                    summary="CLIP Text Embeddings",
                    description="Run the Open AI CLIP model to embed text data.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def clip_embed_text(
                    inference_request: ClipTextEmbeddingRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Embeds text data using the OpenAI CLIP model.

                    Args:
                        inference_request (ClipTextEmbeddingRequest): The request containing the text to be embedded.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        ClipEmbeddingResponse: The response containing the embedded text.
                    """
                    logger.debug(f"Reached /clip/embed_text")
                    clip_model_id = load_clip_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    response = self.model_manager.infer_from_request_sync(
                        clip_model_id, inference_request
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(clip_model_id, actor)
                    return response

                @app.post(
                    "/clip/compare",
                    response_model=ClipCompareResponse,
                    summary="CLIP Compare",
                    description="Run the Open AI CLIP model to compute similarity scores.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def clip_compare(
                    inference_request: ClipCompareRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Computes similarity scores using the OpenAI CLIP model.

                    Args:
                        inference_request (ClipCompareRequest): The request containing the data to be compared.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        ClipCompareResponse: The response containing the similarity scores.
                    """
                    logger.debug(f"Reached /clip/compare")
                    clip_model_id = load_clip_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    response = self.model_manager.infer_from_request_sync(
                        clip_model_id, inference_request
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(clip_model_id, actor, n=2)
                    return response

            if CORE_MODEL_PE_ENABLED:

                @app.post(
                    "/perception_encoder/embed_image",
                    response_model=PerceptionEncoderEmbeddingResponse,
                    summary="PE Image Embeddings",
                    description="Run the Meta Perception Encoder model to embed image data.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def pe_embed_image(
                    inference_request: PerceptionEncoderImageEmbeddingRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Embeds image data using the Perception Encoder PE model.

                    Args:
                        inference_request (PerceptionEncoderImageEmbeddingRequest): The request containing the image to be embedded.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        PerceptionEncoderEmbeddingResponse: The response containing the embedded image.
                    """
                    logger.debug(f"Reached /perception_encoder/embed_image")
                    pe_model_id = load_pe_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    response = self.model_manager.infer_from_request_sync(
                        pe_model_id, inference_request
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(pe_model_id, actor)
                    return response

                @app.post(
                    "/perception_encoder/embed_text",
                    response_model=PerceptionEncoderEmbeddingResponse,
                    summary="Perception Encoder Text Embeddings",
                    description="Run the Meta Perception Encoder model to embed text data.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def pe_embed_text(
                    inference_request: PerceptionEncoderTextEmbeddingRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Embeds text data using the Meta Perception Encoder model.

                    Args:
                        inference_request (PerceptionEncoderTextEmbeddingRequest): The request containing the text to be embedded.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        PerceptionEncoderEmbeddingResponse: The response containing the embedded text.
                    """
                    logger.debug(f"Reached /perception_encoder/embed_text")
                    pe_model_id = load_pe_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    response = self.model_manager.infer_from_request_sync(
                        pe_model_id, inference_request
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(pe_model_id, actor)
                    return response

                @app.post(
                    "/perception_encoder/compare",
                    response_model=PerceptionEncoderCompareResponse,
                    summary="Perception Encoder Compare",
                    description="Run the Meta Perception Encoder model to compute similarity scores.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def pe_compare(
                    inference_request: PerceptionEncoderCompareRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Computes similarity scores using the Meta Perception Encoder model.

                    Args:
                        inference_request (PerceptionEncoderCompareRequest): The request containing the data to be compared.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        PerceptionEncoderCompareResponse: The response containing the similarity scores.
                    """
                    logger.debug(f"Reached /perception_encoder/compare")
                    pe_model_id = load_pe_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    response = self.model_manager.infer_from_request_sync(
                        pe_model_id, inference_request
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(pe_model_id, actor, n=2)
                    return response

            if CORE_MODEL_GROUNDINGDINO_ENABLED:

                @app.post(
                    "/grounding_dino/infer",
                    response_model=ObjectDetectionInferenceResponse,
                    summary="Grounding DINO inference.",
                    description="Run the Grounding DINO zero-shot object detection model.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def grounding_dino_infer(
                    inference_request: GroundingDINOInferenceRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Embeds image data using the Grounding DINO model.

                    Args:
                        inference_request GroundingDINOInferenceRequest): The request containing the image on which to run object detection.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        ObjectDetectionInferenceResponse: The object detection response.
                    """
                    logger.debug(f"Reached /grounding_dino/infer")
                    grounding_dino_model_id = load_grounding_dino_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    response = self.model_manager.infer_from_request_sync(
                        grounding_dino_model_id, inference_request
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(grounding_dino_model_id, actor)
                    return response

            if CORE_MODEL_YOLO_WORLD_ENABLED:

                @app.post(
                    "/yolo_world/infer",
                    response_model=ObjectDetectionInferenceResponse,
                    summary="YOLO-World inference.",
                    description="Run the YOLO-World zero-shot object detection model.",
                    response_model_exclude_none=True,
                )
                @with_route_exceptions
                @usage_collector("request")
                def yolo_world_infer(
                    inference_request: YOLOWorldInferenceRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Runs the YOLO-World zero-shot object detection model.

                    Args:
                        inference_request (YOLOWorldInferenceRequest): The request containing the image on which to run object detection.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        ObjectDetectionInferenceResponse: The object detection response.
                    """
                    logger.debug(f"Reached /yolo_world/infer. Loading model")
                    yolo_world_model_id = load_yolo_world_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    logger.debug("YOLOWorld model loaded. Staring the inference.")
                    response = self.model_manager.infer_from_request_sync(
                        yolo_world_model_id, inference_request
                    )
                    logger.debug("YOLOWorld prediction available.")
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(yolo_world_model_id, actor)
                        logger.debug("Usage of YOLOWorld denoted.")
                    return response

            if CORE_MODEL_DOCTR_ENABLED:

                @app.post(
                    "/doctr/ocr",
                    response_model=Union[
                        OCRInferenceResponse, List[OCRInferenceResponse]
                    ],
                    summary="DocTR OCR response",
                    description="Run the DocTR OCR model to retrieve text in an image.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def doctr_retrieve_text(
                    inference_request: DoctrOCRInferenceRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Embeds image data using the DocTR model.

                    Args:
                        inference_request (M.DoctrOCRInferenceRequest): The request containing the image from which to retrieve text.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        OCRInferenceResponse: The response containing the embedded image.
                    """
                    logger.debug(f"Reached /doctr/ocr")
                    doctr_model_id = load_doctr_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    response = self.model_manager.infer_from_request_sync(
                        doctr_model_id, inference_request
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(doctr_model_id, actor)
                    return orjson_response_keeping_parent_id(response)

            if CORE_MODEL_EASYOCR_ENABLED:

                @app.post(
                    "/easy_ocr/ocr",
                    response_model=Union[
                        OCRInferenceResponse, List[OCRInferenceResponse]
                    ],
                    summary="EasyOCR OCR response",
                    description="Run the EasyOCR model to retrieve text in an image.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def easy_ocr_retrieve_text(
                    inference_request: EasyOCRInferenceRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Embeds image data using the EasyOCR model.

                    Args:
                        inference_request (EasyOCRInferenceRequest): The request containing the image from which to retrieve text.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        OCRInferenceResponse: The response containing the embedded image.
                    """
                    logger.debug(f"Reached /easy_ocr/ocr")
                    easy_ocr_model_id = load_easy_ocr_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    response = self.model_manager.infer_from_request_sync(
                        easy_ocr_model_id, inference_request
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(easy_ocr_model_id, actor)
                    return orjson_response_keeping_parent_id(response)

            if CORE_MODEL_SAM_ENABLED:

                @app.post(
                    "/sam/embed_image",
                    response_model=SamEmbeddingResponse,
                    summary="SAM Image Embeddings",
                    description="Run the Meta AI Segmant Anything Model to embed image data.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def sam_embed_image(
                    inference_request: SamEmbeddingRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Embeds image data using the Meta AI Segmant Anything Model (SAM).

                    Args:
                        inference_request (SamEmbeddingRequest): The request containing the image to be embedded.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        M.SamEmbeddingResponse or Response: The response containing the embedded image.
                    """
                    logger.debug(f"Reached /sam/embed_image")
                    sam_model_id = load_sam_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    model_response = self.model_manager.infer_from_request_sync(
                        sam_model_id, inference_request
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(sam_model_id, actor)
                    if inference_request.format == "binary":
                        return Response(
                            content=model_response.embeddings,
                            headers={"Content-Type": "application/octet-stream"},
                        )
                    return model_response

                @app.post(
                    "/sam/segment_image",
                    response_model=SamSegmentationResponse,
                    summary="SAM Image Segmentation",
                    description="Run the Meta AI Segmant Anything Model to generate segmenations for image data.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def sam_segment_image(
                    inference_request: SamSegmentationRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Generates segmentations for image data using the Meta AI Segmant Anything Model (SAM).

                    Args:
                        inference_request (SamSegmentationRequest): The request containing the image to be segmented.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        M.SamSegmentationResponse or Response: The response containing the segmented image.
                    """
                    logger.debug(f"Reached /sam/segment_image")
                    sam_model_id = load_sam_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    model_response = self.model_manager.infer_from_request_sync(
                        sam_model_id, inference_request
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(sam_model_id, actor)
                    if inference_request.format == "binary":
                        return Response(
                            content=model_response,
                            headers={"Content-Type": "application/octet-stream"},
                        )
                    return model_response

            if CORE_MODEL_SAM2_ENABLED:

                @app.post(
                    "/sam2/embed_image",
                    response_model=Sam2EmbeddingResponse,
                    summary="SAM2 Image Embeddings",
                    description="Run the Meta AI Segment Anything 2 Model to embed image data.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def sam2_embed_image(
                    inference_request: Sam2EmbeddingRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Embeds image data using the Meta AI Segment Anything Model (SAM).

                    Args:
                        inference_request (SamEmbeddingRequest): The request containing the image to be embedded.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        M.Sam2EmbeddingResponse or Response: The response affirming the image has been embedded
                    """
                    logger.debug(f"Reached /sam2/embed_image")
                    sam2_model_id = load_sam2_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    model_response = self.model_manager.infer_from_request_sync(
                        sam2_model_id, inference_request
                    )
                    return model_response

                @app.post(
                    "/sam2/segment_image",
                    response_model=Sam2SegmentationResponse,
                    summary="SAM2 Image Segmentation",
                    description="Run the Meta AI Segment Anything 2 Model to generate segmenations for image data.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def sam2_segment_image(
                    inference_request: Sam2SegmentationRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Generates segmentations for image data using the Meta AI Segment Anything Model (SAM).

                    Args:
                        inference_request (Sam2SegmentationRequest): The request containing the image to be segmented.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        M.SamSegmentationResponse or Response: The response containing the segmented image.
                    """
                    logger.debug(f"Reached /sam2/segment_image")
                    sam2_model_id = load_sam2_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    model_response = self.model_manager.infer_from_request_sync(
                        sam2_model_id, inference_request
                    )
                    if inference_request.format == "binary":
                        return Response(
                            content=model_response,
                            headers={"Content-Type": "application/octet-stream"},
                        )
                    return model_response

            if CORE_MODEL_SAM3_ENABLED:

                @app.post(
                    "/sam3/embed_image",
                    response_model=Sam3EmbeddingResponse,
                    summary="Seg preview Image Embeddings",
                    description="Run the  Model to embed image data.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def sam3_embed_image(
                    inference_request: Sam2EmbeddingRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    logger.debug(f"Reached /sam3/embed_image")

                    inference_request.model_id = "sam3/sam3_interactive"
                    api_key = api_key_fallback(api_key)
                    if api_key:
                        inference_request.api_key = api_key

                    if SAM3_EXEC_MODE == "remote":
                        raise HTTPException(
                            status_code=501,
                            detail="SAM3 embedding is not supported in remote execution mode.",
                        )

                    self.model_manager.add_model(
                        "sam3/sam3_interactive",
                        api_key=api_key,
                        endpoint_type=ModelEndpointType.CORE_MODEL,
                        countinference=countinference,
                        service_secret=service_secret,
                    )

                    model_response = self.model_manager.infer_from_request_sync(
                        "sam3/sam3_interactive", inference_request
                    )
                    return model_response

            if CORE_MODEL_SAM3_ENABLED:

                @app.post(
                    "/sam3/concept_segment",
                    response_model=Sam3SegmentationResponse,
                    summary="SAM3 PCS (promptable concept segmentation)",
                    description="Run the SAM3 PCS (promptable concept segmentation) to generate segmentations for image data.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def sam3_segment_image(
                    inference_request: Sam3SegmentationRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                    # Distinct param names aliased to the real query keys: declaring these
                    # as `source` / `source_info` would land them in the usage collector's
                    # func_kwargs and override roboflow_service_name (e.g.
                    # async-serverless-gpu) with the feature tag. We only want them
                    # persisted on the request (and thus in resource_details).
                    request_source: Optional[str] = Query(
                        None,
                        alias="source",
                        description="The source of the inference request",
                    ),
                    request_source_info: Optional[str] = Query(
                        None,
                        alias="source_info",
                        description="The detailed source information of the inference request",
                    ),
                ):
                    if request_source is not None:
                        inference_request.source = request_source
                    if request_source_info is not None:
                        inference_request.source_info = request_source_info
                    api_key = api_key_fallback(api_key)
                    if api_key:
                        inference_request.api_key = api_key

                    if not SAM3_FINE_TUNED_MODELS_ENABLED:
                        if not inference_request.model_id.startswith("sam3/"):
                            raise ModelDeploymentNotSupportedError(
                                FINE_TUNED_SAM3_DEPLOYMENT_ERROR
                            )

                    if SAM3_EXEC_MODE == "remote":
                        if inference_request.format == "binary":
                            # The proxy answers JSON, which cannot carry binary masks.
                            raise HTTPException(
                                status_code=501,
                                detail="Binary SAM3 masks are not supported in remote execution mode.",
                            )
                        endpoint = f"{API_BASE_URL}/inferenceproxy/seg-preview"

                        # Construct payload for remote API
                        # The remote API expects:
                        # {
                        #     "image": {"type": "base64", "value": ...},
                        #     "prompts": [{"type": "text", "text": ...}, ...],
                        #     "output_prob_thresh": ...
                        # }

                        # Extract prompts from request
                        http_prompts = []
                        for prompt in inference_request.prompts:
                            p_dict = prompt.dict(exclude_none=True)
                            # Ensure type is set if missing (default to text if text is present)
                            if "type" not in p_dict:
                                if "text" in p_dict:
                                    p_dict["type"] = "text"
                            http_prompts.append(p_dict)

                        # Prepare image
                        # inference_request.image is InferenceRequestImage
                        if inference_request.image.type == "base64":
                            http_image = {
                                "type": "base64",
                                "value": inference_request.image.value,
                            }
                        elif inference_request.image.type == "url":
                            http_image = {
                                "type": "url",
                                "value": inference_request.image.value,
                            }
                        elif inference_request.image.type == "numpy":
                            # Numpy not supported for remote proxy easily without serialization,
                            # but InferenceRequestImage usually comes as base64/url in HTTP API.
                            # If it is numpy, we might need to handle it, but for now assume base64/url.
                            # If it's numpy, it's likely from internal call, but this is HTTP API.
                            http_image = {
                                "type": "numpy",
                                "value": inference_request.image.value,
                            }
                        else:
                            http_image = {
                                "type": inference_request.image.type,
                                "value": inference_request.image.value,
                            }

                        payload = {
                            "image": http_image,
                            "prompts": http_prompts,
                            "output_prob_thresh": inference_request.output_prob_thresh,
                            "nms_iou_threshold": inference_request.nms_iou_threshold,
                            "format": inference_request.format,
                            "source": inference_request.source,
                            "source_info": inference_request.source_info,
                        }

                        try:
                            if is_workflow_grant(inference_request.api_key):
                                result = post_to_roboflow_api(
                                    endpoint="inferenceproxy/seg-preview",
                                    api_key=inference_request.api_key,
                                    payload=segmentation_payload(payload),
                                    http_errors_handlers=_SEGMENTATION_REFUSALS,
                                )
                                return Sam3SegmentationResponse(**result)
                            headers = {"Content-Type": "application/json"}
                            if ROBOFLOW_INTERNAL_SERVICE_NAME:
                                headers["X-Roboflow-Internal-Service-Name"] = (
                                    ROBOFLOW_INTERNAL_SERVICE_NAME
                                )
                            if ROBOFLOW_INTERNAL_SERVICE_SECRET:
                                headers["X-Roboflow-Internal-Service-Secret"] = (
                                    ROBOFLOW_INTERNAL_SERVICE_SECRET
                                )

                            headers = build_roboflow_api_headers(
                                explicit_headers=headers
                            )

                            response = requests.post(
                                wrap_url(
                                    f"{endpoint}?api_key={inference_request.api_key}"
                                ),
                                json=payload,
                                headers=headers,
                                timeout=60,
                            )
                            api_key_safe_raise_for_status(response=response)
                            resp_json = response.json()

                            # The remote API returns the same structure as Sam3SegmentationResponse
                            return Sam3SegmentationResponse(**resp_json)

                        except WorkflowSegmentationError as error:
                            raise HTTPException(
                                status_code=error.status_code,
                                detail="Delegated segmentation refused",
                            ) from None
                        except Exception as e:
                            # exception texts embed the request URL (and with it
                            # the resolved api_key) - redact before logging and
                            # keep the client-facing detail generic
                            logger.error(
                                "SAM3 remote request failed: %s",
                                deduct_api_key_from_string(value=str(e)),
                            )
                            raise HTTPException(
                                status_code=500,
                                detail="SAM3 remote request failed.",
                            )

                    if inference_request.model_id.startswith("sam3/"):
                        self.model_manager.add_model(
                            inference_request.model_id,
                            api_key=api_key,
                            endpoint_type=ModelEndpointType.CORE_MODEL,
                            countinference=countinference,
                            service_secret=service_secret,
                        )
                    else:
                        self.model_manager.add_model(
                            inference_request.model_id,
                            api_key=api_key,
                            endpoint_type=ModelEndpointType.ORT,
                            countinference=countinference,
                            service_secret=service_secret,
                        )

                    model_response = self.model_manager.infer_from_request_sync(
                        inference_request.model_id, inference_request
                    )
                    if inference_request.format == "binary":
                        return Response(
                            content=model_response,
                            headers={"Content-Type": "application/octet-stream"},
                        )
                    return model_response

                @app.post(
                    "/sam3/visual_segment",
                    response_model=Sam2SegmentationResponse,
                    summary="SAM3 PVS (promptable visual segmentation)",
                    description="Run the SAM3 PVS (promptable visual segmentation) to generate segmentations for image data.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def sam3_visual_segment(
                    inference_request: Sam2SegmentationRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                    # Distinct param names aliased to the real query keys: declaring these
                    # as `source` / `source_info` would land them in the usage collector's
                    # func_kwargs and override roboflow_service_name (e.g.
                    # async-serverless-gpu) with the feature tag. We only want them
                    # persisted on the request (and thus in resource_details).
                    request_source: Optional[str] = Query(
                        None,
                        alias="source",
                        description="The source of the inference request",
                    ),
                    request_source_info: Optional[str] = Query(
                        None,
                        alias="source_info",
                        description="The detailed source information of the inference request",
                    ),
                ):
                    logger.debug(f"Reached /sam3/visual_segment")

                    if request_source is not None:
                        inference_request.source = request_source
                    if request_source_info is not None:
                        inference_request.source_info = request_source_info

                    inference_request.model_id = "sam3/sam3_interactive"
                    api_key = api_key_fallback(api_key)
                    if api_key:
                        inference_request.api_key = api_key

                    if SAM3_EXEC_MODE == "remote":
                        if inference_request.format == "binary":
                            # The proxy answers JSON, which cannot carry binary masks.
                            raise HTTPException(
                                status_code=501,
                                detail="Binary SAM3 masks are not supported in remote execution mode.",
                            )
                        endpoint = f"{API_BASE_URL}/inferenceproxy/sam3-pvs"

                        http_image = {
                            "type": inference_request.image.type,
                            "value": inference_request.image.value,
                        }

                        prompts_data = (
                            inference_request.prompts.dict(exclude_none=True)
                            if inference_request.prompts
                            else None
                        )

                        payload = {
                            "image": http_image,
                            "prompts": prompts_data,
                            "multimask_output": inference_request.multimask_output,
                            "format": inference_request.format,
                            "source": inference_request.source,
                            "source_info": inference_request.source_info,
                        }

                        try:
                            if is_workflow_grant(inference_request.api_key):
                                result = post_to_roboflow_api(
                                    endpoint="inferenceproxy/sam3-pvs",
                                    api_key=inference_request.api_key,
                                    payload=segmentation_payload(payload),
                                    http_errors_handlers=_SEGMENTATION_REFUSALS,
                                )
                                return Sam2SegmentationResponse(**result)
                            headers = {"Content-Type": "application/json"}
                            if ROBOFLOW_INTERNAL_SERVICE_NAME:
                                headers["X-Roboflow-Internal-Service-Name"] = (
                                    ROBOFLOW_INTERNAL_SERVICE_NAME
                                )
                            if ROBOFLOW_INTERNAL_SERVICE_SECRET:
                                headers["X-Roboflow-Internal-Service-Secret"] = (
                                    ROBOFLOW_INTERNAL_SERVICE_SECRET
                                )

                            headers = build_roboflow_api_headers(
                                explicit_headers=headers
                            )

                            response = requests.post(
                                wrap_url(
                                    f"{endpoint}?api_key={inference_request.api_key}"
                                ),
                                json=payload,
                                headers=headers,
                                timeout=60,
                            )
                            api_key_safe_raise_for_status(response=response)
                            resp_json = response.json()

                            return Sam2SegmentationResponse(**resp_json)

                        except WorkflowSegmentationError as error:
                            raise HTTPException(
                                status_code=error.status_code,
                                detail="Delegated segmentation refused",
                            ) from None
                        except Exception as e:
                            # exception texts embed the request URL (and with it
                            # the resolved api_key) - redact before logging and
                            # keep the client-facing detail generic
                            logger.error(
                                "SAM3 visual_segment remote request failed: %s",
                                deduct_api_key_from_string(value=str(e)),
                            )
                            raise HTTPException(
                                status_code=500,
                                detail="SAM3 visual_segment remote request failed.",
                            )

                    self.model_manager.add_model(
                        "sam3/sam3_interactive",
                        api_key=api_key,
                        endpoint_type=ModelEndpointType.CORE_MODEL,
                        countinference=countinference,
                        service_secret=service_secret,
                    )

                    model_response = self.model_manager.infer_from_request_sync(
                        "sam3/sam3_interactive", inference_request
                    )
                    return model_response

            if SAM3_3D_OBJECTS_ENABLED:

                @app.post(
                    "/sam3_3d/infer",
                    summary="SAM3 3D Object Generation",
                    description="Generate 3D meshes and Gaussian splatting from 2D images with mask prompts.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def sam3_3d_infer(
                    inference_request: Sam3_3D_Objects_InferenceRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """Generate 3D meshes and Gaussian splatting from 2D images with mask prompts.

                    Args:
                        inference_request (Sam3_3D_Objects_InferenceRequest): The request containing
                            the image and mask input for 3D generation.
                        api_key (Optional[str]): Roboflow API Key for artifact retrieval.

                    Returns:
                        dict: Response containing base64-encoded 3D outputs:
                            - mesh_glb: Scene mesh in GLB format (base64)
                            - gaussian_ply: Combined Gaussian splatting in PLY format (base64)
                            - objects: List of individual objects with their 3D data
                            - time: Inference time in seconds
                    """
                    logger.debug("Reached /sam3_3d/infer")
                    api_key = api_key_fallback(api_key)
                    model_id = inference_request.model_id or "sam3-3d-objects"

                    self.model_manager.add_model(
                        model_id,
                        api_key=api_key,
                        endpoint_type=ModelEndpointType.CORE_MODEL,
                        countinference=countinference,
                        service_secret=service_secret,
                    )

                    model_response = self.model_manager.infer_from_request_sync(
                        model_id, inference_request
                    )

                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(model_id, actor)

                    # Convert bytes to base64 for JSON serialization
                    def encode_bytes(data):
                        if data is None:
                            return None
                        return base64.b64encode(data).decode("utf-8")

                    objects_list = []
                    for obj in model_response.objects:
                        objects_list.append(
                            {
                                "mesh_glb": encode_bytes(obj.mesh_glb),
                                "gaussian_ply": encode_bytes(obj.gaussian_ply),
                                "metadata": {
                                    "rotation": obj.metadata.rotation,
                                    "translation": obj.metadata.translation,
                                    "scale": obj.metadata.scale,
                                },
                            }
                        )

                    return {
                        "mesh_glb": encode_bytes(model_response.mesh_glb),
                        "gaussian_ply": encode_bytes(model_response.gaussian_ply),
                        "objects": objects_list,
                        "time": model_response.time,
                    }

            if CORE_MODEL_OWLV2_ENABLED:

                @app.post(
                    "/owlv2/infer",
                    response_model=Union[
                        ObjectDetectionInferenceResponse,
                        List[ObjectDetectionInferenceResponse],
                    ],
                    summary="OWLv2 object detection",
                    description="Detect with text queries and a pretrained or uploaded OWLv2 model, or with visual examples and a core OWLv2 model.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def owlv2_infer(
                    inference_request: Union[
                        OwlV2InferenceRequest, OwlV2TextInferenceRequest
                    ],
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Embeds image data using the Meta AI Segmant Anything Model (SAM).

                    Args:
                        inference_request (SamEmbeddingRequest): The request containing the image to be embedded.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        M.Sam2EmbeddingResponse or Response: The response affirming the image has been embedded
                    """
                    logger.debug(f"Reached /owlv2/infer")
                    if isinstance(inference_request, OwlV2TextInferenceRequest):
                        owl2_model_id = inference_request.model_id
                        inference_request.api_key = (
                            api_key_fallback(api_key) or inference_request.api_key
                        )
                        if not USE_INFERENCE_MODELS:
                            raise HTTPException(
                                status_code=400,
                                detail="Uploaded OWLv2 weights require USE_INFERENCE_MODELS.",
                            )
                        self.model_manager.add_model(
                            owl2_model_id,
                            inference_request.api_key,
                            countinference=countinference,
                            service_secret=service_secret,
                        )
                        from inference.models.owlv2.owlv2_inference_models import (
                            InferenceModelsOwlV2Adapter,
                        )

                        if not isinstance(
                            self.model_manager[owl2_model_id],
                            InferenceModelsOwlV2Adapter,
                        ):
                            raise HTTPException(
                                status_code=400,
                                detail="Expected an OWLv2 model.",
                            )
                    else:
                        owl2_model_id = load_owlv2_model(
                            inference_request,
                            api_key=api_key,
                            countinference=countinference,
                            service_secret=service_secret,
                        )
                    model_response = self.model_manager.infer_from_request_sync(
                        owl2_model_id, inference_request
                    )
                    return model_response

            if CORE_MODEL_GAZE_ENABLED:

                @app.post(
                    "/gaze/gaze_detection",
                    summary="Gaze Detection (deprecated)",
                    description=(
                        "Deprecated. Always returns HTTP 410 Gone. The endpoint stub "
                        "will be removed end of Q2 2026."
                    ),
                    deprecated=True,
                )
                @with_route_exceptions
                def gaze_detection_deprecated():
                    raise FeatureDeprecatedError(
                        feature="/gaze/gaze_detection",
                        removal_release="end of Q2 2026",
                        reason="MediaPipe dependency removed from inference; endpoint is a 410 stub.",
                    )

            if DEPTH_ESTIMATION_ENABLED:

                def _infer_depth_estimation(
                    inference_request: DepthEstimationRequest,
                    request: Request,
                    api_key: Optional[str] = None,
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                    model_id: Optional[str] = None,
                ) -> DepthEstimationResponse:
                    if model_id is not None:
                        fields_set = getattr(
                            inference_request,
                            "model_fields_set",
                            getattr(
                                inference_request, "__pydantic_fields_set__", set()
                            ),
                        )
                        if (
                            "model_id" in fields_set
                            and inference_request.model_id is not None
                            and inference_request.model_id != model_id
                        ):
                            raise RequestDataContradiction(
                                f"Model ID mismatch: path specifies '{model_id}' but request body "
                                f"specifies '{inference_request.model_id}'",
                            )
                        inference_request.model_id = model_id
                    elif (
                        inference_request.model_id is None
                        and inference_request.depth_version_id is not None
                    ):
                        inference_request.model_id = (
                            f"depth-anything-v2/{inference_request.depth_version_id}"
                        )
                    api_key = api_key_fallback(api_key)
                    if api_key is not None:
                        inference_request.api_key = api_key
                    depth_model_id = inference_request.model_id
                    self.model_manager.add_model(
                        depth_model_id,
                        inference_request.api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    response = self.model_manager.infer_from_request_sync(
                        depth_model_id, inference_request
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(depth_model_id, actor)

                    # Extract data from nested response structure
                    depth_data = response.response
                    if inference_request.depth_map_format == DEPTH_MAP_FORMAT_JSON:
                        serialized_depth = depth_data["normalized_depth"].tolist()
                    elif inference_request.depth_map_format == DEPTH_MAP_FORMAT_PNG8:
                        serialized_depth = encode_normalized_depth_to_png8(
                            depth_data["normalized_depth"]
                        )
                    else:
                        serialized_depth = encode_normalized_depth_to_png16(
                            depth_data["normalized_depth"]
                        )
                    return DepthEstimationResponse(
                        resolved_model=getattr(response, "resolved_model", None),
                        normalized_depth=serialized_depth,
                        depth_map_format=inference_request.depth_map_format,
                        image=depth_data["image"].base64_image,
                    )

                @app.post(
                    "/infer/depth-estimation",
                    response_model=DepthEstimationResponse,
                    summary="Depth Estimation",
                    description="Run the depth estimation model to generate a depth map.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def depth_estimation(
                    inference_request: DepthEstimationRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Generate a depth map using the depth estimation model.

                    Args:
                        inference_request (DepthEstimationRequest): The request containing the image to estimate depth for.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        DepthEstimationResponse: The response containing the normalized depth map and optional visualization.
                    """
                    logger.debug(f"Reached /infer/depth-estimation")
                    return _infer_depth_estimation(
                        inference_request=inference_request,
                        request=request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )

                @app.post(
                    "/infer/depth-estimation/{model_id:path}",
                    response_model=DepthEstimationResponse,
                    summary="Depth Estimation with model ID in path",
                    description="Run depth estimation. Model ID is specified in the URL path and can contain slashes.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def depth_estimation_with_model_id(
                    model_id: str,
                    inference_request: DepthEstimationRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Generate a depth map with the model identifier in the path.

                    The model_id can be specified in the URL path. If model_id is also
                    explicitly provided in the request body, it must match the path
                    parameter.
                    """
                    logger.debug(f"Reached /infer/depth-estimation/{model_id}")
                    return _infer_depth_estimation(
                        inference_request=inference_request,
                        request=request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                        model_id=model_id,
                    )

            if ACTION_RECOGNITION_ENABLED:

                @app.post(
                    "/infer/action_recognition",
                    response_model=ActionRecognitionInferenceResponse,
                    summary="Action Recognition",
                    description=(
                        "Classify the actions in a video clip. The model states "
                        "how the clip is cut and how its frames are sampled, so a "
                        "caller sends the clip and nothing else. Frame indices in "
                        "the response count from the first frame of the clip, and "
                        "windows_classified reports how many calls the clip was "
                        "cut into. A fine-tuned model reports its own classes. A "
                        "zero-shot model names the events it finds in its own "
                        "words. Frames are chosen by the clip's nominal frame "
                        "rate, so a variable-frame-rate source is sampled at "
                        "different instants than the model trained on. Send the "
                        "clip as a URL. Base64 grows it by a third and holds the "
                        "whole request in memory, so it suits short clips only."
                    ),
                )
                @with_route_exceptions
                @usage_collector("request")
                def infer_action_recognition(
                    inference_request: ActionRecognitionInferenceRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """Classify the actions in a video clip.

                    Args:
                        inference_request (ActionRecognitionInferenceRequest): The
                            clip to classify and the model to classify it with.
                        api_key (Optional[str], default None): Roboflow API Key
                            passed to the model during initialization for artifact
                            retrieval.
                        request (Request): The HTTP request.

                    Returns:
                        ActionRecognitionInferenceResponse: The classified ranges
                        covering the clip.
                    """
                    logger.debug("Reached /infer/action_recognition")
                    api_key = api_key_fallback(api_key)
                    if api_key is not None:
                        inference_request.api_key = api_key
                    model_id = inference_request.model_id
                    self.model_manager.add_model(
                        model_id,
                        inference_request.api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    response = infer_action_recognition_request(
                        self.model_manager,
                        model_id=model_id,
                        inference_request=inference_request,
                        request=request,
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(model_id, actor)
                    return response

            if CORE_MODEL_TROCR_ENABLED:

                @app.post(
                    "/ocr/trocr",
                    response_model=OCRInferenceResponse,
                    summary="TrOCR OCR response",
                    description="Run the TrOCR model to retrieve text in an image.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def trocr_retrieve_text(
                    inference_request: TrOCRInferenceRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Retrieves text from image data using the TrOCR model.

                    Args:
                        inference_request (TrOCRInferenceRequest): The request containing the image from which to retrieve text.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        OCRInferenceResponse: The response containing the retrieved text.
                    """
                    logger.debug(f"Reached /trocr/ocr")
                    trocr_model_id = load_trocr_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    response = self.model_manager.infer_from_request_sync(
                        trocr_model_id, inference_request
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(trocr_model_id, actor)
                    return orjson_response_keeping_parent_id(response)

            if CORE_MODEL_PPOCR_ENABLED:

                @app.post(
                    "/ocr/pp-ocr",
                    response_model=OCRInferenceResponse,
                    summary="PP-OCRv6 OCR response",
                    description="Run PP-OCRv6 two-stage OCR to retrieve text in an image.",
                )
                @with_route_exceptions
                @usage_collector("request")
                def pp_ocr_retrieve_text(
                    inference_request: PPOCRInferenceRequest,
                    request: Request,
                    api_key: Optional[str] = Query(
                        None,
                        description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                    ),
                    countinference: Optional[bool] = None,
                    service_secret: Optional[str] = None,
                ):
                    """
                    Retrieves text from image data using the PP-OCRv6 model.

                    Args:
                        inference_request (PPOCRInferenceRequest): The request containing the image from which to retrieve text.
                        api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                        request (Request, default Body()): The HTTP request.

                    Returns:
                        OCRInferenceResponse: The response containing the retrieved text.
                    """
                    if not USE_INFERENCE_MODELS:
                        raise HTTPException(
                            status_code=404,
                            detail="PP-OCR is not supported by this inference server configuration.",
                        )

                    logger.debug(f"Reached /ocr/pp-ocr")
                    pp_ocr_model_id = load_pp_ocr_model(
                        inference_request,
                        api_key=api_key,
                        countinference=countinference,
                        service_secret=service_secret,
                    )
                    response = self.model_manager.infer_from_request_sync(
                        pp_ocr_model_id, inference_request
                    )
                    if LAMBDA:
                        actor = request.scope["aws.event"]["requestContext"][
                            "authorizer"
                        ]["lambda"]["actor"]
                        trackUsage(pp_ocr_model_id, actor)
                    return orjson_response_keeping_parent_id(response)

        if not (LAMBDA or GCP_SERVERLESS):

            @app.get(
                "/notebook/start",
                summary="Jupyter Lab Server Start",
                description="Starts a jupyter lab server for running development code",
            )
            @with_route_exceptions
            def notebook_start(browserless: bool = False):
                """Starts a jupyter lab server for running development code.

                Args:
                    inference_request (NotebookStartRequest): The request containing the necessary details for starting a jupyter lab server.
                    background_tasks: (BackgroundTasks) pool of fastapi background tasks

                Returns:
                    NotebookStartResponse: The response containing the URL of the jupyter lab server.
                """
                logger.debug(f"Reached /notebook/start")
                if NOTEBOOK_ENABLED:
                    start_notebook()
                    if browserless:
                        return {
                            "success": True,
                            "message": f"Jupyter Lab server started at http://localhost:{NOTEBOOK_PORT}?token={NOTEBOOK_PASSWORD}",
                        }
                    else:
                        sleep(2)
                        return RedirectResponse(
                            f"http://localhost:{NOTEBOOK_PORT}/lab/tree/quickstart.ipynb?token={NOTEBOOK_PASSWORD}"
                        )
                else:
                    if browserless:
                        return {
                            "success": False,
                            "message": "Notebook server is not enabled. Enable notebooks via the NOTEBOOK_ENABLED environment variable.",
                        }
                    else:
                        return RedirectResponse(f"/notebook-instructions.html")

        if ENABLE_BUILDER:
            from inference.core.interfaces.http.builder.routes import (
                router as builder_router,
            )

            # Allow CORS on builder API and workflow endpoints needed by the builder UI
            # Enables Private Network Access for Chrome 142+ (local development)
            app.add_middleware(
                PathAwareCORSMiddleware,
                match_paths=r"^/(build/api|workflows/).*",
                allow_origins=[BUILDER_ORIGIN],
                allow_methods=["*"],
                allow_headers=["*"],
                allow_credentials=True,
                allow_private_network=True,
            )

            # Attach all routes from builder to the /build prefix
            app.include_router(builder_router, prefix="/build", tags=["builder"])

        if MAX_CONCURRENT_INFERENCE_REQUESTS > 0:
            app.add_middleware(
                ConcurrencyLimitMiddleware,
                max_concurrent_requests=MAX_CONCURRENT_INFERENCE_REQUESTS,
                queue_timeout=CONCURRENT_INFERENCE_REQUESTS_QUEUE_TIMEOUT,
            )

        # After the auth and limiter middleware, so the responses they send are
        # counted (Starlette runs the last added middleware first), and before
        # the legacy catch-all route and the root static mount, which would
        # shadow /metrics.
        self._instrumentator = InferenceInstrumentator(
            app, model_manager=model_manager, endpoint="/metrics"
        )
        if ENABLE_STREAM_API:
            self._instrumentator.set_stream_manager_client(self.stream_manager_client)

        if LEGACY_ROUTE_ENABLED:
            # Legacy object detection inference path for backwards compatibility
            @app.get(
                "/{dataset_id}/{version_id:str}",
                # Order matters in this response model Union. It will use the first matching model. For example, Object Detection Inference Response is a subset of Instance segmentation inference response, so instance segmentation must come first in order for the matching logic to work.
                response_model=Union[
                    InstanceSegmentationInferenceResponse,
                    KeypointsDetectionInferenceResponse,
                    ObjectDetectionInferenceResponse,
                    AnomalyDetectionResponse,
                    ClassificationInferenceResponse,
                    MultiLabelClassificationInferenceResponse,
                    SemanticSegmentationInferenceResponse,
                    StubResponse,
                    Any,
                ],
                response_model_exclude_none=True,
            )
            @app.post(
                "/{dataset_id}/{version_id:str}",
                # Order matters in this response model Union. It will use the first matching model. For example, Object Detection Inference Response is a subset of Instance segmentation inference response, so instance segmentation must come first in order for the matching logic to work.
                response_model=Union[
                    InstanceSegmentationInferenceResponse,
                    KeypointsDetectionInferenceResponse,
                    ObjectDetectionInferenceResponse,
                    AnomalyDetectionResponse,
                    ClassificationInferenceResponse,
                    MultiLabelClassificationInferenceResponse,
                    SemanticSegmentationInferenceResponse,
                    StubResponse,
                    Any,
                ],
                response_model_exclude_none=True,
            )
            @with_route_exceptions
            @usage_collector("request")
            def legacy_infer_from_request(
                background_tasks: BackgroundTasks,
                request: Request,
                request_body: Annotated[
                    Optional[Union[bytes, UploadFile]],
                    Depends(parse_body_content_for_legacy_request_handler),
                ],
                dataset_id: str = Path(
                    description="ID of a Roboflow dataset corresponding to the model to use for inference OR workspace ID"
                ),
                version_id: str = Path(
                    description="ID of a Roboflow dataset version corresponding to the model to use for inference OR model ID"
                ),
                api_key: Optional[str] = Query(
                    None,
                    description="Roboflow API Key that will be passed to the model during initialization for artifact retrieval",
                ),
                confidence: Confidence = Query(
                    0.4,
                    description=(
                        "The confidence threshold used to filter out predictions. "
                        'Pass a float in [0, 1], or "best" to use F1-optimal '
                        'thresholds from model evaluation, or "default" to use '
                        "the model's built-in default."
                    ),
                ),
                keypoint_confidence: float = Query(
                    0.0,
                    description="The confidence threshold used to filter out keypoints that are not visible based on model confidence",
                ),
                format: str = Query(
                    "json",
                    description="One of 'json' or 'image'. If 'json' prediction data is return as a JSON string. If 'image' prediction data is visualized and overlayed on the original input image.",
                ),
                image: Optional[str] = Query(
                    None,
                    description="The publically accessible URL of an image to use for inference.",
                ),
                image_type: Optional[str] = Query(
                    "base64",
                    description="One of base64 or numpy. Note, numpy input is not supported for Roboflow Hosted Inference.",
                ),
                class_filter: Optional[str] = Query(
                    None,
                    description=(
                        "Action recognition only: comma separated classes. The "
                        "subset of a fine-tuned model's classes to report. A "
                        "zero-shot model answers in its own words and ignores it."
                    ),
                ),
                include_candidates: bool = Query(
                    False,
                    description="Action recognition: return raw scored candidates",
                ),
                labels: Optional[bool] = Query(
                    False,
                    description="If true, labels will be include in any inference visualization.",
                ),
                mask_decode_mode: Optional[str] = Query(
                    "accurate",
                    description="One of 'accurate' or 'fast'. If 'accurate' the mask will be decoded using the original image size. If 'fast' the mask will be decoded using the original mask size. 'accurate' is slower but more accurate.",
                ),
                allow_reduced_mask_resolution: bool = Query(
                    False,
                    description="Opt into mask_decode_mode and tradeoff_factor on "
                    "inference_models. Otherwise masks stay at image resolution. "
                    "Legacy backend decoding is unchanged.",
                ),
                tradeoff_factor: Optional[float] = Query(
                    0.0,
                    description="The amount to tradeoff between 0='fast' and 1='accurate'",
                ),
                max_detections: int = Query(
                    300,
                    description="The maximum number of detections to return. This is used to limit the number of predictions returned by the model. The model may return more predictions than this number, but only the top `max_detections` predictions will be returned.",
                ),
                overlap: float = Query(
                    0.3,
                    description="The IoU threhsold that must be met for a box pair to be considered duplicate during NMS",
                ),
                stroke: int = Query(
                    1, description="The stroke width used when visualizing predictions"
                ),
                countinference: Optional[bool] = Query(
                    True,
                    description="If false, does not track inference against usage.",
                    include_in_schema=False,
                ),
                service_secret: Optional[str] = Query(
                    None,
                    description="Shared secret used to authenticate requests to the inference server from internal services (e.g. to allow disabling inference usage tracking via the `countinference` query parameter)",
                    include_in_schema=False,
                ),
                disable_preproc_auto_orient: Optional[bool] = Query(
                    False, description="If true, disables automatic image orientation"
                ),
                disable_preproc_contrast: Optional[bool] = Query(
                    False, description="If true, disables automatic contrast adjustment"
                ),
                disable_preproc_grayscale: Optional[bool] = Query(
                    False,
                    description="If true, disables automatic grayscale conversion",
                ),
                disable_preproc_static_crop: Optional[bool] = Query(
                    False, description="If true, disables automatic static crop"
                ),
                disable_active_learning: Optional[bool] = Query(
                    default=False,
                    description="If true, the predictions will be prevented from registration by Active Learning (if the functionality is enabled)",
                ),
                active_learning_target_dataset: Optional[str] = Query(
                    default=None,
                    description="Parameter to be used when Active Learning data registration should happen against different dataset than the one pointed by model_id",
                ),
                include_anomaly_map: Optional[bool] = Query(
                    default=False,
                    description="Anomaly detection only: include the raw anomaly heatmap at the network input resolution",
                ),
                source: Optional[str] = Query(
                    "external",
                    description="The source of the inference request",
                ),
                source_info: Optional[str] = Query(
                    "external",
                    description="The detailed source information of the inference request",
                ),
                disable_model_monitoring: Optional[bool] = Query(
                    False,
                    description="If true, disables model monitoring for this request",
                    include_in_schema=False,
                ),
                response_mask_format: Optional[Literal["polygon", "rle"]] = Query(
                    default="polygon",
                    description="The format of the prediction mask - polygon (default) or rle - applicable "
                    "for instance segmentation models.",
                ),
            ):
                """
                Legacy inference endpoint for object detection, instance segmentation, and classification.

                Args:
                    background_tasks: (BackgroundTasks) pool of fastapi background tasks
                    dataset_id (str): ID of a Roboflow dataset corresponding to the model to use for inference OR workspace ID
                    version_id (str): ID of a Roboflow dataset version corresponding to the model to use for inference OR model ID
                    api_key (Optional[str], default None): Roboflow API Key passed to the model during initialization for artifact retrieval.
                    # Other parameters described in the function signature...

                Returns:
                    Union[InstanceSegmentationInferenceResponse, KeypointsDetectionInferenceRequest, ObjectDetectionInferenceResponse, ClassificationInferenceResponse, MultiLabelClassificationInferenceResponse, SemanticSegmentationInferenceResponse, Any]: The response containing the inference results.
                """
                logger.debug(
                    f"Reached legacy route /:dataset_id/:version_id with {dataset_id}/{version_id}"
                )
                api_key = api_key_fallback(api_key)
                model_id = f"{dataset_id}/{version_id}"
                if isinstance(confidence, (int, float)) and confidence >= 1:
                    confidence /= 100

                # Action recognition permits zero and uses its saved default when omitted.
                action_confidence = (
                    confidence
                    if "confidence" in request.query_params and confidence != "default"
                    else None
                )
                if isinstance(confidence, (int, float)):
                    if confidence < CONFIDENCE_LOWER_BOUND_OOM_PREVENTION:
                        # allowing lower confidence results in RAM usage explosion
                        confidence = CONFIDENCE_LOWER_BOUND_OOM_PREVENTION

                if overlap >= 1:
                    overlap /= 100
                if image is not None:
                    request_image = InferenceRequestImage(type="url", value=image)
                else:
                    if "Content-Type" not in request.headers:
                        raise ContentTypeMissing(
                            f"Request must include a Content-Type header"
                        )
                    if isinstance(request_body, UploadFile):
                        base64_image_str = request_body.file.read()
                        base64_image_str = base64.b64encode(base64_image_str)
                        request_image = InferenceRequestImage(
                            type="base64", value=base64_image_str.decode("ascii")
                        )
                    elif isinstance(request_body, bytes):
                        request_image = InferenceRequestImage(
                            type=image_type, value=request_body
                        )
                    elif request_body is None:
                        raise InputImageLoadError(
                            message="Image not found in request body.",
                            public_message="Image not found in request body.",
                        )
                    else:
                        raise ContentTypeInvalid(
                            f"Invalid Content-Type: {request.headers['Content-Type']}"
                        )

                if not countinference and not service_secret_is_valid(service_secret):
                    raise MissingServiceSecretError(
                        "Service secret is required to disable inference usage tracking"
                    )
                if LAMBDA:
                    logger.debug("request.scope: %s", request.scope)
                    request_model_id = (
                        request.scope["aws.event"]["requestContext"]["authorizer"][
                            "lambda"
                        ]["model"]["endpoint"]
                        .replace("--", "/")
                        .replace("rf-", "")
                        .replace("nu-", "")
                    )
                    actor = request.scope["aws.event"]["requestContext"]["authorizer"][
                        "lambda"
                    ]["actor"]
                    if countinference:
                        trackUsage(request_model_id, actor)
                    else:
                        if not service_secret_is_valid(service_secret):
                            raise MissingServiceSecretError(
                                "Service secret is required to disable inference usage tracking"
                            )
                        logger.info("Not counting inference for usage")
                else:
                    request_model_id = model_id
                logger.debug(
                    f"State of model registry: {self.model_manager.describe_models()}"
                )
                self.model_manager.add_model(
                    request_model_id,
                    api_key,
                    model_id_alias=model_id,
                    countinference=countinference,
                    service_secret=service_secret,
                )

                task_type = self.model_manager.get_task_type(model_id, api_key=api_key)
                if task_type == "action-recognition":
                    # The payload is a clip, so none of the image-shaped
                    # arguments below apply to it. The `image` query parameter
                    # carries a URL here, which is the transport to prefer: a
                    # base64 body grows the clip by a third and is held whole
                    # in memory.
                    inference_response = infer_action_recognition_request(
                        self.model_manager,
                        # add_model above registers under the alias, which is
                        # model_id, so the lookup asks for that. Under Lambda
                        # request_model_id is the authorizer's endpoint and
                        # names nothing the manager holds.
                        model_id=model_id,
                        inference_request=ActionRecognitionInferenceRequest(
                            api_key=api_key,
                            model_id=model_id,
                            video=InferenceRequestVideo(
                                type=request_image.type, value=request_image.value
                            ),
                            class_filter=_parse_legacy_class_filter(
                                class_filter=class_filter
                            ),
                            confidence=action_confidence,
                            include_candidates=include_candidates,
                        ),
                        request=request,
                    )
                    logger.debug("Response ready.")
                    return orjson_response(inference_response)
                inference_request_type = ObjectDetectionInferenceRequest
                args = dict()
                if task_type == "instance-segmentation":
                    inference_request_type = InstanceSegmentationInferenceRequest
                    args = {
                        "mask_decode_mode": mask_decode_mode,
                        "tradeoff_factor": tradeoff_factor,
                        "allow_reduced_mask_resolution": allow_reduced_mask_resolution,
                    }
                    if response_mask_format:
                        args["response_mask_format"] = response_mask_format
                elif task_type == "classification":
                    inference_request_type = ClassificationInferenceRequest
                    args = {"include_anomaly_map": include_anomaly_map}
                elif task_type == "oriented-object-detection":
                    inference_request_type = OrientedObjectDetectionInferenceRequest
                elif task_type == "keypoint-detection":
                    inference_request_type = KeypointsDetectionInferenceRequest
                    args = {"keypoint_confidence": keypoint_confidence}
                elif task_type == "semantic-segmentation":
                    inference_request_type = SemanticSegmentationInferenceRequest
                # Leave an omitted confidence unset so anomaly detection models can
                # tell it apart from an explicit one and use the model-eval value.
                if (
                    task_type != "classification"
                    or "confidence" in request.query_params
                ):
                    args["confidence"] = confidence
                inference_request = inference_request_type(
                    api_key=api_key,
                    model_id=model_id,
                    image=request_image,
                    iou_threshold=overlap,
                    max_detections=max_detections,
                    visualization_labels=labels,
                    visualization_stroke_width=stroke,
                    visualize_predictions=(
                        format == "image" or format == "image_and_json"
                    ),
                    disable_preproc_auto_orient=disable_preproc_auto_orient,
                    disable_preproc_contrast=disable_preproc_contrast,
                    disable_preproc_grayscale=disable_preproc_grayscale,
                    disable_preproc_static_crop=disable_preproc_static_crop,
                    disable_active_learning=disable_active_learning,
                    active_learning_target_dataset=active_learning_target_dataset,
                    source=source,
                    source_info=source_info,
                    usage_billable=countinference,
                    disable_model_monitoring=disable_model_monitoring,
                    **args,
                )
                inference_response = self.model_manager.infer_from_request_sync(
                    inference_request.model_id,
                    inference_request,
                    active_learning_eligible=task_type != "oriented-object-detection",
                    background_tasks=background_tasks,
                )
                logger.debug("Response ready.")
                if format == "image":
                    return Response(
                        content=inference_response.visualization,
                        media_type="image/jpeg",
                    )
                else:
                    return orjson_response(inference_response)

        if not (LAMBDA or GCP_SERVERLESS):
            # Legacy clear cache endpoint for backwards compatibility
            @app.get("/clear_cache", response_model=str)
            def legacy_clear_cache():
                """
                Clears the model cache.

                This endpoint provides a way to clear the cache of loaded models.

                Returns:
                    str: A string indicating that the cache has been cleared.
                """
                logger.debug(f"Reached /clear_cache")
                model_clear()
                return "Cache Cleared"

            # Legacy add model endpoint for backwards compatibility
            @app.get("/start/{dataset_id}/{version_id}")
            def model_add_legacy(
                dataset_id: str,
                version_id: str,
                api_key: str = None,
                countinference: Optional[bool] = None,
                service_secret: Optional[str] = None,
            ):
                """
                Starts a model inference session.

                This endpoint initializes and starts an inference session for the specified model version.

                Args:
                    dataset_id (str): ID of a Roboflow dataset corresponding to the model.
                    version_id (str): ID of a Roboflow dataset version corresponding to the model.
                    api_key (str, optional): Roboflow API Key for artifact retrieval.
                    countinference (Optional[bool]): Whether to count inference or not.
                    service_secret (Optional[str]): The service secret for the request.

                Returns:
                    JSONResponse: A response object containing the status and a success message.
                """
                logger.debug(
                    f"Reached /start/{dataset_id}/{version_id} with {dataset_id}/{version_id}"
                )
                api_key = api_key_fallback(api_key)
                model_id = f"{dataset_id}/{version_id}"
                self.model_manager.add_model(
                    model_id,
                    api_key,
                    countinference=countinference,
                    service_secret=service_secret,
                )

                return JSONResponse(
                    {
                        "status": 200,
                        "message": "inference session started from local memory.",
                    }
                )

        if not ENABLE_DASHBOARD:

            @app.get("/dashboard.html")
            @app.head("/dashboard.html")
            async def dashboard_guard():
                return Response(status_code=404)

        @app.exception_handler(InputImageLoadError)
        async def unicorn_exception_handler(request: Request, exc: InputImageLoadError):
            return JSONResponse(
                status_code=400,
                content={
                    "message": f"Could not load input image. Cause: {exc.get_public_error_details()}"
                },
            )

        app.mount(
            "/",
            StaticFiles(directory="./inference/landing/out", html=True),
            name="root",
        )

    def run(self):
        uvicorn.run(self.app, host="127.0.0.1", port=8080)
