"""Starts WebRTC workers as functions of an already deployed Modal app.

The application and its worker classes are looked up by name and never deployed
from here. Importing this module imports the WebRTC worker entities, which
freeze the process stream configuration: install it first.
"""

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from queue import Empty
from typing import Any, Dict, List, Optional

import requests
from pydantic import BaseModel, Field, ValidationError
from roboflow_workflows.prototypes.platform_errors import (
    RoboflowAPITimeoutError,
    RoboflowAPIUnsuccessfulRequestError,
)
from streamvision.webrtc_worker.entities import (
    RTCIceServer,
    WebRTCConfig,
    WebRTCWorkerRequest,
    WebRTCWorkerResult,
)

from inference_sdk.http.utils.aliases import resolve_roboflow_model_alias
from inference_server import configuration
from inference_server.legacy.errors import LegacyHTTPError
from inference_server.platform_http import wrap_url
from inference_server.usage.delivery import ssl_verify_for_endpoint
from inference_server.workflow_credentials import (
    direct_workflow_endpoint,
    is_workflow_grant,
)
from inference_server.workflows import host as workflows_host

logger = logging.getLogger(__name__)

LOCAL_WORKERS_NOT_SUPPORTED_MESSAGE = (
    "Local WebRTC workers are not supported by this server."
)
APPLICATION_NOT_DEPLOYED_MESSAGE = "WebRTC worker application is not deployed."
INVALID_ANSWER_MESSAGE = "WebRTC worker returned an invalid answer."

GPU_WORKER_CLASS_NAME = "RTCPeerConnectionModalGPU"
CPU_WORKER_CLASS_NAME = "RTCPeerConnectionModalCPU"

OBJECT_DETECTION_STEP_TYPE = "roboflow_core/roboflow_object_detection_model"

WEBRTC_PLANS_REQUEST_TIMEOUT_S = 1

WORKER_START_EXECUTOR = ThreadPoolExecutor(
    max_workers=32, thread_name_prefix="webrtc-worker"
)


class WebRTCPlan(BaseModel):
    """Resources a WebRTC worker gets under a plan."""

    gpu: Optional[str] = Field(
        default=None,
        description="GPU type of the worker; a worker without one runs on CPU.",
        examples=["T4"],
    )
    cpu_cores: Optional[int] = Field(
        default=None,
        description="Number of CPU cores reserved for the worker.",
        examples=[4],
    )
    ram_mb: Optional[int] = Field(
        default=None,
        description="Memory reserved for the worker, in megabytes.",
        examples=[8192],
    )


_WEBRTC_PLANS: Dict[str, WebRTCPlan] = {}


def get_webrtc_plans(api_key: str) -> Dict[str, WebRTCPlan]:
    """Return the WebRTC plans the platform offers.

    The first non-empty answer is kept for the life of the process.

    Args:
        api_key: Key the plans are requested with.

    Returns:
        Plans by name; empty when they could not be obtained.
    """
    if _WEBRTC_PLANS:
        return _WEBRTC_PLANS

    if configuration.OFFLINE_MODE:
        return {}

    try:
        base_url = configuration.METRICS_COLLECTOR_BASE_URL.rstrip("/")
        url = wrap_url(f"{base_url}/webrtc_plans")
        grant = is_workflow_grant(api_key)
        if grant and not direct_workflow_endpoint(
            configuration.API_BASE_URL, url, "webrtc_plans"
        ):
            return {}
        response = requests.get(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=WEBRTC_PLANS_REQUEST_TIMEOUT_S,
            verify=grant or ssl_verify_for_endpoint(url),
            **({"allow_redirects": False} if grant else {}),
        )
        if response.status_code != 200:
            logger.debug("WebRTC plans request answered %s", response.status_code)
            return {}

        payload = response.json()
    except Exception as error:
        # The text of a requests error can quote the Authorization header.
        logger.debug("Could not obtain WebRTC plans: %s", type(error).__name__)
        return {}

    if not isinstance(payload, dict):
        logger.debug("WebRTC plans answer is not an object")
        return {}

    plans = _parse_webrtc_plans(payload)
    _WEBRTC_PLANS.update(plans)

    return plans


def start_worker(webrtc_request: WebRTCWorkerRequest) -> WebRTCWorkerResult:
    """Start a WebRTC worker and wait for its answer.

    Blocks the calling thread until the worker answers or the wait for its
    answer ends. The request is updated in place with the resolved workspace,
    session and workflow definition.

    Args:
        webrtc_request: Request the worker is started for.

    Returns:
        What the worker answered, which may describe a failed start.

    Raises:
        LegacyHTTPError: Modal credentials are not configured, the application
            is not deployed or the worker's answer is malformed.
        RoboflowAPIUnsuccessfulRequestError: The requested plan or GPU is unknown.
        RoboflowAPITimeoutError: The worker did not answer in time.
    """
    _apply_turn_config(webrtc_request)
    if (
        not configuration.WEBRTC_MODAL_TOKEN_ID
        or not configuration.WEBRTC_MODAL_TOKEN_SECRET
    ):
        raise LegacyHTTPError(501, LOCAL_WORKERS_NOT_SUPPORTED_MESSAGE)

    _assign_session(webrtc_request)
    resources = _resolve_resources(webrtc_request)
    result = _run_modal_worker(webrtc_request, resources=resources)

    return result


def _parse_webrtc_plans(payload: Dict[str, Any]) -> Dict[str, WebRTCPlan]:
    plans = {}
    for name, entry in payload.items():
        try:
            plans[name] = WebRTCPlan(**entry)
        except Exception as error:
            logger.debug(
                "Skipping WebRTC plan '%s': %s",
                name,
                type(error).__name__,
            )

    return plans


def _apply_turn_config(webrtc_request: WebRTCWorkerRequest) -> None:
    turn_config = webrtc_request.webrtc_turn_config
    if not turn_config:
        return None

    webrtc_request.webrtc_config = WebRTCConfig(
        iceServers=[
            RTCIceServer(
                urls=turn_config.urls,
                username=turn_config.username,
                credential=turn_config.credential,
            )
        ]
    )


def _assign_session(webrtc_request: WebRTCWorkerRequest) -> None:
    session_id = str(uuid.uuid4())
    workspace_id = workflows_host.PLATFORM_CLIENT.get_roboflow_workspace(
        api_key=webrtc_request.api_key
    )
    webrtc_request.workspace_id = workspace_id
    webrtc_request.workflow_configuration.workspace_name = workspace_id
    webrtc_request.session_id = session_id
    logger.info("Starting WebRTC session %s for workspace %s", session_id, workspace_id)


def _resolve_resources(webrtc_request: WebRTCWorkerRequest) -> WebRTCPlan:
    plans = get_webrtc_plans(webrtc_request.api_key)
    if not plans:
        return WebRTCPlan()

    if webrtc_request.requested_plan:
        if webrtc_request.requested_plan not in plans:
            raise RoboflowAPIUnsuccessfulRequestError(
                f"Unknown requested plan {webrtc_request.requested_plan}, "
                f"available plans: {', '.join(plans)}"
            )

        return plans[webrtc_request.requested_plan]

    if webrtc_request.requested_gpu:
        plan_by_gpu = {plan.gpu: name for name, plan in plans.items()}
        if webrtc_request.requested_gpu not in plan_by_gpu:
            raise RoboflowAPIUnsuccessfulRequestError(
                f"Requested gpu {webrtc_request.requested_gpu} not associated with "
                f"any plan, available gpus: {', '.join(map(str, plan_by_gpu))}"
            )

        webrtc_request.requested_plan = plan_by_gpu[webrtc_request.requested_gpu]
        gpu_only_resources = WebRTCPlan(gpu=webrtc_request.requested_gpu)

        return gpu_only_resources

    return WebRTCPlan()


def _run_modal_worker(
    webrtc_request: WebRTCWorkerRequest, *, resources: WebRTCPlan
) -> WebRTCWorkerResult:
    import modal

    client = modal.Client.from_credentials(
        token_id=configuration.WEBRTC_MODAL_TOKEN_ID,
        token_secret=configuration.WEBRTC_MODAL_TOKEN_SECRET,
    )
    try:
        modal.App.lookup(
            name=configuration.WEBRTC_MODAL_APP_NAME,
            client=client,
            create_if_missing=False,
        )
    except modal.exception.NotFoundError as error:
        raise LegacyHTTPError(503, APPLICATION_NOT_DEPLOYED_MESSAGE) from error

    _ensure_workflow_specification(webrtc_request)
    preload_parameters = _preload_parameters(
        webrtc_request.workflow_configuration.workflow_specification
    )

    class_name = GPU_WORKER_CLASS_NAME if resources.gpu else CPU_WORKER_CLASS_NAME
    worker_class = modal.Cls.from_name(
        app_name=configuration.WEBRTC_MODAL_APP_NAME, name=class_name
    )
    worker_class.hydrate(client=client)
    worker = _with_worker_options(
        worker_class, webrtc_request=webrtc_request, resources=resources
    )(**preload_parameters)

    with modal.Queue.ephemeral(client=client) as q:
        logger.info(
            "Spawning %s of Modal app %s for WebRTC session %s",
            class_name,
            configuration.WEBRTC_MODAL_APP_NAME,
            webrtc_request.session_id,
        )
        # A pre-deployed worker without deadline support must reject the call.
        deadline = getattr(webrtc_request, "_workflow_grant_expires_at", None)
        options = (
            {"workflow_grant_expires_at": deadline} if deadline is not None else {}
        )
        function_call = worker.rtc_peer_connection_modal.spawn(
            webrtc_request=webrtc_request, q=q, **options
        )
        answer = _wait_for_answer(q, function_call=function_call)

    result = _parse_answer(answer)

    return result


def _ensure_workflow_specification(webrtc_request: WebRTCWorkerRequest) -> None:
    workflow = webrtc_request.workflow_configuration
    if workflow.workflow_specification:
        return None

    workflow.workflow_specification = workflows_host.get_workflow_specification(
        api_key=webrtc_request.api_key,
        workspace_id=workflow.workspace_name,
        workflow_id=workflow.workflow_id,
        workflow_version_id=workflow.workflow_version_id,
    )


def _preload_parameters(workflow_specification: Dict[str, Any]) -> Dict[str, str]:
    hf_ids = configuration.WEBRTC_MODAL_PRELOAD_HF_IDS
    if not hf_ids or not _contains_instant_model(workflow_specification):
        hf_ids = ""

    models = configuration.WEBRTC_MODAL_PRELOAD_MODELS
    if not models or not _contains_preloaded_model(
        workflow_specification,
        preloaded_models=[entry.strip() for entry in models.split(",")],
    ):
        models = ""

    return {"preload_hf_ids": hf_ids, "preload_models": models}


def _contains_instant_model(workflow_specification: Dict[str, Any]) -> bool:
    for step in _steps_with_model_id(workflow_specification):
        step_type = step.get("type")
        if (
            isinstance(step_type, str)
            and OBJECT_DETECTION_STEP_TYPE in step_type
            and _is_instant_model_id(resolve_roboflow_model_alias(step["model_id"]))
        ):
            return True

    return False


def _contains_preloaded_model(
    workflow_specification: Dict[str, Any], *, preloaded_models: List[str]
) -> bool:
    for step in _steps_with_model_id(workflow_specification):
        model_id = step["model_id"]
        if (
            model_id in preloaded_models
            or resolve_roboflow_model_alias(model_id) in preloaded_models
        ):
            return True

    return False


def _steps_with_model_id(
    workflow_specification: Dict[str, Any],
) -> List[Dict[str, Any]]:
    steps = workflow_specification.get("steps")
    if not isinstance(steps, list):
        return []

    steps_with_model_id = [
        step
        for step in steps
        if isinstance(step, dict) and isinstance(step.get("model_id"), str)
    ]

    return steps_with_model_id


def _is_instant_model_id(model_id: str) -> bool:
    _, *remaining_parts = model_id.split("/")
    if not remaining_parts:
        return True
    if len(remaining_parts) > 1:
        return False

    try:
        int(remaining_parts[0])
    except ValueError:
        return True

    return False


def _with_worker_options(
    worker_class: Any, *, webrtc_request: WebRTCWorkerRequest, resources: WebRTCPlan
) -> Any:
    if webrtc_request.processing_timeout is None:
        webrtc_request.processing_timeout = (
            configuration.WEBRTC_MODAL_FUNCTION_MAX_TIME_LIMIT
        )
        logger.warning("No WebRTC processing timeout specified, using the maximum")

    configured_class = worker_class.with_options(
        timeout=webrtc_request.processing_timeout
    )
    if resources.gpu is not None:
        configured_class = configured_class.with_options(gpu=resources.gpu)
    if webrtc_request.requested_region:
        configured_class = configured_class.with_options(
            region=webrtc_request.requested_region
        )
    if resources.ram_mb is not None:
        configured_class = configured_class.with_options(memory=resources.ram_mb)
    if resources.cpu_cores is not None:
        configured_class = configured_class.with_options(cpu=resources.cpu_cores)

    return configured_class


def _wait_for_answer(q: Any, *, function_call: Any) -> Any:
    try:
        answer = q.get(block=True, timeout=configuration.WEBRTC_MODAL_RESPONSE_TIMEOUT)
    except Empty:
        logger.error("WebRTC worker did not answer in time, cancelling it")
        try:
            function_call.cancel()
        except Exception as cancel_error:
            logger.warning(
                "Failed to cancel the timed out WebRTC worker: %s",
                type(cancel_error).__name__,
            )
        raise RoboflowAPITimeoutError("Modal function call timed out")

    return answer


def _parse_answer(answer: Any) -> WebRTCWorkerResult:
    try:
        result = WebRTCWorkerResult.model_validate(answer)
    except ValidationError as error:
        logger.error(
            "WebRTC worker answer failed validation: %s",
            [(entry["loc"], entry["type"]) for entry in error.errors()],
        )
        raise LegacyHTTPError(502, INVALID_ANSWER_MESSAGE) from None

    return result
