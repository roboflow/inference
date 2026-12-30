"""The legacy `/initialise_webrtc_worker` route, served by Modal workers.

Importing this module imports the WebRTC worker entities, which freeze the
process stream configuration: install it first.
"""

import asyncio
import contextvars
import logging
import re
import time
from typing import Dict, List, Optional, Tuple

from fastapi import APIRouter, FastAPI, Request
from streamvision.stream_manager.api.entities import (
    CommandContext,
    InitializeWebRTCResponse,
)
from streamvision.stream_manager.manager_app.entities import OperationStatus
from streamvision.webrtc_worker.entities import WebRTCWorkerRequest, WebRTCWorkerResult

from inference_server import configuration
from inference_server.auth import extract_bearer
from inference_server.legacy.bridge import MISSING_API_KEY_MESSAGE
from inference_server.legacy.errors import (
    MIN_REDACTED_VALUE_LENGTH,
    NOT_FOUND_MESSAGE,
    REDACTED_VALUE,
    UNAUTHORIZED_MESSAGE,
    LegacyHTTPError,
    redact_text,
)
from inference_server.webrtc_worker import modal_worker
from inference_server.workflows.errors import with_workflow_errors

logger = logging.getLogger(__name__)

WORKER_FAILED_MESSAGE = "WebRTC worker failed to start."
MAX_LOGGED_FAILURE_LENGTH = 500
MAX_REPORTED_MESSAGE_LENGTH = 2000

_WORKER_FAILED = (500, WORKER_FAILED_MESSAGE)
_REPORTED_FAILURES: Dict[str, Tuple[int, str]] = {
    "WorkflowSyntaxError": (400, "Workflow definition is invalid."),
    "WorkflowError": (500, "Workflow could not be started."),
    "MissingApiKeyError": (400, MISSING_API_KEY_MESSAGE),
    "WorkflowUsageReportingUnavailable": (503, "Workflow usage reporting unavailable."),
    "RoboflowAPINotAuthorizedError": (401, UNAUTHORIZED_MESSAGE),
    "RoboflowAPINotNotFoundError": (404, NOT_FOUND_MESSAGE),
    "WebRTCConfigurationError": (400, "WebRTC configuration is invalid."),
}
_DISCLOSED_FAILURES = (
    "WebRTCConfigurationError",
    "WorkflowSyntaxError",
    "WorkflowError",
)

_PREVIEW_URL_PATTERN = re.compile(r"^https://[^.]+\.roboflow\.[^./]+/")

router = APIRouter(tags=["webrtc"])


def include_webrtc_worker_router(app: FastAPI) -> None:
    """Mount the `/initialise_webrtc_worker` route on the application.

    Args:
        app: Application serving the route.
    """
    app.include_router(router)


def _is_preview_request(request: Request) -> bool:
    origin = str(request.headers.get("origin")).lower()
    is_preview = (
        origin == configuration.BUILDER_ORIGIN.lower()
        and _PREVIEW_URL_PATTERN.search(str(request.url).lower()) is not None
    )

    return is_preview


def _request_secrets(payload: WebRTCWorkerRequest) -> List[Optional[str]]:
    secrets = [payload.api_key]
    if payload.webrtc_turn_config is not None:
        secrets.append(payload.webrtc_turn_config.credential)
    if payload.webrtc_config is not None:
        secrets.extend(server.credential for server in payload.webrtc_config.iceServers)

    return secrets


def _address_secrets(address: Optional[str]) -> List[str]:
    if not address:
        return []

    secrets = [address, redact_text(address)]
    after_scheme = address.partition("://")[2] or address
    if "@" in after_scheme:
        for user_info in (
            after_scheme.partition("@")[0],
            after_scheme.rpartition("@")[0],
        ):
            secrets.extend([user_info, user_info.partition(":")[2]])

    return secrets


def _redacted(text: str, *, payload: WebRTCWorkerRequest) -> str:
    redacted = redact_text(text, values=_request_secrets(payload))
    # After the patterns: replacing part of an address first would unmask its path.
    address_secrets = [
        secret
        for address in (payload.rtsp_url, payload.mjpeg_url)
        for secret in _address_secrets(address)
        if len(secret) >= MIN_REDACTED_VALUE_LENGTH
    ]
    for secret in sorted(address_secrets, key=len, reverse=True):
        redacted = redacted.replace(secret, REDACTED_VALUE)

    return redacted


def _loggable_failure(
    result: WebRTCWorkerResult, *, payload: WebRTCWorkerRequest
) -> str:
    redacted_failure = _redacted(
        f"{result.exception_type}: {result.error_message}", payload=payload
    )
    loggable_failure = redacted_failure[:MAX_LOGGED_FAILURE_LENGTH]

    return loggable_failure


def _reported_message(
    result: WebRTCWorkerResult, *, payload: WebRTCWorkerRequest, fallback: str
) -> str:
    if not (result.error_message or "").strip():
        return fallback

    # Cutting first would leave a readable prefix of a credential lying across the cut.
    redacted_message = _redacted(result.error_message, payload=payload)
    reported_message = redacted_message[:MAX_REPORTED_MESSAGE_LENGTH]

    return reported_message


@router.post(
    "/initialise_webrtc_worker",
    response_model=InitializeWebRTCResponse,
    summary="[EXPERIMENTAL] Establishes WebRTC peer connection and processes video stream in spawned process or modal function",
    description="[EXPERIMENTAL] Establishes WebRTC peer connection and processes video stream in spawned process or modal function",
)
@with_workflow_errors
async def initialise_webrtc_worker(
    request: Request, payload: WebRTCWorkerRequest
) -> InitializeWebRTCResponse:
    if configuration.ALLOW_API_KEY_FROM_HEADERS:
        header_api_key = extract_bearer(request.headers.get("authorization", ""))
        payload.api_key = header_api_key or payload.api_key

    expiry = getattr(request.state, "workflow_grant_expires_at", None)
    if payload.api_key and payload.api_key.startswith("wfgr_"):
        # Older streamvision packages cannot enforce the deadline.
        bind = getattr(payload, "bind_workflow_grant", None)
        if bind is None or not bind(expiry):
            raise LegacyHTTPError(401, UNAUTHORIZED_MESSAGE)

    if _is_preview_request(request):
        payload.is_preview = True

    result = await asyncio.get_running_loop().run_in_executor(
        modal_worker.WORKER_START_EXECUTOR,
        contextvars.copy_context().run,
        modal_worker.start_worker,
        payload,
    )
    if expiry is not None and expiry <= time.time():
        raise LegacyHTTPError(401, UNAUTHORIZED_MESSAGE)

    if result.exception_type is not None or result.answer is None:
        logger.error(
            "WebRTC worker failed with %s", _loggable_failure(result, payload=payload)
        )
        status_code, message = _REPORTED_FAILURES.get(
            result.exception_type, _WORKER_FAILED
        )
        for error_type in _DISCLOSED_FAILURES:
            if result.exception_type == error_type:
                raise LegacyHTTPError(
                    status_code,
                    _reported_message(result, payload=payload, fallback=message),
                    extra={"error_type": error_type},
                )

        raise LegacyHTTPError(status_code, message)

    response = InitializeWebRTCResponse(
        context=CommandContext(),
        status=OperationStatus.SUCCESS,
        sdp=result.answer.sdp,
        type=result.answer.type,
    )

    return response
