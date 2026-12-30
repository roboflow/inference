"""Workspace allow-list middleware of dedicated and whitelisted deployments."""

import logging
from typing import Set

from fastapi.responses import JSONResponse

from inference_server import configuration
from inference_server.auth import validate_api_key
from inference_server.errors import AuthBackendUnavailable
from inference_server.hosted.common import (
    AUTHENTICATED_METHODS,
    STATIC_PREFIXES,
    UNAUTHORIZED_MESSAGE,
    HostedRequest,
    RequestBodyTooLarge,
    _is_v2_request,
    error_response,
    payload_too_large_response,
    resolve_api_key,
    send_with_workspace_header,
)
from inference_server.hosted.workflow_dispatch import (
    has_workflow_credential,
    inspect_dispatch_body,
)

logger = logging.getLogger(__name__)

# The key check failed on a fault of the Roboflow API, not of the request.
# Status and message match what the legacy server answers for the same cause.
KEY_CHECK_FAILED_MESSAGES = {
    502: "Internal error. Request to Roboflow API failed.",
    503: "Internal error. Could not connect to Roboflow API.",
    504: "Timeout when attempting to connect to Roboflow API.",
}
KEY_CHECK_RETRY_AFTER_SECONDS = 5

SKIP_PATHS = frozenset(
    {
        "/",
        "/docs",
        "/redoc",
        "/info",
        "/healthz",
        "/readiness",
        "/secure-gateway/health",
        "/metrics",
        "/openapi.json",
    }
)


def allowed_workspaces() -> Set[str]:
    """Return the workspaces this deployment serves.

    Returns:
        Union of ``DEDICATED_DEPLOYMENT_WORKSPACE_URL`` and
        ``WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT``.
    """
    workspaces = set()
    if configuration.DEDICATED_DEPLOYMENT_WORKSPACE_URL:
        workspaces.add(configuration.DEDICATED_DEPLOYMENT_WORKSPACE_URL)
    if configuration.WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT:
        workspaces.update(configuration.WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT)

    return workspaces


def _skip_check(request: HostedRequest) -> bool:
    if _is_v2_request(request):
        return False
    if request.method not in AUTHENTICATED_METHODS:
        return True

    return request.path in SKIP_PATHS or request.path.startswith(STATIC_PREFIXES)


def key_check_failed_response(error: AuthBackendUnavailable) -> JSONResponse:
    """Answer a request whose API key could not be checked.

    Args:
        error: The failed lookup; its ``status_code`` tells the cause.

    Returns:
        502, 503 or 504 with the legacy ``{"message": ...}`` body and
        ``Retry-After``.
    """
    status_code = error.status_code
    if status_code not in KEY_CHECK_FAILED_MESSAGES:
        status_code = 503
    return JSONResponse(
        status_code=status_code,
        content={"message": KEY_CHECK_FAILED_MESSAGES[status_code]},
        headers={"Retry-After": str(KEY_CHECK_RETRY_AFTER_SECONDS)},
    )


class DedicatedAuthMiddleware:
    """Raw ASGI middleware admitting only keys of allow-listed workspaces.

    Every GET/POST outside the skip list must carry an API key (query,
    Bearer header or JSON body) whose workspace is in
    :func:`allowed_workspaces`; anything else is answered with 401.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = HostedRequest(scope, receive)
        if _skip_check(request):
            await self.app(scope, receive, send)
            return

        try:
            if request.declares_oversized_body:
                raise RequestBodyTooLarge()
            api_key = await resolve_api_key(request)
            # A route can read a different key than the one selected here.
            fields = request.json_params
            if inspect_dispatch_body(scope):
                fields = await request.json(record_params=False)
        except RequestBodyTooLarge:
            response = payload_too_large_response(request)
            await response(scope, request.receive, send)
            return
        if api_key is None or has_workflow_credential(scope, fields):
            response = error_response(401, UNAUTHORIZED_MESSAGE)
            await response(scope, request.receive, send)
            return

        try:
            valid, workspace_id = await validate_api_key(
                api_key, through_secure_gateway=not _is_v2_request(request)
            )
        except AuthBackendUnavailable as error:
            # Fail closed: no route runs and nothing is cached, so the next
            # request checks the key again. The message holds only a status
            # code or an exception type name, never the key or the URL.
            logger.warning("API key check failed: %s", error)
            response = key_check_failed_response(error)
            await response(scope, request.receive, send)
            return
        if not valid or workspace_id not in allowed_workspaces():
            response = error_response(401, UNAUTHORIZED_MESSAGE)
            await response(scope, request.receive, send)
            return

        await self.app(
            scope, request.receive, send_with_workspace_header(send, workspace_id)
        )
