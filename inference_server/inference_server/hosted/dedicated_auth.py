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

logger = logging.getLogger(__name__)

# The key check failed on a fault of the Roboflow API (5xx, 429, a redirect,
# a connection or decoding error), not of the request. The legacy server
# answers 502, 503 or 504 with this kind of body; this stack cannot tell the
# three apart, so it answers 503 for all of them.
KEY_CHECK_FAILED_STATUS = 503
KEY_CHECK_FAILED_MESSAGE = "Internal error. Request to Roboflow API failed."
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


def key_check_failed_response() -> JSONResponse:
    """Answer a request whose API key could not be checked.

    Returns:
        503 with the legacy ``{"message": ...}`` body and ``Retry-After``.
    """
    return JSONResponse(
        status_code=KEY_CHECK_FAILED_STATUS,
        content={"message": KEY_CHECK_FAILED_MESSAGE},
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
        except RequestBodyTooLarge:
            response = payload_too_large_response(request)
            await response(scope, request.receive, send)
            return
        if api_key is None:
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
            response = key_check_failed_response()
            await response(scope, request.receive, send)
            return
        if not valid or workspace_id not in allowed_workspaces():
            response = error_response(401, UNAUTHORIZED_MESSAGE)
            await response(scope, request.receive, send)
            return

        await self.app(
            scope, request.receive, send_with_workspace_header(send, workspace_id)
        )
