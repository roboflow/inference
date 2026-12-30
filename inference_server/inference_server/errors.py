"""Structured v2 error responses."""

from __future__ import annotations

import json
from typing import Optional

from fastapi import Response

REFUSAL_HEADER = "X-Inference-Refusal"
REFUSAL_NO_ROOM = "no_room"
REFUSAL_LOAD_TIMEOUT = "load_timeout"


def refusal_headers(retry_after: object, *, refusal: Optional[str] = None) -> dict:
    """Build the headers of a 503 answer that refuses a model request.

    Args:
        retry_after: Seconds after which the client may retry.
        refusal: Why the server refused, ``REFUSAL_NO_ROOM`` or
            ``REFUSAL_LOAD_TIMEOUT``; the refusal header is left out when empty.

    Returns:
        Headers with ``Retry-After`` and, when a reason is given, the refusal header.
    """
    headers = {"Retry-After": str(retry_after)}
    if refusal:
        headers[REFUSAL_HEADER] = refusal

    return headers


def error_response(
    status_code: int,
    error_code: str,
    description: str,
    follow_up: Optional[str] = None,
    help_url: Optional[str] = None,
    headers: Optional[dict] = None,
) -> Response:
    body: dict = {
        "error_code": error_code,
        "description": description,
    }
    if follow_up:
        body["actionable_follow_up"] = follow_up
    if help_url:
        body["help_url"] = help_url
    return Response(
        status_code=status_code,
        content=json.dumps(body).encode(),
        media_type="application/json",
        headers=headers,
    )


class ServerBusyError(RuntimeError):
    """Capacity exhausted (slot pool full, alloc timed out, per-model cap).

    Retryable — mapped to 503 + Retry-After. Raised by type so hard failures
    (e.g. CUDA OOM messages containing the word 'allocate') can never be
    misclassified as busy by substring matching.
    """

    def __init__(self, *args: object, refusal: Optional[str] = None) -> None:
        super().__init__(*args)
        self.refusal = refusal


class PayloadTooLargeError(ValueError):
    """Input exceeds the SHM slot capacity — mapped to 413."""


class AuthBackendUnavailable(Exception):
    """Roboflow API unreachable during key validation.

    A transport failure is not a key rejection: never cached, never surfaced
    as 403 'Invalid API key'. ``status_code`` tells the cause the way the
    legacy server reports it: 502 for an answer that cannot be used (5xx, a
    4xx that does not refuse the key, a redirect, a body that is not a JSON
    object), 503 when the API cannot be reached, 504 on a timeout. Callers
    that do not need the cause answer 503.
    """

    def __init__(self, message: str = "", status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


class ClientDisconnected(Exception):
    """Raised by `infer` when the HTTP client disconnects mid-flight.

    Orchestrated proxy detects this via `request.is_disconnected()` poll
    racing the inference future. Direct proxy never raises this.
    """
