from __future__ import annotations

import asyncio
import contextvars
import functools
import json
import logging
from typing import Any, Callable, List, Optional, Tuple

import pydantic
import requests
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from inference_model_manager.pipelines import InvalidPipelineIdError
from starlette.exceptions import HTTPException

from inference_models.errors import (
    EnvironmentConfigurationError,
    FileHashSumMissmatch,
    InvalidEnvVariable,
    InvalidParameterError,
    MissingDependencyError,
    ModelInputError,
    ModelLoadingError,
    ModelNotFoundError,
    ModelPackageAlternativesExhaustedError,
    ModelPackageNegotiationError,
    ModelPackageRestrictedError,
    ModelRetrievalError,
    RetryError,
    UnauthorizedModelAccessError,
    UntrustedFileError,
)
from inference_models.models.vllm_proxy.errors import (
    VLLM_TIMEOUT_STATUS_CODE,
    NotServableOnVLLMError,
    VLLMConnectionError,
)
from inference_server import configuration
from inference_server.errors import (
    PayloadTooLargeError,
    ServerBusyError,
    refusal_headers,
)
from inference_server.gateway import _redact_secrets
from inference_server.legacy.telemetry_recording import (
    record_route_error,
    request_telemetry_scope,
)

logger = logging.getLogger(__name__)

PAYLOAD_TOO_LARGE_MESSAGE = "Request payload too large."
UNAUTHORIZED_MESSAGE = (
    "Unauthorized access to roboflow API - check API key and make sure the key is "
    "valid for workspace you use. Visit "
    "https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
    "to learn how to retrieve one."
)
NOT_FOUND_MESSAGE = (
    "Requested Roboflow resource not found. Make sure that workspace, project or "
    "model you referred in request exists."
)
MODEL_RESTRICTED_MESSAGE = (
    "Model loading failed due to restrictions of server configuration - usually due "
    "to excessive runtime memory requirement of the model (for instance caused by "
    "large input size)."
)
MODEL_PACKAGE_BROKEN_MESSAGE = "Model package is broken."
REGISTRY_UNREACHABLE_MESSAGE = "Internal error. Could not connect to Roboflow API."
REGISTRY_REQUEST_FAILED_MESSAGE = "Internal error. Request to Roboflow API failed."
REGISTRY_TIMEOUT_MESSAGE = "Timeout when attempting to connect to Roboflow API."
SERVICE_MISCONFIGURATION_MESSAGE = "Service misconfiguration."
INFERENCE_TIMEOUT_MESSAGE = "Timed out waiting for inference result."
SERVER_BUSY_MESSAGE = "Server is at its concurrent request limit - retry request."
INTERNAL_ERROR_MESSAGE = "Internal error."
FINE_TUNED_SAM3_DEPLOYMENT_ERROR = (
    "Fine-tuned SAM 3 models are not supported on Serverless. "
    "Use the base SAM 3 model (sam3/sam3_final), a Dedicated Deployment, "
    "or self-hosted Inference."
)
VLLM_TIMEOUT_MESSAGE = "Timed out waiting for the model serving backend."
VLLM_UNAVAILABLE_MESSAGE = (
    "Model serving backend is temporarily unavailable - retry request."
)
INVALID_MODEL_ID_MESSAGE = "Invalid Model ID sent in request."
MODEL_NOT_READY_MESSAGE = "Model is temporarily not ready - retry request."

MIN_REDACTED_VALUE_LENGTH = 6
REDACTED_VALUE = "***"
UNPRINTABLE_ERROR_MESSAGE = "<unprintable>"
MAX_REDACTED_CHAIN_LENGTH = 8
MAX_LOGGED_REASON_LENGTH = 512
MAX_REDACTED_REASON_LENGTH = 65536

REDACTION_VALUES: contextvars.ContextVar[Optional[List[str]]] = contextvars.ContextVar(
    "legacy_redaction_values", default=None
)

MODEL_ACCESS_ERROR_MESSAGES = {
    402: "Not enough credits to perform this request. Verify your workspace billing page.",
    403: "Unauthorized access to roboflow API - check API key and make sure the key is valid and "
    "have required scopes. Visit https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
    "to learn how to retrieve one.",
    423: "Roboflow API usage is paused. Please contact your workspace administrator to re-enable api keys.",
}


class BodyTooLargeHTTPException(HTTPException):
    def __init__(self, detail: str) -> None:
        super().__init__(status_code=413, detail=detail)


class LegacyHTTPError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        extra: Optional[dict] = None,
        headers: Optional[dict] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.extra = extra or {}
        self.headers = headers or {}


class ModelNotReadyError(LegacyHTTPError):
    def __init__(self, refusal: Optional[str] = None) -> None:
        super().__init__(
            503,
            MODEL_NOT_READY_MESSAGE,
            headers=refusal_headers(1, refusal=refusal),
        )


class ImageFetchError(LegacyHTTPError):
    pass


class InputImageLoadError(LegacyHTTPError):
    def __init__(self, message: str) -> None:
        super().__init__(400, message)


class InvalidImageTypeDeclared(InputImageLoadError):
    pass


class InvalidNumpyInput(InputImageLoadError):
    pass


class MissingServiceSecretError(LegacyHTTPError):
    def __init__(self) -> None:
        super().__init__(500, SERVICE_MISCONFIGURATION_MESSAGE)


class DeadlineExceededError(TimeoutError):
    pass


def add_redaction_values(*values: Any) -> None:
    """Make credentials of the request being served known to error logging.

    Values shorter than ``MIN_REDACTED_VALUE_LENGTH`` characters are ignored so
    ordinary text is not blanked. Without an active request scope nothing is
    stored.

    Args:
        *values: Credentials of the request, such as its API key.
    """
    held = REDACTION_VALUES.get()
    if held is None:
        return

    for value in values:
        if (
            isinstance(value, str)
            and len(value) >= MIN_REDACTED_VALUE_LENGTH
            and value not in held
        ):
            held.append(value)


def redact_text(text: str, values: Any = ()) -> str:
    """Remove credentials from text, first by value and then by pattern.

    Args:
        text: Text that may carry credentials.
        values: Credential values to replace wherever they occur; those shorter
            than ``MIN_REDACTED_VALUE_LENGTH`` characters are skipped.

    Returns:
        The text with each searched value replaced by ``***`` and labelled or
        URL-embedded credentials redacted.
    """
    searched = sorted(
        {
            value
            for value in values
            if isinstance(value, str) and len(value) >= MIN_REDACTED_VALUE_LENGTH
        },
        key=len,
        reverse=True,
    )
    for value in searched:
        text = text.replace(value, REDACTED_VALUE)

    return _redact_secrets(text)


def _redacted_message(error: BaseException) -> str:
    try:
        return redact_text(str(error), REDACTION_VALUES.get() or ())
    except Exception:
        return UNPRINTABLE_ERROR_MESSAGE


def _logged_reason(error: LegacyHTTPError) -> str:
    message = error.message
    if isinstance(message, str) and len(message) > MAX_REDACTED_REASON_LENGTH:
        oversized_reason = f"<reason of {len(message)} characters>"

        return oversized_reason

    redacted = _redacted_message(error)
    one_line = redacted.replace("\r", "\\r").replace("\n", "\\n")
    logged_reason = one_line[:MAX_LOGGED_REASON_LENGTH]

    return logged_reason


def _redacted_copy(error: BaseException, depth: int = 0) -> BaseException:
    error_type = type(
        type(error).__name__,
        (Exception,),
        {"__module__": type(error).__module__},
    )
    copy = error_type(_redacted_message(error))
    copy.__traceback__ = error.__traceback__
    if depth >= MAX_REDACTED_CHAIN_LENGTH:
        return copy
    if error.__cause__ is not None:
        copy.__cause__ = _redacted_copy(error.__cause__, depth + 1)
    elif error.__context__ is not None and not error.__suppress_context__:
        copy.__context__ = _redacted_copy(error.__context__, depth + 1)

    return copy


def _redacted_exc_info(error: BaseException) -> tuple:
    copy = _redacted_copy(error)

    return type(copy), copy, copy.__traceback__


def redacted_exc_info(error: BaseException, values: Any = ()) -> tuple:
    """Build an ``exc_info`` tuple whose messages carry no credentials.

    The error and its chained causes are copied with redacted messages, so a
    log call with ``exc_info`` prints no credential from any of them.

    Args:
        error: The exception to log.
        values: Credential values to remove besides those the current request
            scope holds, such as the API key the failed call used.

    Returns:
        The ``(type, value, traceback)`` tuple of the redacted copy.
    """
    held = list(REDACTION_VALUES.get() or ())
    held.extend(value for value in values if isinstance(value, str))
    token = REDACTION_VALUES.set(held)
    try:
        exc_info = _redacted_exc_info(error)
    finally:
        REDACTION_VALUES.reset(token)

    return exc_info


def legacy_error_response(error: BaseException) -> JSONResponse:
    if isinstance(error, LegacyHTTPError):
        if error.status_code in (500, 502):
            logger.error("%s: %s", error.status_code, _redacted_message(error))
        elif error.status_code in (400, 503):
            logger.warning("%s: %s", error.status_code, _logged_reason(error))

        return JSONResponse(
            status_code=error.status_code,
            content={"message": error.message, **error.extra},
            headers=error.headers or None,
        )
    if isinstance(error, (PayloadTooLargeError, BodyTooLargeHTTPException)):
        return JSONResponse(
            status_code=413, content={"message": PAYLOAD_TOO_LARGE_MESSAGE}
        )
    if isinstance(error, ServerBusyError):
        logger.warning("503: %s", _redacted_message(error))
        return JSONResponse(
            status_code=503,
            content={"message": SERVER_BUSY_MESSAGE},
            headers=refusal_headers(1, refusal=error.refusal),
        )
    if _is_server_deadline(error):
        return JSONResponse(
            status_code=504, content={"message": INFERENCE_TIMEOUT_MESSAGE}
        )

    answer = _mapped_answer(error)
    if answer is None:
        logger.error("Unhandled legacy route error", exc_info=_redacted_exc_info(error))
        return JSONResponse(
            status_code=500, content={"message": INTERNAL_ERROR_MESSAGE}
        )

    status_code, content = answer
    if status_code == 402 and isinstance(error, RuntimeError):
        logger.warning("%s: %s", type(error).__name__, _redacted_message(error))
    else:
        logger.error(
            "%s: %s",
            type(error).__name__,
            _redacted_message(error),
            exc_info=_redacted_exc_info(error),
        )

    return JSONResponse(status_code=status_code, content=content)


def server_error_status(error: BaseException) -> Optional[int]:
    """Status of the server error ``legacy_error_response`` answers ``error`` with.

    Args:
        error: What a legacy route raised.

    Returns:
        The 5xx status of the answer, or None when it is not a server error.
    """
    if isinstance(error, LegacyHTTPError):
        status_code = error.status_code
    elif isinstance(error, (PayloadTooLargeError, BodyTooLargeHTTPException)):
        status_code = 413
    elif isinstance(error, ServerBusyError):
        status_code = 503
    elif _is_server_deadline(error):
        status_code = 504
    else:
        answer = _mapped_answer(error)
        status_code = 500 if answer is None else answer[0]

    return status_code if status_code >= 500 else None


def _is_server_deadline(error: BaseException) -> bool:
    return isinstance(error, DeadlineExceededError) or (
        isinstance(error, TimeoutError)
        and isinstance(error.__cause__, asyncio.CancelledError)
    )


def _mapped_answer(error: BaseException) -> Optional[Tuple[int, dict]]:
    cause = error.__cause__
    if isinstance(error, ModelInputError):
        return 400, {
            "message": f"Error with model input. Cause: {error}",
            "help_url": error.help_url,
        }
    if isinstance(error, UnauthorizedModelAccessError) or (
        isinstance(error, PermissionError)
        and isinstance(cause, UnauthorizedModelAccessError)
    ):
        return 401, {"message": UNAUTHORIZED_MESSAGE}
    if isinstance(error, ModelNotFoundError) or (
        isinstance(error, LookupError) and isinstance(cause, ModelNotFoundError)
    ):
        return 404, {"message": NOT_FOUND_MESSAGE}
    if isinstance(error, LookupError) and isinstance(cause, InvalidPipelineIdError):
        return 400, {"message": INVALID_MODEL_ID_MESSAGE}
    if isinstance(error, ModelPackageNegotiationError):
        return 500, {
            "message": f"Could not negotiate model package - {error}",
            "help_url": error.help_url,
        }
    if isinstance(
        error,
        (
            EnvironmentConfigurationError,
            InvalidEnvVariable,
            MissingDependencyError,
            InvalidParameterError,
        ),
    ):
        return 500, {"message": SERVICE_MISCONFIGURATION_MESSAGE}
    if isinstance(error, ModelPackageRestrictedError):
        return 507, {"message": MODEL_RESTRICTED_MESSAGE}
    if isinstance(error, ModelPackageAlternativesExhaustedError):
        if any(
            isinstance(alternative_error, ModelPackageRestrictedError)
            for alternative_error in error.alternatives_errors or []
        ):
            return 507, {
                "message": MODEL_RESTRICTED_MESSAGE,
                "help_url": error.help_url,
            }
        return 500, {
            "message": f"Model loading failed: {error}",
            "help_url": error.help_url,
        }
    if isinstance(error, NotServableOnVLLMError):
        return 501, {"message": str(error)}
    if isinstance(error, VLLMConnectionError):
        if error.status_code == VLLM_TIMEOUT_STATUS_CODE:
            return error.status_code, {"message": VLLM_TIMEOUT_MESSAGE}
        return error.status_code, {"message": VLLM_UNAVAILABLE_MESSAGE}
    if isinstance(error, ModelLoadingError):
        return 500, {
            "message": f"Model loading failed: {error}",
            "help_url": error.help_url,
        }
    if isinstance(error, (UntrustedFileError, FileHashSumMissmatch)):
        return 500, {
            "message": f"Issue with model package file: {error}",
            "help_url": error.help_url,
        }
    if isinstance(error, ModelRetrievalError):
        access_answer = _model_access_answer(error)
        if access_answer is not None:
            return access_answer
        return 500, {
            "message": f"Could not retrieve model {error}",
            "help_url": error.help_url,
        }
    stream_manager_answer = _stream_manager_answer(error)
    if stream_manager_answer is not None:
        return stream_manager_answer
    if isinstance(error, RuntimeError) and isinstance(
        cause, (RetryError, ModelRetrievalError, OSError)
    ):
        registry_answer = _registry_failure_answer(cause)
        return registry_answer
    return None


def _stream_manager_answer(error: BaseException) -> Optional[Tuple[int, dict]]:
    try:
        from streamvision.stream_manager.api.errors import (
            ProcessesManagerAuthorisationError,
            ProcessesManagerClientError,
            ProcessesManagerInvalidPayload,
            ProcessesManagerNotFoundError,
        )
        from streamvision.stream_manager.manager_app.errors import (
            CommunicationProtocolError,
            MalformedPayloadError,
            MessageToBigError,
        )
    except ImportError:
        return None

    if isinstance(
        error,
        (ProcessesManagerInvalidPayload, MalformedPayloadError, MessageToBigError),
    ):
        return 400, _stream_manager_body(error)
    if isinstance(error, ProcessesManagerAuthorisationError):
        return 401, {"message": UNAUTHORIZED_MESSAGE}
    if isinstance(error, ProcessesManagerNotFoundError):
        return 404, _stream_manager_body(error)
    if isinstance(error, (ProcessesManagerClientError, CommunicationProtocolError)):
        return 500, _stream_manager_body(error)
    return None


def _stream_manager_body(error: BaseException) -> dict:
    return {
        "message": error.public_message,
        "error_type": error.__class__.__name__,
        "inner_error_type": error.inner_error_type,
    }


def _registry_failure_answer(cause: BaseException) -> Optional[Tuple[int, dict]]:
    access_answer = _model_access_answer(cause)
    if access_answer is not None:
        return access_answer
    if isinstance(cause, OSError):
        return _network_failure_answer(cause)
    if isinstance(cause, RetryError):
        if cause.__cause__ is not None:
            return _network_failure_answer(cause.__cause__)
        return 502, {"message": REGISTRY_REQUEST_FAILED_MESSAGE}
    if isinstance(cause.__cause__, (KeyError, pydantic.ValidationError)):
        return None
    return 502, {"message": REGISTRY_REQUEST_FAILED_MESSAGE}


def _network_failure_answer(error: BaseException) -> Optional[Tuple[int, dict]]:
    if isinstance(error, requests.exceptions.Timeout):
        return 504, {"message": REGISTRY_TIMEOUT_MESSAGE}
    if isinstance(error, (requests.exceptions.ConnectionError, ConnectionError)):
        return 503, {"message": REGISTRY_UNREACHABLE_MESSAGE}
    return None


def _model_access_answer(error: BaseException) -> Optional[Tuple[int, dict]]:
    status_code = getattr(error, "status_code", None)
    if status_code not in MODEL_ACCESS_ERROR_MESSAGES:
        return None

    return status_code, {"message": MODEL_ACCESS_ERROR_MESSAGES[status_code]}


def with_legacy_errors(fn: Callable) -> Callable:
    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        token = REDACTION_VALUES.set([])
        try:
            with request_telemetry_scope():
                try:
                    try:
                        return await fn(*args, **kwargs)
                    except Exception as error:
                        record_route_error(error)
                        raise
                except HTTPException:
                    raise
                except Exception as error:
                    return legacy_error_response(error)
        finally:
            REDACTION_VALUES.reset(token)

    return wrapper


def install_legacy_exception_handlers(app: FastAPI) -> None:
    async def _handle(_request: Any, error: Exception) -> JSONResponse:
        return legacy_error_response(error)

    app.add_exception_handler(LegacyHTTPError, _handle)
    app.add_exception_handler(PayloadTooLargeError, _handle)
    app.add_exception_handler(BodyTooLargeHTTPException, _handle)


def _declared_content_length(scope: dict) -> Optional[int]:
    for name, value in scope.get("headers") or ():
        if name == b"content-length":
            raw = value.decode("latin-1").strip()
            if raw.isdigit():
                return int(raw)
            return None
    return None


async def _send_json(send: Callable, status_code: int, body: dict) -> None:
    payload = json.dumps(body).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload})


class _BodyLimitMiddleware:
    """Raw ASGI. For http scopes whose path does not start with /v2/:
    Content-Length > configuration.MAX_BODY_BYTES -> immediate 413
    {"message": "Request payload too large."}; otherwise wraps `receive` counting
    http.request bodies and raises BodyTooLargeHTTPException past the cap (same
    logic as framework/dispatch.py::_cap_request_body)."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http" or scope.get("path", "").startswith("/v2/"):
            await self.app(scope, receive, send)
            return

        max_bytes = configuration.MAX_BODY_BYTES
        declared = _declared_content_length(scope)
        if declared is not None and declared > max_bytes:
            await _send_json(send, 413, {"message": PAYLOAD_TOO_LARGE_MESSAGE})
            return

        total = 0

        async def capped_receive():
            nonlocal total
            message = await receive()
            if message["type"] == "http.request":
                total += len(message.get("body", b""))
                if total > max_bytes:
                    raise BodyTooLargeHTTPException(
                        f"request body exceeds {max_bytes} byte limit"
                    )
            return message

        await self.app(scope, capped_receive, send)
