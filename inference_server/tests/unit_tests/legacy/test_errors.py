import asyncio
import base64
import functools
import importlib
import io
import json
import logging
import sys

import pydantic
import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient
from inference_model_manager.errors import INPUT_ERROR_PREFIX
from inference_model_manager.pipelines import InvalidPipelineIdError
from inference_models.errors import (
    AssumptionError,
    EnvironmentConfigurationError,
    FileHashSumMissmatch,
    ForbiddenModelAccessError,
    InvalidEnvVariable,
    InvalidParameterError,
    JetsonTypeResolutionError,
    MissingDependencyError,
    ModelInputError,
    ModelLoadingError,
    ModelMetadataConsistencyError,
    ModelNotFoundError,
    ModelPackageAlternativesExhaustedError,
    ModelPackageNegotiationError,
    ModelPackageRestrictedError,
    ModelRetrievalError,
    ModelRuntimeError,
    PaymentRequiredModelAccessError,
    RetryError,
    UnauthorizedModelAccessError,
    UntrustedFileError,
    UsagePausedModelAccessError,
)
from inference_models.models.vllm_proxy.errors import (
    AdapterNotServableError,
    NotServableOnVLLMError,
    VLLMConnectionError,
    VLLMHTTPError,
    VLLMProxyError,
)

from PIL import Image
from streamvision.stream_manager.api.errors import (
    ConnectivityError,
    ProcessesManagerAuthorisationError,
    ProcessesManagerClientError,
    ProcessesManagerInternalError,
    ProcessesManagerInvalidPayload,
    ProcessesManagerNotFoundError,
    ProcessesManagerOperationError,
)
from streamvision.stream_manager.manager_app.errors import (
    CommunicationProtocolError,
    MalformedHeaderError,
    MalformedPayloadError,
    MessageToBigError,
    TransmissionChannelClosed,
)

from inference_server.errors import PayloadTooLargeError, ServerBusyError
from inference_server.legacy.errors import (
    MAX_REDACTED_REASON_LENGTH,
    MODEL_NOT_READY_MESSAGE,
    InputImageLoadError,
    LegacyHTTPError,
    ModelNotReadyError,
    legacy_error_response,
    server_error_status,
    with_legacy_errors,
)

HELP_URL = "https://help.example/errors"
HELP_SUFFIX = f" - VISIT {HELP_URL} FOR FURTHER SUPPORT"
UNAUTHORIZED = (
    "Unauthorized access to roboflow API - check API key and make sure the key is "
    "valid for workspace you use. Visit "
    "https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
    "to learn how to retrieve one."
)
FORBIDDEN = (
    "Unauthorized access to roboflow API - check API key and make sure the key is "
    "valid and have required scopes. Visit "
    "https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
    "to learn how to retrieve one."
)
PAYMENT_REQUIRED = (
    "Not enough credits to perform this request. Verify your workspace billing page."
)
USAGE_PAUSED = (
    "Roboflow API usage is paused. Please contact your workspace administrator to "
    "re-enable api keys."
)
NOT_FOUND = (
    "Requested Roboflow resource not found. Make sure that workspace, project or "
    "model you referred in request exists."
)
RESTRICTED = (
    "Model loading failed due to restrictions of server configuration - usually due "
    "to excessive runtime memory requirement of the model (for instance caused by "
    "large input size)."
)
MISCONFIGURATION = {"message": "Service misconfiguration."}
INTERNAL_ERROR = {"message": "Internal error."}
REGISTRY_UNREACHABLE = {"message": "Internal error. Could not connect to Roboflow API."}
REGISTRY_REQUEST_FAILED = {"message": "Internal error. Request to Roboflow API failed."}
REGISTRY_TIMEOUT = {"message": "Timeout when attempting to connect to Roboflow API."}
VLLM_UNAVAILABLE = {
    "message": "Model serving backend is temporarily unavailable - retry request."
}
VLLM_TIMEOUT = {"message": "Timed out waiting for the model serving backend."}


def _jpeg_b64():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode()


def _raised_from(error, cause):
    try:
        raise error from cause
    except type(error) as raised:
        return raised


def _registry_runtime_error(cause):
    return _raised_from(
        RuntimeError(str(cause) or "Roboflow registry unreachable"), cause
    )


def _retrieval_error(status_code):
    error = ModelRetrievalError("denied")
    error.status_code = status_code
    return error


def _validation_error():
    class _Model(pydantic.BaseModel):
        value: int

    try:
        _Model(value="not a number")
    except pydantic.ValidationError as error:
        return error


LEGACY_MATRIX = [
    pytest.param(LegacyHTTPError(418, "tea"), 418, {"message": "tea"}, id="own-error"),
    pytest.param(
        LegacyHTTPError(400, "bad", extra={"error_type": "X"}),
        400,
        {"message": "bad", "error_type": "X"},
        id="own-error-extra",
    ),
    pytest.param(
        PayloadTooLargeError("big"),
        413,
        {"message": "Request payload too large."},
        id="payload-too-large",
    ),
    pytest.param(
        ModelInputError("bad prompt", help_url=HELP_URL),
        400,
        {
            "message": f"Error with model input. Cause: bad prompt{HELP_SUFFIX}",
            "help_url": HELP_URL,
        },
        id="model-input",
    ),
    pytest.param(
        ModelInputError("bad prompt"),
        400,
        {"message": "Error with model input. Cause: bad prompt", "help_url": None},
        id="model-input-no-help-url",
    ),
    pytest.param(
        _raised_from(
            ValueError(f"bad prompt{HELP_SUFFIX}"),
            ModelInputError("bad prompt", help_url=HELP_URL),
        ),
        500,
        INTERNAL_ERROR,
        id="value-error-caused-by-model-input",
    ),
    pytest.param(
        _raised_from(
            ValueError("bad prompt"), RuntimeError(f"{INPUT_ERROR_PREFIX}bad prompt")
        ),
        500,
        INTERNAL_ERROR,
        id="value-error-caused-by-worker-input-report",
    ),
    pytest.param(
        UnauthorizedModelAccessError("nope"),
        401,
        {"message": UNAUTHORIZED},
        id="unauthorised",
    ),
    pytest.param(
        _raised_from(PermissionError("nope"), UnauthorizedModelAccessError("nope")),
        401,
        {"message": UNAUTHORIZED},
        id="registry-unauthorised",
    ),
    pytest.param(PermissionError("nope"), 500, INTERNAL_ERROR, id="permission-error"),
    pytest.param(
        ModelNotFoundError("missing"), 404, {"message": NOT_FOUND}, id="not-found"
    ),
    pytest.param(
        _raised_from(LookupError("missing"), ModelNotFoundError("missing")),
        404,
        {"message": NOT_FOUND},
        id="registry-not-found",
    ),
    pytest.param(
        _raised_from(LookupError("bad id"), InvalidPipelineIdError("bad id")),
        400,
        {"message": "Invalid Model ID sent in request."},
        id="invalid-pipeline-id",
    ),
    pytest.param(LookupError("missing"), 500, INTERNAL_ERROR, id="lookup-error"),
    pytest.param(KeyError("missing"), 500, INTERNAL_ERROR, id="key-error"),
    pytest.param(
        ModelPackageNegotiationError("no package", help_url=HELP_URL),
        500,
        {
            "message": f"Could not negotiate model package - no package{HELP_SUFFIX}",
            "help_url": HELP_URL,
        },
        id="negotiation",
    ),
    pytest.param(
        JetsonTypeResolutionError("unknown jetson"),
        500,
        {
            "message": "Could not negotiate model package - unknown jetson",
            "help_url": None,
        },
        id="negotiation-subclass-before-misconfiguration",
    ),
    pytest.param(
        EnvironmentConfigurationError("x"), 500, MISCONFIGURATION, id="environment"
    ),
    pytest.param(InvalidEnvVariable("x"), 500, MISCONFIGURATION, id="env-variable"),
    pytest.param(
        MissingDependencyError("x"), 500, MISCONFIGURATION, id="missing-dependency"
    ),
    pytest.param(
        InvalidParameterError("x"), 500, MISCONFIGURATION, id="invalid-parameter"
    ),
    pytest.param(
        ModelPackageRestrictedError("too big", help_url=HELP_URL),
        507,
        {"message": RESTRICTED},
        id="restricted-before-loading",
    ),
    pytest.param(
        ModelPackageAlternativesExhaustedError(
            "exhausted",
            help_url=HELP_URL,
            alternatives_errors=[
                ModelLoadingError("broken"),
                ModelPackageRestrictedError("too big"),
            ],
        ),
        507,
        {"message": RESTRICTED, "help_url": HELP_URL},
        id="alternatives-exhausted-restricted",
    ),
    pytest.param(
        ModelPackageAlternativesExhaustedError(
            "exhausted",
            help_url=HELP_URL,
            alternatives_errors=[ModelLoadingError("broken")],
        ),
        500,
        {
            "message": f"Model loading failed: exhausted{HELP_SUFFIX}",
            "help_url": HELP_URL,
        },
        id="alternatives-exhausted",
    ),
    pytest.param(
        ModelPackageAlternativesExhaustedError("exhausted"),
        500,
        {"message": "Model loading failed: exhausted", "help_url": None},
        id="alternatives-exhausted-without-alternatives",
    ),
    pytest.param(
        ModelLoadingError("broken", help_url=HELP_URL),
        500,
        {
            "message": f"Model loading failed: broken{HELP_SUFFIX}",
            "help_url": HELP_URL,
        },
        id="loading",
    ),
    pytest.param(
        UntrustedFileError("untrusted", help_url=HELP_URL),
        500,
        {
            "message": f"Issue with model package file: untrusted{HELP_SUFFIX}",
            "help_url": HELP_URL,
        },
        id="untrusted-file",
    ),
    pytest.param(
        FileHashSumMissmatch("hash"),
        500,
        {"message": "Issue with model package file: hash", "help_url": None},
        id="hash-mismatch",
    ),
    pytest.param(
        PaymentRequiredModelAccessError("x"),
        402,
        {"message": PAYMENT_REQUIRED},
        id="retrieval-402",
    ),
    pytest.param(
        ForbiddenModelAccessError("x"), 403, {"message": FORBIDDEN}, id="retrieval-403"
    ),
    pytest.param(
        UsagePausedModelAccessError("x"),
        423,
        {"message": USAGE_PAUSED},
        id="retrieval-423",
    ),
    pytest.param(
        ModelRetrievalError("gone", help_url=HELP_URL),
        500,
        {
            "message": f"Could not retrieve model gone{HELP_SUFFIX}",
            "help_url": HELP_URL,
        },
        id="retrieval",
    ),
    pytest.param(
        ModelMetadataConsistencyError("odd"),
        500,
        {"message": "Could not retrieve model odd", "help_url": None},
        id="retrieval-subclass",
    ),
    pytest.param(
        _registry_runtime_error(_retrieval_error(402)),
        402,
        {"message": PAYMENT_REQUIRED},
        id="registry-402",
    ),
    pytest.param(
        _registry_runtime_error(_retrieval_error(403)),
        403,
        {"message": FORBIDDEN},
        id="registry-403",
    ),
    pytest.param(
        _registry_runtime_error(_retrieval_error(423)),
        423,
        {"message": USAGE_PAUSED},
        id="registry-423",
    ),
    pytest.param(
        _registry_runtime_error(OSError("down")),
        500,
        INTERNAL_ERROR,
        id="registry-plain-os-error",
    ),
    pytest.param(
        _registry_runtime_error(requests.exceptions.ConnectionError("down")),
        503,
        REGISTRY_UNREACHABLE,
        id="registry-unreachable",
    ),
    pytest.param(
        _registry_runtime_error(ConnectionResetError("reset")),
        503,
        REGISTRY_UNREACHABLE,
        id="registry-builtin-connection-error",
    ),
    pytest.param(
        _registry_runtime_error(requests.exceptions.ConnectTimeout("slow")),
        504,
        REGISTRY_TIMEOUT,
        id="registry-connect-timeout",
    ),
    pytest.param(
        _registry_runtime_error(requests.exceptions.Timeout("slow")),
        504,
        REGISTRY_TIMEOUT,
        id="registry-direct-timeout",
    ),
    pytest.param(
        _registry_runtime_error(
            _raised_from(RetryError("Connectivity error"), OSError("x"))
        ),
        500,
        INTERNAL_ERROR,
        id="registry-retry-plain-os-error",
    ),
    pytest.param(
        _registry_runtime_error(
            _raised_from(RetryError("Connectivity error"), ConnectionResetError("x"))
        ),
        503,
        REGISTRY_UNREACHABLE,
        id="registry-retry-builtin-connection-error",
    ),
    pytest.param(
        _registry_runtime_error(
            _raised_from(
                RetryError("Connectivity error"),
                requests.exceptions.ConnectTimeout("slow"),
            )
        ),
        504,
        REGISTRY_TIMEOUT,
        id="registry-retry-connect-timeout",
    ),
    pytest.param(
        _registry_runtime_error(
            _raised_from(ModelRetrievalError("undecodable"), KeyError("modelMetadata"))
        ),
        500,
        INTERNAL_ERROR,
        id="registry-response-without-expected-key",
    ),
    pytest.param(
        _registry_runtime_error(
            _raised_from(ModelRetrievalError("invalid"), _validation_error())
        ),
        500,
        INTERNAL_ERROR,
        id="registry-response-with-missing-fields",
    ),
    pytest.param(
        _registry_runtime_error(
            _raised_from(
                ModelRetrievalError("undecodable"),
                requests.exceptions.JSONDecodeError("Expecting value", "", 0),
            )
        ),
        502,
        REGISTRY_REQUEST_FAILED,
        id="registry-response-not-json",
    ),
    pytest.param(
        _registry_runtime_error(
            _raised_from(
                RetryError("Connectivity error"),
                requests.exceptions.ConnectionError("down"),
            )
        ),
        503,
        REGISTRY_UNREACHABLE,
        id="registry-connection",
    ),
    pytest.param(
        _registry_runtime_error(
            _raised_from(
                RetryError("Connectivity error"), requests.exceptions.Timeout("slow")
            )
        ),
        504,
        REGISTRY_TIMEOUT,
        id="registry-timeout",
    ),
    pytest.param(
        _registry_runtime_error(RetryError("invalid response code 503")),
        502,
        REGISTRY_REQUEST_FAILED,
        id="registry-retryable-status",
    ),
    pytest.param(
        _registry_runtime_error(ModelRetrievalError("invalid response code 418")),
        502,
        REGISTRY_REQUEST_FAILED,
        id="registry-unsuccessful-request",
    ),
    pytest.param(asyncio.TimeoutError(), 500, INTERNAL_ERROR, id="builtin-timeout"),
    pytest.param(ValueError("bad"), 500, INTERNAL_ERROR, id="value-error"),
    pytest.param(_validation_error(), 500, INTERNAL_ERROR, id="validation-error"),
    pytest.param(RuntimeError("boom"), 500, INTERNAL_ERROR, id="runtime-error"),
    pytest.param(AssumptionError("x"), 500, INTERNAL_ERROR, id="assumption"),
    pytest.param(ModelRuntimeError("x"), 500, INTERNAL_ERROR, id="model-runtime"),
    pytest.param(RetryError("x"), 500, INTERNAL_ERROR, id="retry"),
    pytest.param(
        NotServableOnVLLMError("base variant mismatch"),
        501,
        {"message": "base variant mismatch"},
        id="vllm-not-servable",
    ),
    pytest.param(
        AdapterNotServableError("adapter rejected"),
        501,
        {"message": "adapter rejected"},
        id="vllm-adapter-not-servable",
    ),
    pytest.param(VLLMProxyError("x"), 500, INTERNAL_ERROR, id="vllm-proxy"),
    pytest.param(
        VLLMConnectionError("refused"), 503, VLLM_UNAVAILABLE, id="vllm-connection"
    ),
    pytest.param(
        VLLMConnectionError("timed out", status_code=504),
        504,
        VLLM_TIMEOUT,
        id="vllm-connection-timeout",
    ),
    pytest.param(
        VLLMHTTPError("bad gateway", 502, "body"),
        500,
        INTERNAL_ERROR,
        id="vllm-http",
    ),
]


@pytest.mark.parametrize("error,status,body", LEGACY_MATRIX)
def test_legacy_answer(error, status, body):
    response = legacy_error_response(error)

    assert response.status_code == status
    assert json.loads(response.body) == body
    assert "retry-after" not in response.headers


def _stream_error(error_type, public_message="public", inner_error=None):
    return error_type("private", public_message=public_message, inner_error=inner_error)


def _stream_body(error_type, public_message="public", inner_error_type=None):
    return {
        "message": public_message,
        "error_type": error_type.__name__,
        "inner_error_type": inner_error_type,
    }


STREAM_MATRIX = [
    pytest.param(
        _stream_error(ProcessesManagerInvalidPayload, inner_error=KeyError("k")),
        400,
        _stream_body(ProcessesManagerInvalidPayload, inner_error_type="KeyError"),
        id="stream-invalid-payload",
    ),
    pytest.param(
        _stream_error(MalformedPayloadError),
        400,
        _stream_body(MalformedPayloadError),
        id="stream-malformed-payload",
    ),
    pytest.param(
        _stream_error(MessageToBigError),
        400,
        _stream_body(MessageToBigError),
        id="stream-message-too-big",
    ),
    pytest.param(
        _stream_error(ProcessesManagerAuthorisationError, public_message="denied"),
        401,
        {"message": UNAUTHORIZED},
        id="stream-authorisation",
    ),
    pytest.param(
        _stream_error(ProcessesManagerNotFoundError, public_message="no pipeline"),
        404,
        _stream_body(ProcessesManagerNotFoundError, public_message="no pipeline"),
        id="stream-not-found",
    ),
    pytest.param(
        _stream_error(ProcessesManagerClientError),
        500,
        _stream_body(ProcessesManagerClientError),
        id="stream-client-error",
    ),
    pytest.param(
        _stream_error(ConnectivityError, inner_error=OSError("refused")),
        500,
        _stream_body(ConnectivityError, inner_error_type="OSError"),
        id="stream-connectivity",
    ),
    pytest.param(
        _stream_error(ProcessesManagerInternalError),
        500,
        _stream_body(ProcessesManagerInternalError),
        id="stream-internal",
    ),
    pytest.param(
        _stream_error(ProcessesManagerOperationError),
        500,
        _stream_body(ProcessesManagerOperationError),
        id="stream-operation",
    ),
    pytest.param(
        _stream_error(CommunicationProtocolError),
        500,
        _stream_body(CommunicationProtocolError),
        id="stream-protocol",
    ),
    pytest.param(
        _stream_error(TransmissionChannelClosed),
        500,
        _stream_body(TransmissionChannelClosed),
        id="stream-channel-closed",
    ),
    pytest.param(
        _stream_error(MalformedHeaderError),
        500,
        _stream_body(MalformedHeaderError),
        id="stream-malformed-header",
    ),
]


@pytest.mark.parametrize("error,status,body", STREAM_MATRIX)
def test_stream_manager_answer(error, status, body):
    response = legacy_error_response(error)

    assert response.status_code == status
    assert json.loads(response.body) == body
    assert "retry-after" not in response.headers


def test_stream_manager_errors_are_internal_errors_without_streamvision(monkeypatch):
    monkeypatch.setitem(sys.modules, "streamvision.stream_manager.api.errors", None)
    monkeypatch.setitem(
        sys.modules, "streamvision.stream_manager.manager_app.errors", None
    )

    response = legacy_error_response(_stream_error(ProcessesManagerNotFoundError))

    assert response.status_code == 500
    assert json.loads(response.body) == INTERNAL_ERROR


def test_own_error_answer_carries_its_headers():
    response = legacy_error_response(
        LegacyHTTPError(503, "not ready", headers={"Retry-After": "1"})
    )

    assert response.status_code == 503
    assert json.loads(response.body) == {"message": "not ready"}
    assert response.headers["retry-after"] == "1"


def test_server_busy_answer_carries_retry_after():
    response = legacy_error_response(ServerBusyError("busy"))

    assert response.status_code == 503
    assert json.loads(response.body) == {
        "message": "Server is at its concurrent request limit - retry request."
    }
    assert response.headers["retry-after"] == "1"
    assert "x-inference-refusal" not in response.headers


@pytest.mark.parametrize("refusal", ["no_room", "load_timeout"])
def test_server_busy_answer_carries_the_refusal_reason(refusal):
    response = legacy_error_response(ServerBusyError("busy", refusal=refusal))

    assert response.status_code == 503
    assert json.loads(response.body) == {
        "message": "Server is at its concurrent request limit - retry request."
    }
    assert response.headers["retry-after"] == "1"
    assert response.headers["x-inference-refusal"] == refusal


def test_model_not_ready_answer_without_a_reason_has_only_retry_after():
    response = legacy_error_response(ModelNotReadyError())

    assert response.status_code == 503
    assert json.loads(response.body) == {
        "message": "Model is temporarily not ready - retry request."
    }
    assert {
        name: value
        for name, value in response.headers.items()
        if name in ("retry-after", "x-inference-refusal")
    } == {"retry-after": "1"}


@pytest.mark.parametrize("refusal", ["no_room", "load_timeout"])
def test_model_not_ready_answer_carries_the_refusal_reason(refusal):
    response = legacy_error_response(ModelNotReadyError(refusal))

    assert response.status_code == 503
    assert json.loads(response.body) == {
        "message": "Model is temporarily not ready - retry request."
    }
    assert response.headers["retry-after"] == "1"
    assert response.headers["x-inference-refusal"] == refusal


@pytest.mark.parametrize(
    "error,level,has_traceback",
    [
        (ModelInputError("bad"), logging.ERROR, True),
        (ModelLoadingError("broken"), logging.ERROR, True),
        (PaymentRequiredModelAccessError("x"), logging.ERROR, True),
        (_registry_runtime_error(_retrieval_error(403)), logging.ERROR, True),
        (_registry_runtime_error(_retrieval_error(402)), logging.WARNING, False),
        (ValueError("bad"), logging.ERROR, True),
    ],
)
def test_handled_error_is_logged_like_legacy(error, level, has_traceback, caplog):
    with caplog.at_level(logging.DEBUG, logger="inference_server.legacy.errors"):
        legacy_error_response(error)

    assert [record.levelno for record in caplog.records] == [level]
    assert (caplog.records[0].exc_info is not None) == has_traceback


@pytest.mark.parametrize(
    "error,reason",
    [
        (ServerBusyError("no free slot"), "no free slot"),
        (ModelNotReadyError(), MODEL_NOT_READY_MESSAGE),
    ],
)
def test_503_answer_is_logged_as_one_warning_with_its_reason(error, reason, caplog):
    with caplog.at_level(logging.DEBUG, logger="inference_server.legacy.errors"):
        response = legacy_error_response(error)

    assert response.status_code == 503
    assert [(record.levelno, record.getMessage()) for record in caplog.records] == [
        (logging.WARNING, f"503: {reason}")
    ]


@pytest.mark.parametrize(
    "error,reason",
    [
        (LegacyHTTPError(400, "missing field"), "missing field"),
        (InputImageLoadError("could not decode image"), "could not decode image"),
    ],
)
def test_400_answer_is_logged_as_one_warning_with_its_reason(error, reason, caplog):
    with caplog.at_level(logging.DEBUG, logger="inference_server.legacy.errors"):
        response = legacy_error_response(error)

    assert response.status_code == 400
    assert [(record.levelno, record.getMessage()) for record in caplog.records] == [
        (logging.WARNING, f"400: {reason}")
    ]


def test_credentials_are_removed_from_the_logged_reason_of_a_400(caplog):
    error = LegacyHTTPError(400, "cannot load https://h.example/x?api_key=SECRET-ONE")

    with caplog.at_level(logging.DEBUG, logger="inference_server.legacy.errors"):
        legacy_error_response(error)

    assert len(caplog.records) == 1
    assert "SECRET-ONE" not in _formatted_records(caplog)


def test_long_reason_of_a_400_is_cut_in_the_log_but_not_in_the_answer(caplog):
    reason = "x" * 5000

    with caplog.at_level(logging.DEBUG, logger="inference_server.legacy.errors"):
        response = legacy_error_response(LegacyHTTPError(400, reason))

    assert caplog.records[0].getMessage() == f"400: {reason[:512]}"
    assert json.loads(response.body) == {"message": reason}


def test_line_breaks_in_the_reason_of_a_400_are_escaped_in_the_log(caplog):
    reason = "Invalid format json\r\n2026-12-17 00:00:00 INFO forged line"

    with caplog.at_level(logging.DEBUG, logger="inference_server.legacy.errors"):
        response = legacy_error_response(LegacyHTTPError(400, reason))

    assert [record.getMessage() for record in caplog.records] == [
        "400: Invalid format json\\r\\n2026-12-17 00:00:00 INFO forged line"
    ]
    assert json.loads(response.body) == {"message": reason}


def test_oversized_reason_of_a_400_is_logged_by_its_length_and_not_scanned(
    caplog, monkeypatch
):
    reason = "x" * (MAX_REDACTED_REASON_LENGTH + 1)
    scanned = []

    def record_scan(text, values=()):
        scanned.append(len(text))

        return text

    monkeypatch.setattr("inference_server.legacy.errors.redact_text", record_scan)

    with caplog.at_level(logging.DEBUG, logger="inference_server.legacy.errors"):
        response = legacy_error_response(LegacyHTTPError(400, reason))

    assert [record.getMessage() for record in caplog.records] == [
        f"400: <reason of {len(reason)} characters>"
    ]
    assert scanned == []
    assert json.loads(response.body) == {"message": reason}


_CAUSE_TEXT = "fetch https://h.example/x?api_key=SECRET-ONE failed"
_ERROR_TEXT = "wrapped api_key=SECRET-TWO"
_BARE_TEXT = "bare-key-value and short"


def _formatted_records(caplog) -> str:
    formatter = logging.Formatter()

    return "\n".join(formatter.format(record) for record in caplog.records)


def test_logged_traceback_carries_no_raw_credentials_of_the_error_or_its_causes(
    caplog,
):
    try:
        try:
            raise OSError(_CAUSE_TEXT)
        except OSError as cause:
            raise RuntimeError(_ERROR_TEXT) from cause
    except RuntimeError as error:
        with caplog.at_level(logging.DEBUG, logger="inference_server.legacy.errors"):
            response = legacy_error_response(error)

    assert response.status_code == 500
    text = _formatted_records(caplog)
    assert "SECRET-ONE" not in text and "SECRET-TWO" not in text
    assert "Traceback" in text
    assert "RuntimeError: wrapped" in text
    assert "OSError: fetch" in text


@pytest.mark.asyncio
async def test_registered_values_are_removed_from_logged_errors(caplog):
    from inference_server.legacy.errors import add_redaction_values

    @with_legacy_errors
    async def route():
        add_redaction_values("bare-key-value", "short")
        raise RuntimeError(_BARE_TEXT)

    with caplog.at_level(logging.DEBUG, logger="inference_server.legacy.errors"):
        response = await route()

    assert response.status_code == 500
    text = _formatted_records(caplog)
    assert "bare-key-value" not in text
    assert "*** and short" in text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_error", [ServerBusyError, functools.partial(LegacyHTTPError, 503)]
)
async def test_registered_values_are_removed_from_the_logged_reason_of_a_503(
    make_error, caplog
):
    from inference_server.legacy.errors import add_redaction_values

    @with_legacy_errors
    async def route():
        add_redaction_values("bare-key-value", "short")
        raise make_error(_BARE_TEXT)

    with caplog.at_level(logging.DEBUG, logger="inference_server.legacy.errors"):
        response = await route()

    assert response.status_code == 503
    assert [record.getMessage() for record in caplog.records] == ["503: *** and short"]


def test_unprintable_error_is_still_answered_and_logged(caplog):
    class Unprintable(Exception):
        def __str__(self):
            raise ValueError("no text")

    with caplog.at_level(logging.DEBUG, logger="inference_server.legacy.errors"):
        response = legacy_error_response(Unprintable())

    assert response.status_code == 500
    assert "<unprintable>" in _formatted_records(caplog)


@pytest.mark.asyncio
async def test_decorator_turns_exception_into_response():
    @with_legacy_errors
    async def route():
        raise LookupError("x")

    response = await route()

    assert response.status_code == 500
    assert json.loads(response.body) == INTERNAL_ERROR


def test_legacy_route_reaches_the_mapping_through_the_decorator():
    app = FastAPI()

    @app.get("/infer")
    @with_legacy_errors
    async def _infer():
        raise ModelInputError("bad prompt", help_url=HELP_URL)

    response = TestClient(app).get("/infer")

    assert response.status_code == 400
    assert response.json() == {
        "message": f"Error with model input. Cause: bad prompt{HELP_SUFFIX}",
        "help_url": HELP_URL,
    }


def test_builder_route_reaches_the_mapping_through_the_decorator(tmp_path, monkeypatch):
    from inference_server import configuration
    from inference_server.legacy.router import get_bridge

    module_name = "inference_server.builder.routes"
    monkeypatch.setattr(configuration, "MODEL_CACHE_DIR", str(tmp_path / "cache"))
    sys.modules.pop(module_name, None)
    try:
        routes = importlib.import_module(module_name)

        async def _broken(bridge):
            raise ModelLoadingError("broken")

        monkeypatch.setattr(routes.models, "list_models_with_status", _broken)
        app = FastAPI()
        app.include_router(routes.router, prefix="/build")
        app.dependency_overrides[get_bridge] = lambda: object()

        response = TestClient(app).get(
            "/build/api/models", headers={"X-CSRF": routes.csrf}
        )
    finally:
        sys.modules.pop(module_name, None)

    assert response.status_code == 500
    assert response.json() == {
        "message": "Model loading failed: broken",
        "help_url": None,
    }


@pytest.mark.parametrize(
    "outcome,status,body",
    [
        (UnauthorizedModelAccessError("denied"), 401, {"message": UNAUTHORIZED}),
        (ModelNotFoundError("missing"), 404, {"message": NOT_FOUND}),
        (ForbiddenModelAccessError("denied"), 403, {"message": FORBIDDEN}),
        (RetryError("invalid response code 503"), 502, REGISTRY_REQUEST_FAILED),
        (requests.exceptions.ConnectionError("down"), 503, REGISTRY_UNREACHABLE),
    ],
)
def test_registry_failure_on_a_legacy_route(
    legacy_client, fake_stat, outcome, status, body
):
    from tests.unit_tests.legacy.conftest import FakeGateway

    fake_stat["model/1"] = outcome
    client = legacy_client(FakeGateway())

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "model/1", "image": {"type": "base64", "value": "AA=="}},
    )

    assert response.status_code == status
    assert response.json() == body


def test_value_error_from_the_gateway_on_a_legacy_route_is_a_model_input_error(
    legacy_client, fake_stat, caplog
):
    from tests.unit_tests.legacy.conftest import FakeGateway

    def _reject(image, params):
        raise ValueError("bad shape")

    fake_stat["model/1"] = ("object-detection", "infer")
    client = legacy_client(FakeGateway(predictions={("model/1", "infer"): _reject}))

    with caplog.at_level(logging.DEBUG, logger="inference_server.legacy.errors"):
        response = client.post(
            "/infer/object_detection",
            json={
                "model_id": "model/1",
                "image": {"type": "base64", "value": _jpeg_b64()},
            },
        )

    assert response.status_code == 400
    assert response.json() == {
        "message": "Error with model input. Cause: bad shape",
        "help_url": None,
    }
    records = [r for r in caplog.records if r.name == "inference_server.legacy.errors"]
    assert [record.levelno for record in records] == [logging.ERROR]
    assert records[0].exc_info is not None


def test_value_error_raised_by_the_route_before_inference_is_an_internal_error(
    legacy_client, fake_stat
):
    from tests.unit_tests.legacy.conftest import FakeGateway

    fake_stat["model/1"] = ValueError("bad id")
    client = legacy_client(FakeGateway())

    response = client.post(
        "/infer/object_detection",
        json={"model_id": "model/1", "image": {"type": "base64", "value": "AA=="}},
    )

    assert response.status_code == 500
    assert response.json() == INTERNAL_ERROR


def test_body_limit_middleware_rejects_oversized_declared_and_streamed_bodies(
    monkeypatch,
):
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient

    from inference_server.legacy.errors import (
        _BodyLimitMiddleware,
        install_legacy_exception_handlers,
    )

    monkeypatch.setattr("inference_server.configuration.MAX_BODY_BYTES", 10)
    app = FastAPI()

    @app.post("/echo")
    async def _echo(request: Request):
        return {"n": len(await request.body())}

    @app.post("/v2/models/infer")
    async def _v2(request: Request):
        return {"n": len(await request.body())}

    install_legacy_exception_handlers(app)
    app.add_middleware(_BodyLimitMiddleware)
    client = TestClient(app)
    assert client.post("/echo", content=b"x" * 11).status_code == 413
    assert client.post("/echo", content=b"x" * 5).json() == {"n": 5}
    assert (
        client.post(
            "/echo",
            content=iter([b"x" * 6, b"x" * 6]),
            headers={"Transfer-Encoding": "chunked"},
        ).status_code
        == 413
    )
    assert client.post("/v2/models/infer", content=b"x" * 11).status_code == 200


@pytest.mark.asyncio
async def test_body_limit_middleware_rejects_streamed_typed_body(monkeypatch):
    from fastapi import FastAPI
    from pydantic import BaseModel

    from inference_server.legacy.errors import (
        _BodyLimitMiddleware,
        install_legacy_exception_handlers,
    )

    monkeypatch.setattr("inference_server.configuration.MAX_BODY_BYTES", 10)

    class _Payload(BaseModel):
        value: str

    app = FastAPI()

    @app.post("/typed")
    async def _typed(payload: _Payload):
        return {"n": len(payload.value)}

    install_legacy_exception_handlers(app)
    app.add_middleware(_BodyLimitMiddleware)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/typed",
        "raw_path": b"/typed",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json")],
        "client": ("testclient", 50000),
        "server": ("testserver", 80),
    }
    chunks = [
        {"type": "http.request", "body": b'{"valu', "more_body": True},
        {"type": "http.request", "body": b'e":"x"}', "more_body": False},
    ]
    sent = []

    async def receive():
        return chunks.pop(0)

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)

    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 413
    assert json.loads(sent[1]["body"]) == {"message": "Request payload too large."}
    assert not chunks


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("CUDA out of memory"),
        ModelRuntimeError("forward pass failed"),
        ServerBusyError("busy"),
        asyncio.TimeoutError(),
        LegacyHTTPError(503, "not ready"),
        ModelInputError("bad shape"),
        PayloadTooLargeError("big"),
        UnauthorizedModelAccessError("no access"),
        ModelNotFoundError("missing"),
        LegacyHTTPError(400, "bad request"),
    ],
    ids=[
        "out_of_memory",
        "model_runtime_error",
        "server_busy",
        "timeout",
        "legacy_server_error",
        "model_input_error",
        "payload_too_large",
        "unauthorized",
        "model_not_found",
        "legacy_client_error",
    ],
)
def test_server_error_status_is_the_status_of_a_server_error_answer(error):
    response = legacy_error_response(error)

    status_code = server_error_status(error)

    expected_status_code = response.status_code if response.status_code >= 500 else None
    assert status_code == expected_status_code
