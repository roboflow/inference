import asyncio
import sys
import threading
import time
import uuid
from contextvars import ContextVar
from queue import Empty
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from inference_server import configuration, platform_http
from inference_server.hosted.serverless_auth import ServerlessAuthMiddleware
from inference_server.legacy.errors import MIN_REDACTED_VALUE_LENGTH
from inference_server.webrtc_worker import router as worker_router
from inference_server.webrtc_worker.router import include_webrtc_worker_router
from inference_server.workflows.errors import WorkspaceLoadError
from tests.unit_tests.webrtc_worker.test_modal_worker import (
    PLANS,
    install_fake_platform,
    request_payload,
)

PATH = "/initialise_webrtc_worker"
SERVER_URL = "https://detect.roboflow.com"
MARKER = "private-worker-detail"
WORKER_MESSAGE = (
    "Invalid data_output fields: ['annotated_frame']. "
    "Available workflow outputs: ['predictions']"
)
WORKER_FAILED = (500, "WebRTC worker failed to start.")
REPORTED_FAILURES = {
    "WorkflowSyntaxError": (400, "Workflow definition is invalid."),
    "WorkflowError": (500, "Workflow could not be started."),
    "Exception": WORKER_FAILED,
    "KeyError": WORKER_FAILED,
    "MissingApiKeyError": (
        400,
        "Required Roboflow API key is missing. Visit "
        "https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
        "to learn how to retrieve one.",
    ),
    "NotImplementedError": WORKER_FAILED,
    "RoboflowAPIConnectionError": WORKER_FAILED,
    "WorkflowUsageReportingUnavailable": (503, "Workflow usage reporting unavailable."),
    "RoboflowAPINotAuthorizedError": (
        401,
        "Unauthorized access to roboflow API - check API key and make sure the key "
        "is valid for workspace you use. Visit "
        "https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key "
        "to learn how to retrieve one.",
    ),
    "RoboflowAPINotNotFoundError": (
        404,
        "Requested Roboflow resource not found. Make sure that workspace, project "
        "or model you referred in request exists.",
    ),
    "ValidationError": WORKER_FAILED,
    "WebRTCConfigurationError": (400, "WebRTC configuration is invalid."),
    "SomeUnknownError": WORKER_FAILED,
    "": WORKER_FAILED,
}
DISCLOSED_FAILURES = (
    "WebRTCConfigurationError",
    "WorkflowSyntaxError",
    "WorkflowError",
)

STREAM_URLS = [
    ("rtsp://admin:pa/ss-word@10.0.0.5/stream", "admin:pa/ss-word", "pa/ss-word"),
    ("rtsp://admin:pa#ss-word@10.0.0.5/stream", "admin:pa#ss-word", "pa#ss-word"),
    ('rtsp://admin:se"cret-word@10.0.0.5/stream', 'admin:se"cret-word', 'se"cret-word'),
    ("rtsp://admin:pa ss word@10.0.0.5/stream", "admin:pa ss word", "pa ss word"),
    ("rtsp://user:pa@ss/word@10.0.0.5/path", "user:pa@ss/word", "pa@ss/word"),
    (
        "http://admin:plain-password@10.0.0.5/video",
        "admin:plain-password",
        "plain-password",
    ),
]

REQUEST_VALUE: ContextVar[str] = ContextVar("request_value", default="unset")


class _RequestValueMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        token = REQUEST_VALUE.set("set-for-request")
        try:
            await self.app(scope, receive, send)
        finally:
            REQUEST_VALUE.reset(token)


@pytest.fixture
def platform(monkeypatch):
    return install_fake_platform(monkeypatch)


@pytest.fixture
def client(platform):
    app = FastAPI()
    include_webrtc_worker_router(app)
    app.add_middleware(_RequestValueMiddleware)

    return TestClient(app, base_url=SERVER_URL, raise_server_exceptions=False)


@pytest.mark.parametrize("expires_during_startup", [False, True])
def test_delegated_stream_passes_issuer_deadline_to_worker(
    monkeypatch, platform, expires_during_startup
):
    app = FastAPI()
    include_webrtc_worker_router(app)
    app.add_middleware(ServerlessAuthMiddleware)
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", "dispatcher")
    monkeypatch.setattr(configuration, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "issuer")
    expiry = int(time.time()) + 60
    approval = {
        "workspace": "resolved-workspace",
        "workspaceId": "db-1",
        "underCap": True,
        "workflowGrant": {
            "workflowId": "workflow-a",
            "operation": "stream",
            "expiresAt": expiry,
        },
    }
    monkeypatch.setattr(
        platform_http,
        "_platform_request",
        lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: approval),
    )
    payload = request_payload(
        api_key="wfgr_example",
        processing_timeout=None,
        processing_session_started="2099-01-01T00:00:00",
        _workflow_grant_expires_at=expiry + 3600,
    )
    headers = {
        "X-Roboflow-Workflow-Dispatch": "dispatcher",
        "X-Roboflow-Workflow-Id": "workflow-a",
    }

    if expires_during_startup:
        platform.modal.on_spawn = lambda: monkeypatch.setattr(
            worker_router, "time", SimpleNamespace(time=lambda: expiry)
        )

    with TestClient(app) as client:
        response = client.post(PATH, json=payload, headers=headers)

    if expires_during_startup:
        assert response.status_code == 401
        assert "sdp" not in response.json()
    else:
        assert response.status_code == 200
        assert response.json()["sdp"] == "answer-sdp"
    assert platform.spawned_request._workflow_grant_expires_at == expiry
    assert platform.spawned_request.processing_session_started is None
    assert platform.spawned_request.processing_timeout == 3600


def test_success_answers_the_worker_offer(client, platform):
    response = client.post(PATH, json=request_payload())

    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "context": {"request_id": None, "pipeline_id": None},
        "sdp": "answer-sdp",
        "type": "answer",
    }
    spawned = platform.spawned_request
    assert spawned.api_key == "body-key"
    assert spawned.workspace_id == "resolved-workspace"
    assert spawned.workflow_configuration.workspace_name == "resolved-workspace"
    assert str(uuid.UUID(spawned.session_id)) == spawned.session_id
    assert "inference" not in sys.modules
    assert not [name for name in sys.modules if name.startswith("inference.")]


@pytest.mark.parametrize(
    "headers_allowed, headers, expected",
    [
        (True, {"Authorization": "Bearer header-key"}, "header-key"),
        (True, {}, "body-key"),
        (True, {"Authorization": "Basic header-key"}, "body-key"),
        (False, {"Authorization": "Bearer header-key"}, "body-key"),
    ],
)
def test_api_key_resolution(
    client, platform, monkeypatch, headers_allowed, headers, expected
):
    monkeypatch.setattr(configuration, "ALLOW_API_KEY_FROM_HEADERS", headers_allowed)

    response = client.post(PATH, json=request_payload(), headers=headers)

    assert response.status_code == 200
    assert platform.spawned_request.api_key == expected
    assert platform.workspace_calls == [expected]


def test_missing_key_answers_the_workspace_error(client, platform):
    platform.workspace_error = WorkspaceLoadError("Empty workspace encountered")

    response = client.post(PATH, json=request_payload(api_key=None))

    assert response.status_code == 502
    assert response.json() == {
        "message": "Internal error. Request to Roboflow API failed."
    }
    assert platform.workspace_calls == [None]


@pytest.mark.parametrize(
    "origin, url, expected",
    [
        ("https://APP.roboflow.com", SERVER_URL, True),
        ("https://other.example.com", SERVER_URL, False),
        ("https://app.roboflow.com", "http://localhost:9001", False),
    ],
)
def test_preview_flag_needs_the_builder_origin_and_a_platform_url(
    client, platform, origin, url, expected
):
    response = client.post(
        f"{url}{PATH}", json=request_payload(), headers={"Origin": origin}
    )

    assert response.status_code == 200
    assert platform.spawned_request.is_preview is expected


def test_preview_flag_of_the_request_is_kept(client, platform):
    response = client.post(PATH, json=request_payload(is_preview=True))

    assert response.status_code == 200
    assert platform.spawned_request.is_preview is True


def test_missing_credentials_answer_not_supported(client, platform, monkeypatch):
    monkeypatch.setattr(configuration, "WEBRTC_MODAL_TOKEN_ID", None)

    response = client.post(PATH, json=request_payload())

    assert response.status_code == 501
    assert response.json() == {
        "message": "Local WebRTC workers are not supported by this server."
    }
    assert platform.modal.calls == []


def test_unknown_plan_answers_a_failed_platform_request(client, platform):
    platform.plans = PLANS

    response = client.post(PATH, json=request_payload(requested_plan="unknown"))

    assert response.status_code == 502
    assert response.json() == {
        "message": "Internal error. Request to Roboflow API failed."
    }
    assert platform.modal.called("spawn") == []


def test_missing_application_answers_not_deployed(client, platform):
    platform.modal.app_deployed = False

    response = client.post(PATH, json=request_payload())

    assert response.status_code == 503
    assert response.json() == {"message": "WebRTC worker application is not deployed."}
    assert platform.modal.called("App.deploy") == []


def test_missing_modal_package_answers_an_internal_error(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)

    response = client.post(PATH, json=request_payload())

    assert response.status_code == 500
    assert response.json() == {"message": "Internal error."}


@pytest.mark.parametrize("cancel_error", [None, RuntimeError(MARKER)])
def test_worker_that_does_not_answer_times_out(client, platform, cancel_error):
    platform.modal.answer = Empty()
    platform.modal.cancel_error = cancel_error

    response = client.post(PATH, json=request_payload())

    assert response.status_code == 504
    assert response.json() == {
        "message": "Timeout when attempting to connect to Roboflow API."
    }
    assert len(platform.modal.called("cancel")) == 1


@pytest.mark.parametrize("answer", [MARKER, {"answer": MARKER}])
def test_invalid_answer_is_not_disclosed(client, platform, answer):
    platform.modal.answer = answer

    response = client.post(PATH, json=request_payload())

    assert response.status_code == 502
    assert response.json() == {"message": "WebRTC worker returned an invalid answer."}
    assert MARKER not in response.text


@pytest.mark.parametrize(
    "answer, status, body",
    [
        (
            {
                "exception_type": "WorkflowSyntaxError",
                "error_message": WORKER_MESSAGE,
                "error_context": MARKER,
                "inner_error": MARKER,
            },
            400,
            {"message": WORKER_MESSAGE, "error_type": "WorkflowSyntaxError"},
        ),
        (
            {
                "answer": {"type": "answer", "sdp": "answer-sdp"},
                "exception_type": "Exception",
                "error_message": MARKER,
            },
            500,
            {"message": "WebRTC worker failed to start."},
        ),
        (
            {"process_id": "fc-1"},
            500,
            {"message": "WebRTC worker failed to start."},
        ),
    ],
)
def test_worker_failure_details_are_not_disclosed(
    client, platform, answer, status, body
):
    platform.modal.answer = answer

    response = client.post(PATH, json=request_payload())

    assert response.status_code == status
    assert response.json() == body
    assert MARKER not in response.text


@pytest.mark.parametrize(
    "details",
    [
        {
            "error_message": MARKER,
            "error_context": MARKER,
            "inner_error": MARKER,
            "inner_error_type": MARKER,
            "blocks_errors": [{"block_id": MARKER}],
        },
        {},
    ],
    ids=["with-details", "without-a-message"],
)
@pytest.mark.parametrize("exception_type", REPORTED_FAILURES)
def test_reported_failure_answers_its_status_and_message(
    client, platform, caplog, exception_type, details
):
    status, message = REPORTED_FAILURES[exception_type]
    platform.modal.answer = {"exception_type": exception_type, **details}

    with caplog.at_level("DEBUG", logger="inference_server"):
        response = client.post(PATH, json=request_payload())

    assert response.status_code == status
    if exception_type in DISCLOSED_FAILURES:
        assert response.json() == {
            "message": details.get("error_message", message),
            "error_type": exception_type,
        }
    else:
        assert response.json() == {"message": message}
        assert MARKER not in response.text
    (record,) = [
        record
        for record in caplog.records
        if record.name == "inference_server.webrtc_worker.router"
    ]
    assert record.args == (f"{exception_type}: {details.get('error_message')}",)


def test_unknown_failure_type_is_not_disclosed(client, platform):
    platform.modal.answer = {"exception_type": MARKER, "error_message": "failed"}

    response = client.post(PATH, json=request_payload())

    assert response.status_code == 500
    assert response.json() == {"message": "WebRTC worker failed to start."}
    assert MARKER not in response.text


@pytest.mark.parametrize(
    "exception_type",
    [
        " WebRTCConfigurationError",
        "webrtcconfigurationerror",
        "WorkflowError ",
        "workflowsyntaxerror",
    ],
)
def test_failure_type_is_matched_exactly(client, platform, exception_type):
    platform.modal.answer = {"exception_type": exception_type, "error_message": MARKER}

    response = client.post(PATH, json=request_payload())

    assert response.status_code == 500
    assert response.json() == {"message": "WebRTC worker failed to start."}


@pytest.mark.parametrize("exception_type", DISCLOSED_FAILURES)
def test_disclosed_failure_answers_only_the_worker_message(
    client, platform, exception_type
):
    status, _ = REPORTED_FAILURES[exception_type]
    platform.modal.answer = {
        "process_id": f"process-{MARKER}",
        "exception_type": exception_type,
        "error_message": WORKER_MESSAGE,
        "error_context": f"context-{MARKER}",
        "inner_error": f"inner-{MARKER}",
        "inner_error_type": f"inner-type-{MARKER}",
        "blocks_errors": [{"block_id": f"block-{MARKER}"}],
    }

    response = client.post(PATH, json=request_payload())

    assert response.status_code == status
    assert response.json() == {
        "message": WORKER_MESSAGE,
        "error_type": exception_type,
    }
    assert MARKER not in response.text


@pytest.mark.parametrize(
    "error_message", [None, "", "   "], ids=["none", "empty", "blank"]
)
@pytest.mark.parametrize("exception_type", DISCLOSED_FAILURES)
def test_disclosed_failure_without_a_message_answers_the_fixed_one(
    client, platform, exception_type, error_message
):
    status, message = REPORTED_FAILURES[exception_type]
    platform.modal.answer = {
        "exception_type": exception_type,
        "error_message": error_message,
    }

    response = client.post(PATH, json=request_payload())

    assert response.status_code == status
    assert response.json() == {"message": message, "error_type": exception_type}


@pytest.mark.parametrize(
    "secret, overrides",
    [
        ("request-key", {"api_key": "request-key"}),
        (
            "turn-credential",
            {
                "webrtc_turn_config": {
                    "urls": "turn:host",
                    "username": "user",
                    "credential": "turn-credential",
                }
            },
        ),
        (
            "ice-credential",
            {
                "webrtc_config": {
                    "iceServers": [
                        {"urls": "stun:host"},
                        {"urls": "turn:host", "credential": "ice-credential"},
                    ]
                }
            },
        ),
    ],
    ids=["api-key", "turn-config", "ice-servers"],
)
@pytest.mark.parametrize("exception_type", DISCLOSED_FAILURES)
def test_disclosed_message_hides_the_request_credentials(
    client, platform, caplog, exception_type, secret, overrides
):
    assert len(secret) >= MIN_REDACTED_VALUE_LENGTH
    platform.modal.answer = {
        "exception_type": exception_type,
        "error_message": f"Refused {secret} twice: {secret}",
    }

    with caplog.at_level("DEBUG", logger="inference_server"):
        response = client.post(PATH, json=request_payload(**overrides))

    assert response.json() == {
        "message": "Refused *** twice: ***",
        "error_type": exception_type,
    }
    assert "Refused ***" in caplog.text
    assert secret not in caplog.text


@pytest.mark.parametrize(
    "template, expected",
    [
        ("Could not open {url} now", "Could not open *** now"),
        ("Refused {user_info} of the stream", "Refused *** of the stream"),
        ("Password {password} was refused", "Password *** was refused"),
    ],
    ids=["url", "user-info", "password"],
)
@pytest.mark.parametrize("url, user_info, password", STREAM_URLS)
@pytest.mark.parametrize("field", ["rtsp_url", "mjpeg_url"])
@pytest.mark.parametrize("exception_type", DISCLOSED_FAILURES)
def test_disclosed_message_hides_the_stream_url_of_the_request(
    client,
    platform,
    caplog,
    exception_type,
    field,
    url,
    user_info,
    password,
    template,
    expected,
):
    assert len(password) >= MIN_REDACTED_VALUE_LENGTH
    platform.modal.answer = {
        "exception_type": exception_type,
        "error_message": template.format(
            url=url, user_info=user_info, password=password
        ),
    }

    with caplog.at_level("DEBUG", logger="inference_server"):
        response = client.post(PATH, json=request_payload(**{field: url}))

    assert response.json() == {"message": expected, "error_type": exception_type}
    assert password not in caplog.text


@pytest.mark.parametrize(
    "address, message, expected",
    [
        (
            "http://camera.local/live/@main",
            "Could not open http://camera.local/live/session-token now",
            "Could not open *** now",
        ),
        (
            "http://camera.local:8080/live/@main",
            "Could not open x://camera.local:8080/live/session-token now",
            "Could not open x://camera.local/*** now",
        ),
        (
            "rtsp://10.0.0.5:554/stream",
            "Could not open rtsp://10.0.0.5:554/stream,session-token now",
            "Could not open *** now",
        ),
        (
            "rtsp://x:api_key=@camera.local/live",
            "Upstream refused api_key=session-token",
            "Upstream refused ******",
        ),
        (
            "admin:pa ss word@camera.local/live",
            "Password pa ss word was refused",
            "Password *** was refused",
        ),
        (
            "rtsp://admin:pa ss word@camera.local/live/@main",
            "Password pa ss word was refused",
            "Password *** was refused",
        ),
        (
            "rtsp://admin:pa ss word@10.0.0.5/stream",
            "Could not open rtsp://admin:pa ss word@10.0.0.5:554/stream now",
            "Could not open rtsp://***@10.0.0.5:554/stream now",
        ),
        ("rtsp://a:b@cam/stream", "Camera b refused a:b", "Camera b refused a:b"),
    ],
    ids=[
        "path-token",
        "path-token-other-scheme",
        "glued-token",
        "label",
        "no-scheme",
        "at-sign-in-path",
        "rendered-with-port",
        "short-values",
    ],
)
@pytest.mark.parametrize("field", ["rtsp_url", "mjpeg_url"])
def test_stream_url_of_the_request_never_unmasks_the_message(
    client, platform, caplog, field, address, message, expected
):
    platform.modal.answer = {
        "exception_type": "WorkflowError",
        "error_message": message,
    }

    with caplog.at_level("DEBUG", logger="inference_server"):
        response = client.post(PATH, json=request_payload(**{field: address}))

    assert response.json() == {"message": expected, "error_type": "WorkflowError"}
    for hidden in ("session-token", "pa ss word"):
        assert hidden not in caplog.text


@pytest.mark.parametrize(
    "credential",
    ["https://user:secretvalue@host/", "api_key=secretvalue"],
    ids=["url", "query-parameter"],
)
@pytest.mark.parametrize("exception_type", DISCLOSED_FAILURES)
def test_disclosed_message_hides_other_credentials(
    client, platform, caplog, exception_type, credential
):
    platform.modal.answer = {
        "exception_type": exception_type,
        "error_message": f"Could not open {credential} now",
    }

    with caplog.at_level("DEBUG", logger="inference_server"):
        response = client.post(PATH, json=request_payload())

    assert response.json()["message"].startswith("Could not open ")
    assert "secretvalue" not in response.text
    assert "secretvalue" not in caplog.text


@pytest.mark.parametrize("length", [2000, 2001, 5000])
@pytest.mark.parametrize("exception_type", DISCLOSED_FAILURES)
def test_disclosed_message_is_bounded(client, platform, exception_type, length):
    platform.modal.answer = {
        "exception_type": exception_type,
        "error_message": "x" * length,
    }

    response = client.post(PATH, json=request_payload())

    assert response.json() == {"message": "x" * 2000, "error_type": exception_type}


@pytest.mark.parametrize("exception_type", DISCLOSED_FAILURES)
def test_credential_lying_across_the_bound_leaves_no_prefix(
    client, platform, exception_type
):
    secret = "request-key-0123456789"
    platform.modal.answer = {
        "exception_type": exception_type,
        "error_message": f"{'x' * 1990}{secret} and more",
    }

    response = client.post(PATH, json=request_payload(api_key=secret))

    assert response.json()["message"] == f"{'x' * 1990}*** and mo"
    for start in range(len(secret) - 3):
        assert secret[start : start + 4] not in response.text


@pytest.mark.parametrize(
    "ice_config",
    [
        {
            "webrtc_turn_config": {
                "urls": "turn:host",
                "username": "user",
                "credential": "turn-credential",
            }
        },
        {
            "webrtc_config": {
                "iceServers": [
                    {"urls": "stun:host"},
                    {"urls": "turn:host", "credential": "turn-credential"},
                ]
            }
        },
    ],
    ids=["turn-config", "ice-servers"],
)
def test_logged_worker_failure_is_redacted_and_short(
    client, platform, caplog, ice_config
):
    secrets = ("request-key", "turn-credential")
    assert min(map(len, secrets)) >= MIN_REDACTED_VALUE_LENGTH
    platform.modal.answer = {
        "exception_type": "WorkflowError",
        "error_message": f"{' and '.join(secrets)} {'x' * 2000}",
    }

    with caplog.at_level("DEBUG", logger="inference_server"):
        response = client.post(
            PATH, json=request_payload(api_key="request-key", **ice_config)
        )

    assert response.status_code == 500
    assert response.json() == {
        "message": f"*** and *** {'x' * 1988}",
        "error_type": "WorkflowError",
    }
    for secret in secrets:
        assert secret not in caplog.text
    (record,) = [
        record
        for record in caplog.records
        if record.name == "inference_server.webrtc_worker.router"
    ]
    (worker_text,) = record.args
    assert worker_text.startswith("WorkflowError: *** and *** x")
    assert len(worker_text) <= 500


def test_worker_starts_on_its_own_threads_with_the_request_context(client, platform):
    observed = {}

    def on_spawn():
        observed["thread"] = threading.current_thread().name
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        observed["loop_checked"] = True

    def on_workspace_lookup():
        observed["request_value"] = REQUEST_VALUE.get()

    platform.modal.on_spawn = on_spawn
    platform.on_workspace_lookup = on_workspace_lookup

    response = client.post(PATH, json=request_payload())

    assert response.status_code == 200
    assert observed["thread"].startswith("webrtc-worker")
    assert observed["loop_checked"] is True
    assert observed["request_value"] == "set-for-request"
