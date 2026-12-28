import asyncio
import sys
import threading
import uuid
from contextvars import ContextVar
from queue import Empty

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from inference_server import configuration
from inference_server.legacy.errors import MIN_REDACTED_VALUE_LENGTH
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
    "answer, status, message",
    [
        (
            {
                "exception_type": "WorkflowSyntaxError",
                "error_message": MARKER,
                "error_context": MARKER,
                "inner_error": MARKER,
            },
            400,
            "Workflow definition is invalid.",
        ),
        (
            {
                "answer": {"type": "answer", "sdp": "answer-sdp"},
                "exception_type": "Exception",
                "error_message": MARKER,
            },
            *WORKER_FAILED,
        ),
        ({"process_id": "fc-1"}, *WORKER_FAILED),
    ],
)
def test_worker_failure_is_not_disclosed(client, platform, answer, status, message):
    platform.modal.answer = answer

    response = client.post(PATH, json=request_payload())

    assert response.status_code == status
    assert response.json() == {"message": message}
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
def test_reported_failure_answers_its_status_and_a_fixed_message(
    client, platform, caplog, exception_type, details
):
    status, message = REPORTED_FAILURES[exception_type]
    platform.modal.answer = {"exception_type": exception_type, **details}

    with caplog.at_level("DEBUG", logger="inference_server"):
        response = client.post(PATH, json=request_payload())

    assert response.status_code == status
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

    assert (response.status_code, response.json()["message"]) == WORKER_FAILED
    assert MARKER not in response.text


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
    assert response.json() == {"message": "Workflow could not be started."}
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
