import asyncio
import json
import logging
from typing import List, Tuple
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel
from starlette.requests import Request
from starlette.testclient import TestClient

import inference.core.interfaces.http.http_api as http_api
from inference.core.constants import WORKSPACE_ID_HEADER
from inference.core.exceptions import (
    MalformedRoboflowAPIResponseError,
    RoboflowAPIConnectionError,
    RoboflowAPIForbiddenError,
    RoboflowAPINotAuthorizedError,
    RoboflowAPINotNotFoundError,
    RoboflowAPITimeoutError,
    RoboflowAPIUnsuccessfulRequestError,
    RoboflowAPIUsagePausedError,
    WorkspaceLoadError,
)
from inference.core.interfaces.http.appliance_authorization import (
    CONFLICTING_API_KEYS_MESSAGE,
    GLOBAL_MANAGEMENT_ROUTE_MESSAGE,
    MAX_API_KEY_BYTES,
    MISSING_API_KEY_MESSAGE,
    UNAUTHORIZED_API_KEY_MESSAGE,
    ApplianceKeyAuthorizer,
    ApplianceKeyDecision,
    ConflictingApiKeysError,
    read_request_api_key,
    request_is_global_management,
    request_skips_api_key_check,
)
from inference.core.roboflow_api import ServerlessUsageCheckResponse

API_KEY = "appliance-key-7f3a"


def _under_cap(workspace_id: str = "workspace-a") -> ServerlessUsageCheckResponse:
    return ServerlessUsageCheckResponse(
        status_code=200,
        workspace_id=workspace_id,
        workspace_db_id="db-id-a",
        under_cap=True,
    )


def _over_cap(reason: str = "credit_cap_exceeded") -> ServerlessUsageCheckResponse:
    return ServerlessUsageCheckResponse(
        status_code=402,
        workspace_id="workspace-a",
        workspace_db_id="db-id-a",
        under_cap=False,
        error={
            "type": "AccessException",
            "reason": reason,
            "message": f"api_key={API_KEY} see https://app/settings/plan",
            "planCycleUsed": 1500.5,
            "cycleCreditCap": 1500,
        },
    )


INFER_PATH = "/infer/lmm/florence-2-base"


class _DummyInstrumentator:
    def __init__(self, app, model_manager, endpoint="/metrics"):
        self.app = app

    def set_stream_manager_client(self, stream_manager_client) -> None:
        pass


class _DummyResponse(BaseModel):
    ok: bool = True


def _inference_body(**extra) -> dict:
    body = {
        "model_id": "florence-2-base",
        "image": {"type": "url", "value": "https://example.com/test.jpg"},
        "prompt": "caption",
    }
    body.update(extra)

    return body


def _patch_modes(monkeypatch, *, appliance: bool, serverless: bool = False) -> None:
    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector, "async_push_usage_payloads", AsyncMock()
    )
    monkeypatch.setattr(http_api, "ON_PREMISE_APPLIANCE", appliance)
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", serverless)
    monkeypatch.setattr(http_api, "LAMBDA", False)
    monkeypatch.setattr(http_api, "OFFLINE_MODE", False)
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    monkeypatch.setattr(http_api, "WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT", None)


def _model_manager() -> MagicMock:
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0
    model_manager.infer_from_request_sync.return_value = _DummyResponse()

    return model_manager


def _usage_check_mock(outcome) -> AsyncMock:
    if isinstance(outcome, Exception):
        return AsyncMock(side_effect=outcome)

    return AsyncMock(return_value=outcome)


def _build_appliance_interface(monkeypatch, lookup: AsyncMock):
    _patch_modes(monkeypatch, appliance=True)
    monkeypatch.setattr(http_api, "get_serverless_usage_check_async", lookup)

    return http_api.HttpInterface(model_manager=_model_manager())


def test_query_key_is_checked_and_workspace_header_is_set(monkeypatch) -> None:
    lookup = AsyncMock(return_value=_under_cap())
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        response = client.post(
            INFER_PATH, params={"api_key": API_KEY}, json=_inference_body()
        )

    assert response.status_code == 200
    assert response.headers[WORKSPACE_ID_HEADER] == "workspace-a"
    lookup.assert_awaited_once_with(api_key=API_KEY)


def test_bearer_header_key_is_accepted(monkeypatch) -> None:
    lookup = AsyncMock(return_value=_under_cap())
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        response = client.post(
            INFER_PATH,
            headers={"Authorization": f"Bearer {API_KEY}"},
            json=_inference_body(),
        )

    assert response.status_code == 200
    lookup.assert_awaited_once_with(api_key=API_KEY)


def test_header_and_body_with_the_same_key_are_accepted(monkeypatch) -> None:
    lookup = AsyncMock(return_value=_under_cap())
    model_manager = _model_manager()
    _patch_modes(monkeypatch, appliance=True)
    monkeypatch.setattr(http_api, "get_serverless_usage_check_async", lookup)
    interface = http_api.HttpInterface(model_manager=model_manager)

    with TestClient(interface.app) as client:
        response = client.post(
            "/model/add",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={"model_id": "project-a/1", "api_key": API_KEY},
        )

    assert response.status_code == 200
    lookup.assert_awaited_once_with(api_key=API_KEY)
    assert model_manager.add_model.call_args.args[1] == API_KEY


OTHER_API_KEY = "appliance-key-9c2e"


@pytest.mark.parametrize(
    "path, params, headers, body_key",
    [
        # /infer/object_detection reads no query key: it runs with the body key.
        ("/infer/object_detection", {"api_key": API_KEY}, {}, OTHER_API_KEY),
        (INFER_PATH, {"api_key": API_KEY}, {}, OTHER_API_KEY),
        (
            INFER_PATH,
            {"api_key": API_KEY},
            {"Authorization": f"Bearer {OTHER_API_KEY}"},
            None,
        ),
        ("/model/add", {}, {"Authorization": f"Bearer {API_KEY}"}, OTHER_API_KEY),
    ],
)
def test_request_with_two_different_keys_is_refused(
    monkeypatch, path, params, headers, body_key
) -> None:
    # The routes do not all read the same channel, so the server must not
    # check one key and let the route run with another.
    lookup = AsyncMock(return_value=_under_cap())
    model_manager = _model_manager()
    _patch_modes(monkeypatch, appliance=True)
    monkeypatch.setattr(http_api, "get_serverless_usage_check_async", lookup)
    interface = http_api.HttpInterface(model_manager=model_manager)
    body = _inference_body(model_id="project-a/1")
    if body_key is not None:
        body["api_key"] = body_key

    with TestClient(interface.app) as client:
        response = client.post(path, params=params, headers=headers, json=body)

    assert response.status_code == 400
    assert response.json() == {"status": 400, "message": CONFLICTING_API_KEYS_MESSAGE}
    assert API_KEY not in response.text
    assert OTHER_API_KEY not in response.text
    lookup.assert_not_awaited()
    model_manager.add_model.assert_not_called()


@pytest.mark.parametrize("path", ["/model/add", "/infer/object_detection"])
def test_route_without_a_query_key_runs_with_the_checked_query_key(
    monkeypatch, path
) -> None:
    lookup = AsyncMock(return_value=_under_cap())
    model_manager = _model_manager()
    _patch_modes(monkeypatch, appliance=True)
    monkeypatch.setattr(http_api, "get_serverless_usage_check_async", lookup)
    interface = http_api.HttpInterface(model_manager=model_manager)

    with TestClient(interface.app) as client:
        client.post(
            path,
            params={"api_key": API_KEY},
            json=_inference_body(model_id="project-a/1"),
        )

    lookup.assert_awaited_once_with(api_key=API_KEY)
    assert model_manager.add_model.call_args.args[1] == API_KEY


def test_json_body_key_is_checked_without_a_header(monkeypatch) -> None:
    lookup = AsyncMock(return_value=_under_cap())
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        response = client.post(INFER_PATH, json=_inference_body(api_key=API_KEY))

    assert response.status_code == 200
    lookup.assert_awaited_once_with(api_key=API_KEY)


def test_empty_query_key_wins_and_counts_as_no_key(monkeypatch) -> None:
    lookup = AsyncMock(return_value=_under_cap())
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        response = client.post(
            INFER_PATH,
            params={"api_key": ""},
            json=_inference_body(api_key=API_KEY),
        )

    assert response.status_code == 401
    lookup.assert_not_awaited()


def test_request_without_key_is_refused(monkeypatch) -> None:
    lookup = AsyncMock(return_value=_under_cap())
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        response = client.post(INFER_PATH, json=_inference_body())

    assert response.status_code == 401
    assert response.json() == {"status": 401, "message": MISSING_API_KEY_MESSAGE}
    lookup.assert_not_awaited()


def test_form_body_key_is_not_read(monkeypatch) -> None:
    lookup = AsyncMock(return_value=_under_cap())
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        response = client.post(INFER_PATH, data={"api_key": API_KEY})

    assert response.status_code == 401
    lookup.assert_not_awaited()


OVERSIZED_API_KEY = "k" * (MAX_API_KEY_BYTES + 1)


@pytest.mark.parametrize(
    "oversized_key_request",
    [
        {"params": {"api_key": OVERSIZED_API_KEY}, "json": _inference_body()},
        {
            "headers": {"Authorization": f"Bearer {OVERSIZED_API_KEY}"},
            "json": _inference_body(),
        },
        {"json": _inference_body(api_key=OVERSIZED_API_KEY)},
    ],
    ids=["query", "header", "json_body"],
)
def test_oversized_key_gets_the_unknown_key_answer_without_a_lookup(
    monkeypatch, oversized_key_request
) -> None:
    lookup = AsyncMock(return_value=ServerlessUsageCheckResponse(status_code=401))
    model_manager = _model_manager()
    _patch_modes(monkeypatch, appliance=True)
    monkeypatch.setattr(http_api, "get_serverless_usage_check_async", lookup)
    interface = http_api.HttpInterface(model_manager=model_manager)

    with TestClient(interface.app) as client:
        unknown = client.post(
            INFER_PATH, params={"api_key": API_KEY}, json=_inference_body()
        )
        oversized = client.post(INFER_PATH, **oversized_key_request)

    assert oversized.status_code == unknown.status_code == 401
    assert oversized.json() == unknown.json()
    assert oversized.json() == {"status": 401, "message": UNAUTHORIZED_API_KEY_MESSAGE}
    assert "Retry-After" not in oversized.headers
    lookup.assert_awaited_once_with(api_key=API_KEY)
    model_manager.infer_from_request_sync.assert_not_called()


@pytest.mark.parametrize(
    "outcome, expected_status, expected_message",
    [
        (RoboflowAPINotAuthorizedError("revoked"), 401, "Unauthorized api_key."),
        (
            ServerlessUsageCheckResponse(status_code=401),
            401,
            "Unauthorized api_key.",
        ),
        (
            _over_cap(),
            403,
            "Workspace workspace-a has used its inference quota (1500.5 of 1500 "
            "credits). Ask your organization administrator to raise the workspace "
            "quota.",
        ),
        (
            _over_cap(reason="workspace_restricted"),
            403,
            "Workspace workspace-a is restricted. Ask your organization "
            "administrator to restore access.",
        ),
        (
            RoboflowAPIForbiddenError("scope"),
            403,
            "The api_key is not allowed to use this inference server.",
        ),
        (
            RoboflowAPIUsagePausedError("paused"),
            403,
            "Usage of this api_key is paused. Ask your workspace administrator to "
            "re-enable it.",
        ),
    ],
)
def test_refused_key_answer_is_cached(
    monkeypatch, outcome, expected_status, expected_message
) -> None:
    lookup = _usage_check_mock(outcome)
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        responses = [
            client.post(INFER_PATH, params={"api_key": API_KEY}, json=_inference_body())
            for _ in range(2)
        ]

    for response in responses:
        assert response.status_code == expected_status
        assert response.json() == {
            "status": expected_status,
            "message": expected_message,
        }
    assert lookup.await_count == 1


@pytest.mark.parametrize(
    "outcome, error_type",
    [
        (RoboflowAPIConnectionError("down"), "RoboflowAPIConnectionError"),
        (RoboflowAPITimeoutError("slow"), "RoboflowAPITimeoutError"),
        (
            RoboflowAPIUnsuccessfulRequestError("500"),
            "RoboflowAPIUnsuccessfulRequestError",
        ),
        (RoboflowAPINotNotFoundError("404"), "RoboflowAPINotNotFoundError"),
        (
            MalformedRoboflowAPIResponseError("not json"),
            "MalformedRoboflowAPIResponseError",
        ),
        (WorkspaceLoadError("incomplete usage check"), "WorkspaceLoadError"),
        (
            ServerlessUsageCheckResponse(status_code=200, workspace_id="w"),
            "UsageCheckStatus200",
        ),
        (
            ServerlessUsageCheckResponse(
                status_code=200, workspace_db_id="db-id-a", under_cap=True
            ),
            "UsageCheckStatus200",
        ),
        (
            ServerlessUsageCheckResponse(
                status_code=200,
                workspace_id="workspace-a\r\nX-Injected: 1",
                workspace_db_id="db-id-a",
                under_cap=True,
            ),
            "UsageCheckStatus200",
        ),
        (
            ServerlessUsageCheckResponse(
                status_code=200,
                workspace_id="workspace-a",
                workspace_db_id="db id\r\n",
                under_cap=True,
            ),
            "UsageCheckStatus200",
        ),
    ],
)
def test_unreachable_appliance_api_fails_closed_and_is_not_cached(
    monkeypatch, outcome, error_type
) -> None:
    lookup = _usage_check_mock(outcome)
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        responses = [
            client.post(INFER_PATH, params={"api_key": API_KEY}, json=_inference_body())
            for _ in range(2)
        ]

    for response in responses:
        assert response.status_code == 503
        assert response.headers["Retry-After"] == "5"
        assert response.json()["message"] == (
            "The api_key could not be verified because the appliance API did not "
            f"answer ({error_type}). The request was refused."
        )
    assert lookup.await_count == 2


def test_accepted_key_is_cached(monkeypatch) -> None:
    lookup = AsyncMock(return_value=_under_cap())
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        for _ in range(3):
            response = client.post(
                INFER_PATH, params={"api_key": API_KEY}, json=_inference_body()
            )
            assert response.status_code == 200

    assert lookup.await_count == 1


@pytest.mark.parametrize(
    "method, path",
    [
        ("GET", "/"),
        ("GET", "/info"),
        ("GET", "/healthz"),
        ("GET", "/readiness"),
        ("GET", "/openapi.json"),
        ("GET", "/model/registry"),
        ("HEAD", "/healthz"),
        ("GET", "/_next/static/chunks/app.js"),
        ("OPTIONS", INFER_PATH),
    ],
)
def test_probe_and_listing_paths_need_no_key(monkeypatch, method, path) -> None:
    lookup = AsyncMock(return_value=_under_cap())
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        response = client.request(method, path)

    assert response.status_code != 401
    lookup.assert_not_awaited()


@pytest.mark.parametrize(
    "method, path",
    [
        ("DELETE", "/model/registry"),
        ("POST", "/model/registry"),
        ("POST", "/model/clear"),
        ("GET", "/device/stats"),
        ("HEAD", "/device/stats"),
        ("POST", "/workflows/run"),
        # The probe and asset paths are public for reads only.
        ("POST", "/healthz"),
        ("DELETE", "/metrics"),
        ("POST", "/static/index.html"),
        # No mount serves this path, so the legacy /{dataset_id}/{version_id}
        # model route would run.
        ("GET", "/_next/1"),
        ("POST", "/_next/1"),
    ],
)
def test_other_methods_and_management_paths_need_a_key(
    monkeypatch, method, path
) -> None:
    lookup = AsyncMock(return_value=_under_cap())
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        response = client.request(method, path)

    assert response.status_code == 401
    lookup.assert_not_awaited()


@pytest.mark.parametrize(
    "method, path, body",
    [
        ("POST", "/model/remove", {"model_id": "other-workspace-project/1"}),
        ("POST", "/model/clear", None),
        ("GET", "/clear_cache", None),
    ],
)
def test_workspace_key_cannot_call_global_management_routes(
    monkeypatch, method, path, body
) -> None:
    lookup = AsyncMock(return_value=_under_cap())
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        response = client.request(method, path, params={"api_key": API_KEY}, json=body)

    assert response.status_code == 403
    assert response.json() == {
        "status": 403,
        "message": GLOBAL_MANAGEMENT_ROUTE_MESSAGE,
    }
    lookup.assert_awaited_once_with(api_key=API_KEY)
    interface.model_manager.remove.assert_not_called()
    interface.model_manager.clear.assert_not_called()


@pytest.mark.parametrize(
    "path, params",
    [
        ("/notebook/start", {"browserless": "true"}),
        ("/logs", {}),
    ],
)
def test_workspace_key_cannot_read_server_wide_notebook_or_logs(
    monkeypatch, path, params
) -> None:
    import inference.core.logging.memory_handler as memory_handler

    start_notebook = MagicMock()
    get_recent_logs = MagicMock(return_value=[])
    monkeypatch.setattr(http_api, "NOTEBOOK_ENABLED", True)
    monkeypatch.setattr(http_api, "start_notebook", start_notebook)
    monkeypatch.setattr(memory_handler, "is_memory_logging_enabled", lambda: True)
    monkeypatch.setattr(memory_handler, "get_recent_logs", get_recent_logs)
    lookup = AsyncMock(return_value=_under_cap())
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        response = client.get(path, params={"api_key": API_KEY, **params})

    assert response.status_code == 403
    assert response.json() == {
        "status": 403,
        "message": GLOBAL_MANAGEMENT_ROUTE_MESSAGE,
    }
    lookup.assert_awaited_once_with(api_key=API_KEY)
    start_notebook.assert_not_called()
    get_recent_logs.assert_not_called()


STREAM_PIPELINE_ROUTES = [
    ("GET", "/inference_pipelines/list"),
    ("GET", "/inference_pipelines/pipeline-of-b/status"),
    ("POST", "/inference_pipelines/initialise"),
    ("POST", "/inference_pipelines/initialise_webrtc"),
    ("POST", "/inference_pipelines/pipeline-of-b/pause"),
    ("POST", "/inference_pipelines/pipeline-of-b/resume"),
    ("POST", "/inference_pipelines/pipeline-of-b/terminate"),
    ("GET", "/inference_pipelines/pipeline-of-b/consume"),
]
STREAM_MANAGER_OPERATIONS = [
    "list_pipelines",
    "get_status",
    "initialise_pipeline",
    "initialise_webrtc_pipeline",
    "pause_pipeline",
    "resume_pipeline",
    "terminate_pipeline",
    "consume_pipeline_result",
]


@pytest.mark.parametrize("method, path", STREAM_PIPELINE_ROUTES)
def test_workspace_keys_cannot_manage_stream_pipelines(
    monkeypatch, method, path
) -> None:
    # Pipelines are kept by id only, with no owning workspace, so a key of
    # workspace A must not list, read or control a pipeline of workspace B.
    stream_manager = AsyncMock()
    monkeypatch.setattr(http_api, "ENABLE_STREAM_API", True)
    monkeypatch.setattr(
        http_api.StreamManagerClient, "init", MagicMock(return_value=stream_manager)
    )
    workspaces_by_key = {"key-of-a": "workspace-a", "key-of-b": "workspace-b"}

    async def usage_check(api_key: str) -> ServerlessUsageCheckResponse:
        return _under_cap(workspace_id=workspaces_by_key[api_key])

    lookup = AsyncMock(side_effect=usage_check)
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        responses = [
            client.request(method, path, params={"api_key": api_key}, json={})
            for api_key in workspaces_by_key
        ]

    for response in responses:
        assert response.status_code == 403
        assert response.json() == {
            "status": 403,
            "message": GLOBAL_MANAGEMENT_ROUTE_MESSAGE,
        }
    assert lookup.await_count == 2
    for operation in STREAM_MANAGER_OPERATIONS:
        getattr(stream_manager, operation).assert_not_awaited()


@pytest.mark.parametrize(
    "path, expected",
    [
        ("/inference_pipelines/list", True),
        ("/inference_pipelines/pipeline-of-b/terminate", True),
        ("/model/clear", True),
        ("/inference_pipelines_report", False),
        ("/infer/object_detection", False),
    ],
)
def test_global_management_routes_include_every_stream_pipeline_route(
    path, expected
) -> None:
    assert request_is_global_management(_request("GET", path)) is expected


def test_no_answer_or_log_line_contains_the_key(monkeypatch, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    statuses = []
    for outcome in (
        RoboflowAPINotAuthorizedError("revoked"),
        RoboflowAPIUsagePausedError("paused"),
        _over_cap(),
        RoboflowAPIConnectionError("down"),
    ):
        lookup = _usage_check_mock(outcome)
        interface = _build_appliance_interface(monkeypatch, lookup)
        with TestClient(interface.app) as client:
            response = client.post(
                INFER_PATH, params={"api_key": API_KEY}, json=_inference_body()
            )
        statuses.append(response.status_code)
        assert API_KEY not in response.text

    assert statuses == [401, 403, 403, 503]
    # The test client logs its own request URL; only server records count.
    server_records = [
        record.getMessage()
        for record in caplog.records
        if not record.name.startswith("httpx")
    ]
    assert server_records
    assert not [message for message in server_records if API_KEY in message]


@pytest.mark.parametrize(
    "setting, value",
    [
        ("GCP_SERVERLESS", True),
        ("LAMBDA", True),
        ("OFFLINE_MODE", True),
        ("DEDICATED_DEPLOYMENT_WORKSPACE_URL", "workspace-a"),
        ("WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT", ["workspace-a"]),
    ],
)
def test_appliance_mode_refuses_a_second_auth_policy(
    monkeypatch, setting, value
) -> None:
    _patch_modes(monkeypatch, appliance=True)
    monkeypatch.setattr(http_api, setting, value)

    with pytest.raises(RuntimeError, match="ON_PREMISE_APPLIANCE cannot be combined"):
        http_api.HttpInterface(model_manager=_model_manager())


def _route_table(interface) -> List[Tuple[str, Tuple[str, ...]]]:
    return sorted(
        (route.path, tuple(sorted(getattr(route, "methods", None) or ())))
        for route in interface.app.routes
    )


def _middleware_stack(interface) -> List[str]:
    stack = []
    for middleware in interface.app.user_middleware:
        dispatch = middleware.kwargs.get("dispatch")
        stack.append(dispatch.__name__ if dispatch else middleware.cls.__name__)

    return stack


@pytest.mark.parametrize("serverless", [False, True])
def test_mode_off_adds_no_middleware_and_no_route(monkeypatch, serverless) -> None:
    _patch_modes(monkeypatch, appliance=False, serverless=serverless)
    interface_off = http_api.HttpInterface(model_manager=_model_manager())

    assert "check_authorization_on_premise_appliance" not in _middleware_stack(
        interface_off
    )
    if serverless:
        return

    _patch_modes(monkeypatch, appliance=True)
    interface_on = http_api.HttpInterface(model_manager=_model_manager())

    assert _route_table(interface_on) == _route_table(interface_off)
    stack_on = _middleware_stack(interface_on)
    stack_on.remove("check_authorization_on_premise_appliance")
    assert stack_on == _middleware_stack(interface_off)


def _request(
    method: str,
    path: str,
    body: bytes = b"",
    content_type: str = "",
    query_string: bytes = b"",
    send_length: bool = True,
) -> Request:
    headers = []
    if send_length:
        headers.append((b"content-length", str(len(body)).encode()))
    if content_type:
        headers.append((b"content-type", content_type.encode()))
    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "raw_path": path.encode(),
        "query_string": query_string,
        "headers": headers,
    }

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


@pytest.mark.parametrize(
    "method, body, content_type, expected",
    [
        ("GET", b"", "", True),
        ("POST", b'{"blocks": []}', "application/json", True),
        (
            "POST",
            b'{"dynamic_blocks_definitions": [{"type": "x"}]}',
            "application/json",
            False,
        ),
        ("POST", b"", "", False),
        ("POST", b"not json", "application/json", False),
    ],
)
def test_block_description_needs_a_key_only_with_dynamic_blocks(
    method, body, content_type, expected
) -> None:
    request = _request(
        method, "/workflows/blocks/describe", body=body, content_type=content_type
    )

    assert asyncio.run(request_skips_api_key_check(request)) is expected


def test_chunked_json_body_is_read_without_content_length() -> None:
    # A chunked request has no Content-Length header; its body still counts.
    body_only = _request(
        "POST",
        INFER_PATH,
        body=json.dumps({"api_key": API_KEY}).encode(),
        content_type="application/json",
        send_length=False,
    )
    two_keys = _request(
        "POST",
        INFER_PATH,
        body=json.dumps({"api_key": OTHER_API_KEY}).encode(),
        content_type="application/json",
        query_string=f"api_key={API_KEY}".encode(),
        send_length=False,
    )
    dynamic_blocks = _request(
        "POST",
        "/workflows/blocks/describe",
        body=b'{"dynamic_blocks_definitions": [{"type": "x"}]}',
        content_type="application/json",
        send_length=False,
    )

    assert asyncio.run(read_request_api_key(body_only)) == API_KEY
    with pytest.raises(ConflictingApiKeysError):
        asyncio.run(read_request_api_key(two_keys))
    assert asyncio.run(request_skips_api_key_check(dynamic_blocks)) is False


def _chunked_json(payload: dict):
    data = json.dumps(payload).encode()

    def chunks():
        yield data[: len(data) // 2]
        yield data[len(data) // 2 :]

    return chunks()


def test_chunked_body_key_is_checked(monkeypatch) -> None:
    lookup = AsyncMock(return_value=_under_cap())
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        response = client.post(
            INFER_PATH,
            headers={"Content-Type": "application/json"},
            content=_chunked_json(_inference_body(api_key=API_KEY)),
        )

    assert response.status_code == 200
    lookup.assert_awaited_once_with(api_key=API_KEY)


def test_chunked_body_with_another_key_is_refused(monkeypatch) -> None:
    lookup = AsyncMock(return_value=_under_cap())
    interface = _build_appliance_interface(monkeypatch, lookup)

    with TestClient(interface.app) as client:
        response = client.post(
            INFER_PATH,
            params={"api_key": API_KEY},
            headers={"Content-Type": "application/json"},
            content=_chunked_json(_inference_body(api_key=OTHER_API_KEY)),
        )

    assert response.status_code == 400
    assert response.json() == {"status": 400, "message": CONFLICTING_API_KEYS_MESSAGE}
    lookup.assert_not_awaited()


def test_host_header_cannot_change_the_checked_path() -> None:
    request = _request("POST", INFER_PATH)
    request.scope["headers"].append((b"host", b"x?/docs"))

    assert asyncio.run(request_skips_api_key_check(request)) is False
    assert asyncio.run(read_request_api_key(request)) is None


class _ManualClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_authorizer_expires_accepted_and_refused_keys() -> None:
    clock = _ManualClock()
    lookup = AsyncMock(
        side_effect=[_under_cap(), ServerlessUsageCheckResponse(status_code=401)]
    )
    authorizer = ApplianceKeyAuthorizer(
        lookup,
        ttl_seconds=300,
        negative_ttl_seconds=30,
        max_size=10,
        lookup_timeout_seconds=5,
        max_concurrent_lookups=8,
        timer=clock,
    )

    async def scenario() -> list:
        decisions = [await authorizer.authorize(API_KEY)]
        clock.now = 299
        decisions.append(await authorizer.authorize(API_KEY))
        clock.now = 301
        decisions.append(await authorizer.authorize(API_KEY))
        clock.now = 330
        decisions.append(await authorizer.authorize(API_KEY))
        return decisions

    decisions = asyncio.run(scenario())

    assert [d.status_code for d in decisions] == [200, 200, 401, 401]
    assert lookup.await_count == 2


def test_authorizer_shares_one_lookup_between_concurrent_requests() -> None:
    calls = []

    async def slow_lookup(api_key: str) -> ServerlessUsageCheckResponse:
        calls.append(api_key)
        await asyncio.sleep(0.05)
        return _under_cap()

    authorizer = ApplianceKeyAuthorizer(
        slow_lookup,
        ttl_seconds=300,
        negative_ttl_seconds=30,
        max_size=10,
        lookup_timeout_seconds=5,
        max_concurrent_lookups=8,
    )

    async def scenario() -> list:
        return await asyncio.gather(*(authorizer.authorize(API_KEY) for _ in range(20)))

    decisions = asyncio.run(scenario())

    assert len(calls) == 1
    assert {(d.workspace_id, d.workspace_db_id) for d in decisions} == {
        ("workspace-a", "db-id-a")
    }


def test_authorizer_lookup_survives_a_cancelled_waiter() -> None:
    calls = []

    async def slow_lookup(api_key: str) -> ServerlessUsageCheckResponse:
        calls.append(api_key)
        await asyncio.sleep(0.05)
        return _under_cap()

    authorizer = ApplianceKeyAuthorizer(
        slow_lookup,
        ttl_seconds=300,
        negative_ttl_seconds=30,
        max_size=10,
        lookup_timeout_seconds=5,
        max_concurrent_lookups=8,
    )

    async def scenario():
        first = asyncio.ensure_future(authorizer.authorize(API_KEY))
        second = asyncio.ensure_future(authorizer.authorize(API_KEY))
        await asyncio.sleep(0.01)
        first.cancel()
        return await second

    decision = asyncio.run(scenario())

    assert decision.status_code == 200
    assert len(calls) == 1


def test_authorizer_cache_size_is_bounded() -> None:
    lookup = AsyncMock(return_value=_under_cap())
    authorizer = ApplianceKeyAuthorizer(
        lookup,
        ttl_seconds=300,
        negative_ttl_seconds=30,
        max_size=2,
        lookup_timeout_seconds=5,
        max_concurrent_lookups=8,
    )

    async def scenario() -> None:
        for api_key in ("key-1", "key-2", "key-3", "key-1"):
            await authorizer.authorize(api_key)

    asyncio.run(scenario())

    assert [call.args[0] for call in lookup.await_args_list] == [
        "key-1",
        "key-2",
        "key-3",
        "key-1",
    ]


def _refusing_authorizer(usage_check) -> ApplianceKeyAuthorizer:
    return ApplianceKeyAuthorizer(
        usage_check,
        ttl_seconds=300,
        negative_ttl_seconds=30,
        max_size=10,
        lookup_timeout_seconds=5,
        max_concurrent_lookups=8,
    )


UNKNOWN_KEY_DECISION = ApplianceKeyDecision(
    status_code=401, message=UNAUTHORIZED_API_KEY_MESSAGE
)


def test_authorizer_looks_up_a_key_at_the_size_limit_and_not_a_longer_key() -> None:
    key_at_limit = "k" * MAX_API_KEY_BYTES
    key_over_limit = key_at_limit + "k"
    lookup = AsyncMock(return_value=ServerlessUsageCheckResponse(status_code=401))
    authorizer = _refusing_authorizer(lookup)

    async def scenario() -> list:
        return [
            await authorizer.authorize(key_at_limit),
            await authorizer.authorize(key_over_limit),
        ]

    decisions = asyncio.run(scenario())

    assert decisions == [UNKNOWN_KEY_DECISION, UNKNOWN_KEY_DECISION]
    assert [call.args[0] for call in lookup.await_args_list] == [key_at_limit]
    assert list(authorizer._refused) == [key_at_limit]
    assert len(authorizer._accepted) == 0


def test_authorizer_refuses_an_oversized_key_before_it_schedules_a_lookup() -> None:
    lookup = AsyncMock(return_value=ServerlessUsageCheckResponse(status_code=401))
    authorizer = _refusing_authorizer(lookup)

    async def scenario() -> tuple:
        request = asyncio.ensure_future(
            authorizer.authorize("k" * (MAX_API_KEY_BYTES + 1))
        )
        # One turn of the event loop: a refusal that needs no lookup is ready.
        await asyncio.sleep(0)
        answered_at_once = request.done()
        pending_keys = list(authorizer._pending)
        return answered_at_once, pending_keys, await request

    answered_at_once, pending_keys, decision = asyncio.run(scenario())

    assert answered_at_once is True
    assert pending_keys == []
    assert decision == UNKNOWN_KEY_DECISION
    lookup.assert_not_awaited()
    assert len(authorizer._refused) == 0
    assert len(authorizer._accepted) == 0


@pytest.mark.parametrize(
    "character, bytes_per_character",
    [("\u00e9", 2), ("\u20ac", 3), ("\ud800", 3)],
    ids=["two_byte_character", "three_byte_character", "lone_surrogate"],
)
def test_authorizer_counts_the_key_size_in_bytes(
    character: str, bytes_per_character: int
) -> None:
    # Both keys have fewer characters than the limit has bytes.
    key_within_limit = character * (MAX_API_KEY_BYTES // bytes_per_character)
    key_over_limit = character * (MAX_API_KEY_BYTES // bytes_per_character + 1)
    lookup = AsyncMock(return_value=ServerlessUsageCheckResponse(status_code=401))
    authorizer = _refusing_authorizer(lookup)

    async def scenario() -> list:
        return [
            await authorizer.authorize(key_within_limit),
            await authorizer.authorize(key_over_limit),
        ]

    decisions = asyncio.run(scenario())

    assert len(key_over_limit) < MAX_API_KEY_BYTES
    assert decisions == [UNKNOWN_KEY_DECISION, UNKNOWN_KEY_DECISION]
    assert [call.args[0] for call in lookup.await_args_list] == [key_within_limit]
    assert list(authorizer._refused) == [key_within_limit]


def test_quota_message_leaves_out_amounts_the_api_did_not_send() -> None:
    over_cap = ServerlessUsageCheckResponse(
        status_code=402,
        workspace_id=None,
        under_cap=False,
        error={"reason": "credit_cap_exceeded", "cycleCreditCap": "none"},
    )
    authorizer = ApplianceKeyAuthorizer(
        AsyncMock(return_value=over_cap),
        ttl_seconds=300,
        negative_ttl_seconds=30,
        max_size=10,
        lookup_timeout_seconds=5,
        max_concurrent_lookups=8,
    )

    decision = asyncio.run(authorizer.authorize(API_KEY))

    assert decision.status_code == 403
    assert decision.message == (
        "The workspace has used its inference quota. Ask your organization "
        "administrator to raise the workspace quota."
    )


def test_quota_message_leaves_out_an_amount_too_large_for_a_float() -> None:
    over_cap = ServerlessUsageCheckResponse(
        status_code=402,
        workspace_id="workspace-a",
        under_cap=False,
        error={
            "reason": "credit_cap_exceeded",
            "planCycleUsed": 10**400,
            "cycleCreditCap": 1500,
        },
    )
    authorizer = ApplianceKeyAuthorizer(
        AsyncMock(return_value=over_cap),
        ttl_seconds=300,
        negative_ttl_seconds=30,
        max_size=10,
        lookup_timeout_seconds=5,
        max_concurrent_lookups=8,
    )

    decision = asyncio.run(authorizer.authorize(API_KEY))

    assert decision.status_code == 403
    assert decision.message == (
        "Workspace workspace-a has used its inference quota. Ask your "
        "organization administrator to raise the workspace quota."
    )


@pytest.mark.parametrize(
    "amount",
    # json.loads reads 1e999 as infinity, as it reads the usage check answer.
    ["inf", json.loads("1e999"), "-inf", "nan"],
)
def test_quota_message_leaves_out_an_amount_that_is_not_finite(amount) -> None:
    over_cap = ServerlessUsageCheckResponse(
        status_code=402,
        workspace_id="workspace-a",
        under_cap=False,
        error={
            "reason": "credit_cap_exceeded",
            "planCycleUsed": amount,
            "cycleCreditCap": 1500,
        },
    )
    authorizer = ApplianceKeyAuthorizer(
        AsyncMock(return_value=over_cap),
        ttl_seconds=300,
        negative_ttl_seconds=30,
        max_size=10,
        lookup_timeout_seconds=5,
        max_concurrent_lookups=8,
    )

    decision = asyncio.run(authorizer.authorize(API_KEY))

    assert decision.status_code == 403
    assert decision.message == (
        "Workspace workspace-a has used its inference quota. Ask your "
        "organization administrator to raise the workspace quota."
    )


@pytest.mark.parametrize(
    "workspace_id",
    [f"workspace-a {API_KEY}", "workspace-a\r\nX-Injected: 1"],
)
def test_quota_message_leaves_out_a_workspace_id_that_is_not_a_slug(
    workspace_id,
) -> None:
    over_cap = ServerlessUsageCheckResponse(
        status_code=402,
        workspace_id=workspace_id,
        under_cap=False,
        error={"reason": "credit_cap_exceeded"},
    )
    authorizer = ApplianceKeyAuthorizer(
        AsyncMock(return_value=over_cap),
        ttl_seconds=300,
        negative_ttl_seconds=30,
        max_size=10,
        lookup_timeout_seconds=5,
        max_concurrent_lookups=8,
    )

    decision = asyncio.run(authorizer.authorize(API_KEY))

    assert decision.status_code == 403
    assert decision.message == (
        "The workspace has used its inference quota. Ask your organization "
        "administrator to raise the workspace quota."
    )


def test_authorizer_answers_503_when_the_usage_check_is_slow() -> None:
    async def hung_usage_check(api_key: str) -> ServerlessUsageCheckResponse:
        await asyncio.sleep(10)
        return _under_cap()

    authorizer = ApplianceKeyAuthorizer(
        hung_usage_check,
        ttl_seconds=300,
        negative_ttl_seconds=30,
        max_size=10,
        lookup_timeout_seconds=0.05,
        max_concurrent_lookups=8,
    )

    async def scenario() -> list:
        return await asyncio.wait_for(
            asyncio.gather(*(authorizer.authorize(API_KEY) for _ in range(5))),
            timeout=2,
        )

    decisions = asyncio.run(scenario())

    assert {d.status_code for d in decisions} == {503}
    assert "TimeoutError" in decisions[0].message
    assert decisions[0].retry_after_seconds == 5


def test_authorizer_bounds_concurrent_usage_checks() -> None:
    in_flight = 0
    peak = 0

    async def slow_usage_check(api_key: str) -> ServerlessUsageCheckResponse:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return ServerlessUsageCheckResponse(status_code=401)

    authorizer = ApplianceKeyAuthorizer(
        slow_usage_check,
        ttl_seconds=300,
        negative_ttl_seconds=30,
        max_size=100,
        lookup_timeout_seconds=5,
        max_concurrent_lookups=3,
    )

    async def scenario() -> list:
        return await asyncio.gather(
            *(authorizer.authorize(f"key-{index}") for index in range(20))
        )

    decisions = asyncio.run(scenario())

    assert peak == 3
    assert {d.status_code for d in decisions} == {401}
