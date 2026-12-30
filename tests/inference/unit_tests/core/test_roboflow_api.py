import json
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Type
from unittest import mock
from unittest.mock import MagicMock

import aiohttp
import pytest
import requests.exceptions
from aioresponses import aioresponses
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError
from requests_mock import ANY, Mocker
from yarl import URL

from inference.core import roboflow_api
from inference.core.cache import MemoryCache
from inference.core.env import API_BASE_URL
from inference.core.exceptions import (
    MalformedRoboflowAPIResponseError,
    MalformedWorkflowResponseError,
    MissingDefaultModelError,
    PaymentRequiredError,
    RetryRequestError,
    RoboflowAPIConnectionError,
    RoboflowAPIForbiddenError,
    RoboflowAPIIAlreadyAnnotatedError,
    RoboflowAPIIAnnotationRejectionError,
    RoboflowAPIImageUploadRejectionError,
    RoboflowAPIImageUploadUncertainError,
    RoboflowAPINotAuthorizedError,
    RoboflowAPINotNotFoundError,
    RoboflowAPITimeoutError,
    RoboflowAPIUnsuccessfulRequestError,
    RoboflowAPIUsagePausedError,
    WorkspaceLoadError,
)
from inference.core.roboflow_api import (
    ModelEndpointType,
    ServerlessUsageCheckResponse,
    add_custom_metadata,
    annotate_image_at_roboflow,
    batch_update_image_metadata_at_roboflow,
    build_roboflow_api_headers,
    delete_cached_workflow_response_if_exists,
    get_extra_weights_provider_headers,
    get_from_url,
    get_model_metadata_from_inference_models_registry,
    get_roboflow_active_learning_configuration,
    get_roboflow_dataset_type,
    get_roboflow_labeling_batches,
    get_roboflow_labeling_jobs,
    get_roboflow_model_data,
    get_roboflow_model_type,
    get_roboflow_workspace,
    get_roboflow_workspace_async,
    get_serverless_usage_check_async,
    get_workflow_specification,
    post_to_roboflow_api,
    raise_from_lambda,
    register_image_at_roboflow,
    search_project_images_at_roboflow,
    send_inference_results_to_model_monitoring,
    service_secret_is_valid,
    update_image_metadata_at_roboflow,
    wrap_roboflow_api_errors,
    wrap_roboflow_api_errors_async,
)
from inference.core.utils import credentials, url_utils
from inference.core.utils.url_utils import wrap_url
from inference.core.version import __version__


class TestException(Exception):
    pass


def _assert_request_query_seen(requests_mock: Mocker, expected_query: str) -> None:
    """Assert the call under test carried ``expected_query``.

    Equality against the most recent request that carried a query string - not
    membership in the whole history, which would let an unrelated earlier
    request satisfy the assertion while the call under test silently dropped its
    api key. Plain ``last_request`` is not reliable either: background threads
    (a usage-tracking sender started when another suite imports
    ``usage_collector``) issue query-less POSTs that can land between the call
    and the assertion.
    """
    queried = [request for request in requests_mock.request_history if request.query]
    assert queried, "No request carrying a query string was recorded"
    assert queried[-1].query == expected_query, [request.query for request in queried]


@pytest.mark.parametrize(
    "workspace_id",
    ["workspace", "my-workspace", "my_workspace", "-li3oe", "_workspace"],
)
def test_workspace_id_validation_accepts_workspace_slugs(workspace_id: str) -> None:
    assert roboflow_api.workspace_id_is_valid(workspace_id) is True


@pytest.mark.parametrize(
    "workspace_id",
    [
        None,
        "",
        " ",
        123,
        [],
        {},
        " workspace",
        "workspace ",
        "work space",
        "workspace\r\nx",
        "workspace/x",
        "workspace?x",
        "\x00workspace",
        "\ud800",
    ],
)
def test_workspace_id_validation_rejects_malformed_values(workspace_id) -> None:
    assert roboflow_api.workspace_id_is_valid(workspace_id) is False


@pytest.mark.parametrize("workspace_db_id", ["workspace-db-id", "opaque/id?value"])
def test_workspace_db_id_validation_accepts_visible_ascii(
    workspace_db_id: str,
) -> None:
    assert roboflow_api.workspace_db_id_is_valid(workspace_db_id) is True


@pytest.mark.parametrize(
    "workspace_db_id",
    [None, "", " ", "workspace db", "workspace\r\nx", "\x00workspace", "\ud800"],
)
def test_workspace_db_id_validation_rejects_unsafe_header_values(
    workspace_db_id,
) -> None:
    assert roboflow_api.workspace_db_id_is_valid(workspace_db_id) is False


@pytest.mark.parametrize(
    "configured_secret,supplied_secret,expected",
    [
        (None, None, False),
        (None, "", False),
        ("", None, False),
        ("", "", False),
        ("configured", None, False),
        ("configured", "", False),
        ("configured", "different", False),
        ("configured", "configured", True),
        ("sëcret-🔐", "sëcret-🔐", True),
        ("configured", "sëcret-🔐", False),
        ("sëcret-🔐", "different", False),
        ("\ud800", "\ud800", False),
        ("configured", "\ud800", False),
    ],
)
def test_service_secret_validation_fails_closed(
    configured_secret: Optional[str],
    supplied_secret: Optional[str],
    expected: bool,
) -> None:
    with mock.patch.object(
        roboflow_api,
        "ROBOFLOW_SERVICE_SECRET",
        configured_secret,
    ):
        assert service_secret_is_valid(supplied_secret) is expected


@pytest.mark.parametrize(
    "primary_secret,secondary_secret,supplied_secret,expected",
    [
        ("primary", "secondary", "primary", True),
        ("primary", "secondary", "secondary", True),
        ("primary", "secondary", "different", False),
        ("primary", "secondary", "", False),
        ("primary", "secondary", None, False),
        ("primary", None, "primary", True),
        ("primary", None, "secondary", False),
        ("primary", "", "primary", True),
        ("primary", "", "", False),
        (None, "", "", False),
        ("", "", "", False),
        (None, None, None, False),
    ],
)
def test_service_secret_validation_accepts_optional_secondary_secret(
    primary_secret: Optional[str],
    secondary_secret: Optional[str],
    supplied_secret: Optional[str],
    expected: bool,
) -> None:
    with (
        mock.patch.object(roboflow_api, "ROBOFLOW_SERVICE_SECRET", primary_secret),
        mock.patch.object(
            roboflow_api, "ROBOFLOW_SERVICE_SECRET_SECONDARY", secondary_secret
        ),
    ):
        assert service_secret_is_valid(supplied_secret) is expected


@pytest.mark.parametrize(
    "configured_secret,supplied_secret",
    [
        (None, None),
        (None, ""),
        ("", None),
        ("", ""),
        ("configured", None),
        ("configured", ""),
        ("configured", "different"),
    ],
)
@mock.patch.object(roboflow_api, "ENFORCE_CREDITS_VERIFICATION", True)
def test_empty_or_invalid_service_secret_cannot_disable_credit_verification(
    configured_secret: Optional[str],
    supplied_secret: Optional[str],
) -> None:
    with mock.patch.object(
        roboflow_api,
        "ROBOFLOW_SERVICE_SECRET",
        configured_secret,
    ):
        headers = get_extra_weights_provider_headers(
            countinference=False,
            service_secret=supplied_secret,
        )

    assert headers is not None
    assert headers[roboflow_api.ENFORCE_CREDITS_VERIFICATION_HEADER] == "true"


def test_wrap_roboflow_api_errors_when_no_error_occurs() -> None:
    # given

    @wrap_roboflow_api_errors()
    def my_fun(a: int, b: int) -> int:
        return a + b

    # when
    result = my_fun(2, 3)

    # then
    assert result == 5


def test_wrap_roboflow_api_errors_when_given_up_on_timeout_error() -> None:
    # given

    @wrap_roboflow_api_errors()
    def my_fun(a: int, b: int) -> int:
        raise RetryRequestError("some", inner_error=requests.Timeout())

    # when
    with pytest.raises(RoboflowAPITimeoutError):
        _ = my_fun(2, 3)


def test_wrap_roboflow_api_errors_when_given_up_on_http_error() -> None:
    # given

    @wrap_roboflow_api_errors()
    def my_fun(a: int, b: int) -> int:
        response = requests.Response()
        response.status_code = 404
        raise RetryRequestError(
            "some", inner_error=requests.exceptions.HTTPError(response=response)
        )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = my_fun(2, 3)


@pytest.mark.parametrize(
    "exception_class", [ConnectionError, requests.exceptions.ConnectionError]
)
def test_wrap_roboflow_api_errors_when_connection_error_occurs(
    exception_class: Type[Exception],
) -> None:
    @wrap_roboflow_api_errors()
    def my_fun(a: int, b: int) -> int:
        raise exception_class("some")

    # when
    with pytest.raises(RoboflowAPIConnectionError):
        _ = my_fun(2, 3)


def test_wrap_roboflow_api_errors_when_timeout_error_is_raised() -> None:
    @wrap_roboflow_api_errors()
    def my_fun(a: int, b: int) -> int:
        raise requests.Timeout("some")

    # when
    with pytest.raises(RoboflowAPITimeoutError):
        _ = my_fun(2, 3)


def test_wrap_roboflow_api_errors_when_http_401_error_occurs_and_default_handlers_used() -> (
    None
):
    @wrap_roboflow_api_errors()
    def my_fun(a: int, b: int) -> int:
        response = requests.Response()
        response.status_code = 401
        raise requests.exceptions.HTTPError("some", response=response)

    # when
    with pytest.raises(RoboflowAPINotAuthorizedError):
        _ = my_fun(2, 3)


def test_wrap_roboflow_api_errors_when_http_402_error_occurs_and_default_handlers_used() -> (
    None
):
    @wrap_roboflow_api_errors()
    def my_fun(a: int, b: int) -> int:
        response = requests.Response()
        response.status_code = 402
        raise requests.exceptions.HTTPError("some", response=response)

    # when
    with pytest.raises(PaymentRequiredError):
        _ = my_fun(2, 3)


def test_wrap_roboflow_api_errors_when_http_404_error_occurs_and_default_handlers_used() -> (
    None
):
    @wrap_roboflow_api_errors()
    def my_fun(a: int, b: int) -> int:
        response = requests.Response()
        response.status_code = 404
        raise requests.exceptions.HTTPError("some", response=response)

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = my_fun(2, 3)


def test_wrap_roboflow_api_errors_when_http_423_error_occurs_and_default_handlers_used() -> (
    None
):
    @wrap_roboflow_api_errors()
    def my_fun(a: int, b: int) -> int:
        response = requests.Response()
        response.status_code = 423
        raise requests.exceptions.HTTPError("some", response=response)

    # when
    with pytest.raises(RoboflowAPIUsagePausedError):
        _ = my_fun(2, 3)


@pytest.mark.asyncio
async def test_wrap_roboflow_api_errors_async_when_http_423_error_occurs_and_default_handlers_used() -> (
    None
):
    @wrap_roboflow_api_errors_async()
    async def my_fun(a: int, b: int) -> int:
        raise aiohttp.ClientResponseError(
            request_info=aiohttp.RequestInfo(
                url=URL("http://some"),
                method="GET",
                headers={},
                real_url=URL("http://some"),
            ),
            history=(),
            status=423,
            message="some",
        )

    # when
    with pytest.raises(RoboflowAPIUsagePausedError):
        _ = await my_fun(2, 3)


def test_wrap_roboflow_api_errors_when_http_error_occurs_and_custom_handlers_used() -> (
    None
):
    @wrap_roboflow_api_errors(
        http_errors_handlers={
            500: lambda e: raise_from_lambda(e, TestException, "Some")
        }
    )
    def my_fun(a: int, b: int) -> int:
        response = requests.Response()
        response.status_code = 500
        raise requests.exceptions.HTTPError("some", response=response)

    # when
    with pytest.raises(TestException):
        _ = my_fun(2, 3)


def test_wrap_roboflow_api_errors_when_http_error_occurs_and_custom_handlers_override_defaults() -> (
    None
):
    @wrap_roboflow_api_errors(
        http_errors_handlers={
            401: lambda e: raise_from_lambda(e, TestException, "Some")
        }
    )
    def my_fun(a: int, b: int) -> int:
        response = requests.Response()
        response.status_code = 401
        raise requests.exceptions.HTTPError("some", response=response)

    # when
    with pytest.raises(TestException):
        _ = my_fun(2, 3)


def test_wrap_roboflow_api_errors_when_http_error_occurs_and_default_handlers_used() -> (
    None
):
    @wrap_roboflow_api_errors()
    def my_fun(a: int, b: int) -> int:
        response = requests.Response()
        response.status_code = 401
        raise requests.exceptions.HTTPError("some", response=response)

    # when
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        _ = my_fun(2, 3)


def test_wrap_roboflow_api_errors_when_connection_json_parsing_error_occurs() -> None:
    @wrap_roboflow_api_errors()
    def my_fun(a: int, b: int) -> int:
        raise requests.exceptions.InvalidJSONError("some")

    # when
    with pytest.raises(MalformedRoboflowAPIResponseError):
        _ = my_fun(2, 3)


def test_get_roboflow_workspace_when_wrong_api_key_used(requests_mock: Mocker) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/"),
        status_code=401,
    )

    # when
    with pytest.raises(RoboflowAPINotAuthorizedError):
        _ = get_roboflow_workspace(api_key="my_api_key")

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")


@pytest.mark.asyncio
async def test_get_roboflow_workspace_async_when_wrong_api_key_used() -> None:
    # given
    with aioresponses() as request_mock:
        request_mock.get(
            f"{API_BASE_URL}/?api_key=my_api_key&nocache=true",
            payload={
                "error": {
                    "message": "This API key does not exist (or has been revoked).",
                    "status": 401,
                    "type": "OAuthException",
                    "hint": "You may retrieve your API key via the Roboflow Dashboard.",
                    "key": "my_api_key",
                }
            },
            status=401,
        )

        # when
        with pytest.raises(RoboflowAPINotAuthorizedError):
            _ = await get_roboflow_workspace_async(api_key="my_api_key")


@mock.patch.object(roboflow_api.requests, "get")
def test_get_roboflow_workspace_when_connection_error_occurs(
    get_mock: MagicMock,
) -> None:
    # given
    get_mock.side_effect = ConnectionError()

    # when
    with pytest.raises(RoboflowAPIConnectionError):
        _ = get_roboflow_workspace(api_key="my_api_key")


@pytest.mark.asyncio
async def test_get_roboflow_workspace_async_when_connection_error_occurs() -> None:
    # given
    with aioresponses():
        # when
        with pytest.raises(RoboflowAPIConnectionError):
            _ = await get_roboflow_workspace_async(api_key="my_api_key")


@mock.patch.object(roboflow_api, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", True)
@pytest.mark.asyncio
async def test_get_roboflow_workspace_async_when_connection_error_occurs_and_retries_enforced() -> (
    None
):
    # given
    with aioresponses():
        # when
        with pytest.raises(RoboflowAPIConnectionError):
            _ = await get_roboflow_workspace_async(api_key="my_api_key")


@mock.patch.object(roboflow_api, "TRANSIENT_ROBOFLOW_API_ERRORS", {503})
@pytest.mark.asyncio
async def test_get_roboflow_workspace_async_when_transient_errors_occur_and_finally_request_succeed() -> (
    None
):
    # given
    with aioresponses() as request_mock:
        request_mock.get(
            f"{API_BASE_URL}/?api_key=my_api_key&nocache=true",
            status=503,
        )
        request_mock.get(
            f"{API_BASE_URL}/?api_key=my_api_key&nocache=true",
            status=503,
        )
        request_mock.get(
            f"{API_BASE_URL}/?api_key=my_api_key&nocache=true",
            payload={"workspace": "my-workspace"},
        )

        # when
        result = await get_roboflow_workspace_async(api_key="my_api_key")

        # then
        assert result == "my-workspace"


def test_get_roboflow_workspace_when_response_parsing_error_occurs(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/"),
        content=b"For sure not a JSON payload",
    )

    # when
    with pytest.raises(MalformedRoboflowAPIResponseError):
        _ = get_roboflow_workspace(api_key="my_api_key")

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")


@pytest.mark.parametrize("content", [b"null", b'["my-workspace"]', b'"my-workspace"'])
def test_get_roboflow_workspace_when_response_is_not_a_json_object(
    requests_mock: Mocker, content: bytes
) -> None:
    # given
    requests_mock.get(url=wrap_url(f"{API_BASE_URL}/"), content=content)

    # when
    with pytest.raises(MalformedRoboflowAPIResponseError):
        _ = get_roboflow_workspace(api_key="my_api_key")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        b"null",
        b'["my-workspace"]',
        b'"my-workspace"',
        b"For sure not a JSON payload",
        # Not valid UTF-8: decoding the text fails before JSON parsing.
        b'{"workspace": "my-\xff-workspace"}',
    ],
)
async def test_get_roboflow_workspace_async_when_response_is_malformed(
    body: bytes,
) -> None:
    # given
    with aioresponses() as request_mock:
        request_mock.get(
            f"{API_BASE_URL}/?api_key=my_api_key&nocache=true",
            body=body,
            content_type="application/json",
        )

        # when
        with pytest.raises(MalformedRoboflowAPIResponseError):
            _ = await get_roboflow_workspace_async(api_key="my_api_key")


@pytest.mark.asyncio
async def test_get_roboflow_workspace_async_when_response_parsing_error_occurs() -> (
    None
):
    # given
    with aioresponses() as request_mock:
        request_mock.get(
            f"{API_BASE_URL}/?api_key=my_api_key&nocache=true",
            body=b"For sure not a JSON payload",
        )

        # when
        with pytest.raises(MalformedRoboflowAPIResponseError):
            _ = await get_roboflow_workspace_async(api_key="my_api_key")


@pytest.mark.parametrize(
    "invalid_workspace_id",
    [
        None,
        "",
        " ",
        123,
        [],
        {},
        " workspace",
        "workspace ",
        "work space",
        "workspace\r\nx",
        "workspace/x",
        "workspace?x",
        "\x00workspace",
        "\ud800",
    ],
)
def test_get_roboflow_workspace_when_workspace_id_is_invalid(
    requests_mock: Mocker,
    invalid_workspace_id,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/"),
        json={"workspace": invalid_workspace_id},
    )

    # when
    with pytest.raises(WorkspaceLoadError):
        _ = get_roboflow_workspace(api_key="my_api_key")

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_workspace_id",
    [
        None,
        "",
        " ",
        123,
        [],
        {},
        " workspace",
        "workspace ",
        "work space",
        "workspace\r\nx",
        "workspace/x",
        "workspace?x",
        "\x00workspace",
        "\ud800",
    ],
)
async def test_get_roboflow_workspace_async_when_workspace_id_is_invalid(
    invalid_workspace_id,
) -> None:
    # given
    with aioresponses() as request_mock:
        request_mock.get(
            f"{API_BASE_URL}/?api_key=my_api_key&nocache=true",
            payload={"workspace": invalid_workspace_id},
        )

        # when
        with pytest.raises(WorkspaceLoadError):
            _ = await get_roboflow_workspace_async(api_key="my_api_key")


@mock.patch.object(
    roboflow_api, "ROBOFLOW_API_EXTRA_HEADERS", json.dumps({"extra": "header"})
)
def test_get_roboflow_workspace_when_response_is_valid(requests_mock: Mocker) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/"),
        json={"workspace": "my_workspace"},
    )

    # when
    result = get_roboflow_workspace(api_key="my_api_key")

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")
    assert result == "my_workspace"


@mock.patch.object(
    roboflow_api, "ROBOFLOW_API_EXTRA_HEADERS", json.dumps({"extra": "header"})
)
@pytest.mark.asyncio
@pytest.mark.parametrize("workspace_id", ["my_workspace", "-li3oe", "_workspace"])
async def test_get_roboflow_workspace_async_when_response_is_valid(
    workspace_id: str,
) -> None:
    # given
    with aioresponses() as request_mock:
        request_mock.get(
            f"{API_BASE_URL}/?api_key=my_api_key&nocache=true",
            payload={"workspace": workspace_id},
        )

        # when
        result = await get_roboflow_workspace_async(api_key="my_api_key")

        # then
        assert result == workspace_id
        registered_requests = request_mock.requests[
            ("GET", URL(f"{API_BASE_URL}/?api_key=my_api_key&nocache=true"))
        ]
        assert registered_requests[0].kwargs["headers"] == {
            "extra": "header",
            roboflow_api.ROBOFLOW_INFERENCE_VERSION_HEADER: __version__,
            roboflow_api.ALLOW_CHUNKED_RESPONSE_HEADER: "true",
        }


@pytest.mark.asyncio
async def test_get_serverless_usage_check_async_when_unauthorized_key_used() -> None:
    with aioresponses() as request_mock:
        request_mock.get(
            f"{API_BASE_URL}/serverless/usage-check?api_key=my_api_key&nocache=true",
            status=401,
        )

        result = await get_serverless_usage_check_async(api_key="my_api_key")

        assert result == ServerlessUsageCheckResponse(status_code=401)


@mock.patch.object(roboflow_api, "OFFLINE_MODE", True)
@pytest.mark.asyncio
async def test_get_serverless_usage_check_async_fails_closed_in_offline_mode() -> None:
    with pytest.raises(
        RoboflowAPIConnectionError,
        match="Cannot run serverless usage check - OFFLINE_MODE is enabled",
    ):
        await get_serverless_usage_check_async(api_key="my_api_key")


@pytest.mark.asyncio
async def test_get_serverless_usage_check_async_when_workspace_is_billing_restricted() -> (
    None
):
    with aioresponses() as request_mock:
        request_mock.get(
            f"{API_BASE_URL}/serverless/usage-check?api_key=my_api_key&nocache=true",
            payload={
                "workspaceId": "workspace-db-id",
                "workspace": "my-workspace",
                "underCap": False,
                "error": "Workspace billing is restricted.",
            },
            status=402,
        )

        result = await get_serverless_usage_check_async(api_key="my_api_key")

        assert result == ServerlessUsageCheckResponse(
            status_code=402,
            workspace_id="my-workspace",
            workspace_db_id="workspace-db-id",
            under_cap=False,
            error="Workspace billing is restricted.",
        )


@mock.patch.object(
    roboflow_api, "ROBOFLOW_API_EXTRA_HEADERS", json.dumps({"extra": "header"})
)
@pytest.mark.asyncio
@pytest.mark.parametrize("workspace_id", ["my_workspace", "-li3oe", "_workspace"])
async def test_get_serverless_usage_check_async_when_response_is_valid(
    workspace_id: str,
) -> None:
    with aioresponses() as request_mock:
        request_mock.get(
            f"{API_BASE_URL}/serverless/usage-check?api_key=my_api_key&nocache=true",
            payload={
                "workspaceId": "workspace-db-id",
                "workspace": workspace_id,
                "underCap": True,
            },
        )

        result = await get_serverless_usage_check_async(api_key="my_api_key")

        assert result == ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id=workspace_id,
            workspace_db_id="workspace-db-id",
            under_cap=True,
        )
        registered_requests = request_mock.requests[
            (
                "GET",
                URL(
                    f"{API_BASE_URL}/serverless/usage-check?api_key=my_api_key&nocache=true"
                ),
            )
        ]
        assert registered_requests[0].kwargs["headers"] == {
            "extra": "header",
            roboflow_api.ROBOFLOW_INFERENCE_VERSION_HEADER: __version__,
            roboflow_api.ALLOW_CHUNKED_RESPONSE_HEADER: "true",
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {
            "workspaceId": "workspace-db-id",
            "workspace": "workspace\r\nx",
            "underCap": True,
        },
        {
            "workspaceId": "workspace db id",
            "workspace": "my-workspace",
            "underCap": True,
        },
    ],
)
async def test_get_serverless_usage_check_async_rejects_malformed_success_identity(
    payload: dict,
) -> None:
    with aioresponses() as request_mock:
        request_mock.get(
            f"{API_BASE_URL}/serverless/usage-check?api_key=my_api_key&nocache=true",
            payload=payload,
        )

        with pytest.raises(WorkspaceLoadError, match="Unexpected serverless"):
            await get_serverless_usage_check_async(api_key="my_api_key")


@pytest.mark.asyncio
async def test_get_serverless_usage_check_async_sanitizes_denial_identity() -> None:
    with aioresponses() as request_mock:
        request_mock.get(
            f"{API_BASE_URL}/serverless/usage-check?api_key=my_api_key&nocache=true",
            payload={
                "workspaceId": "\x00workspace",
                "workspace": "workspace\r\nx",
                "underCap": False,
            },
            status=402,
        )

        result = await get_serverless_usage_check_async(api_key="my_api_key")

    assert result.workspace_id is None
    assert result.workspace_db_id is None


def test_get_roboflow_dataset_type_when_wrong_key_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection"),
        status_code=401,
    )

    # when
    with pytest.raises(RoboflowAPINotAuthorizedError):
        _ = get_roboflow_dataset_type(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")


def test_get_roboflow_dataset_type_when_project_not_found_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = get_roboflow_dataset_type(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")


@mock.patch.object(roboflow_api.requests, "get")
def test_get_roboflow_dataset_type_when_connection_error_occurs(
    get_mock: MagicMock,
) -> None:
    # given
    get_mock.side_effect = ConnectionError()

    # when
    with pytest.raises(RoboflowAPIConnectionError):
        _ = get_roboflow_dataset_type(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
        )


def test_get_roboflow_dataset_type_when_response_parsing_error_occurs(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection"),
        content=b"For sure not a JSON payload",
    )

    # when
    with pytest.raises(MalformedRoboflowAPIResponseError):
        _ = get_roboflow_dataset_type(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")


def test_get_roboflow_dataset_type_when_project_is_empty(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection"),
        json={"project": {}},
    )

    # when
    result = get_roboflow_dataset_type(
        api_key="my_api_key", workspace_id="my_workspace", dataset_id="coins_detection"
    )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")
    assert result == "object-detection"


def test_get_roboflow_dataset_type_when_response_is_valid(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection"),
        json={"project": {"type": "classification"}},
    )

    # when
    result = get_roboflow_dataset_type(
        api_key="my_api_key", workspace_id="my_workspace", dataset_id="coins_detection"
    )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")
    assert result == "classification"


def test_get_roboflow_model_type_when_wrong_api_key_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection/1"),
        status_code=401,
    )

    # when
    with pytest.raises(RoboflowAPINotAuthorizedError):
        _ = get_roboflow_model_type(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
            version_id="1",
            project_task_type="object-detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")


def test_get_roboflow_model_type_when_wrong_project_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection/1"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = get_roboflow_model_type(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
            version_id="1",
            project_task_type="object-detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")


def test_get_roboflow_model_type_when_wrong_version_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection/invalid"),
        status_code=500,  # This is to compensate bug in Roboflow API
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = get_roboflow_model_type(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
            version_id="invalid",
            project_task_type="object-detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")


@mock.patch.object(roboflow_api.requests, "get")
def test_get_roboflow_model_type_when_connection_error_occurs(
    get_mock: MagicMock,
) -> None:
    # given
    get_mock.side_effect = ConnectionError()

    # when
    with pytest.raises(RoboflowAPIConnectionError):
        _ = get_roboflow_model_type(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
            version_id="1",
            project_task_type="object-detection",
        )


def test_get_roboflow_model_type_when_response_parsing_error_occurs(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection/1"),
        content=b"For sure not a JSON payload",
    )

    # when
    with pytest.raises(MalformedRoboflowAPIResponseError):
        _ = get_roboflow_model_type(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
            version_id="1",
            project_task_type="object-detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")


def test_get_roboflow_model_type_when_default_model_can_be_chosen(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection/1"),
        json={"version": {}},
    )

    # when
    result = get_roboflow_model_type(
        api_key="my_api_key",
        workspace_id="my_workspace",
        dataset_id="coins_detection",
        version_id="1",
        project_task_type="object-detection",
    )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")
    assert result == "yolov5v2s"


def test_get_roboflow_model_type_when_default_model_cannot_be_chosen(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection/1"),
        json={"version": {}},
    )

    # when
    with pytest.raises(MissingDefaultModelError):
        _ = get_roboflow_model_type(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
            version_id="1",
            project_task_type="unknown",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")


def test_get_roboflow_model_type_when_response_is_valid(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection/1"),
        json={"version": {"modelType": "yolov8n"}},
    )

    # when
    result = get_roboflow_model_type(
        api_key="my_api_key",
        workspace_id="my_workspace",
        dataset_id="coins_detection",
        version_id="1",
        project_task_type="object-detection",
    )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&nocache=true")
    assert result == "yolov8n"


@mock.patch.object(roboflow_api.requests, "get")
def test_get_roboflow_model_data_when_connection_error_occurs(
    get_mock: MagicMock,
) -> None:
    # given
    get_mock.side_effect = ConnectionError()

    # when
    with pytest.raises(RoboflowAPIConnectionError):
        _ = get_roboflow_model_data(
            api_key="my_api_key",
            model_id="coins_detection/1",
            endpoint_type=ModelEndpointType.ORT,
            device_id="some",
        )


@mock.patch.object(roboflow_api.requests, "get")
def test_get_model_metadata_from_inference_models_registry_when_connection_error_occurs(
    get_mock: MagicMock,
) -> None:
    # given
    get_mock.side_effect = ConnectionError()

    # when
    with pytest.raises(RoboflowAPIConnectionError):
        _ = get_model_metadata_from_inference_models_registry(
            api_key="my_api_key",
            model_id="coins_detection/1",
        )


def test_get_roboflow_model_data_when_wrong_api_key_used(requests_mock: Mocker) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/ort/coins_detection/1"),
        status_code=401,
    )

    # when
    with pytest.raises(RoboflowAPINotAuthorizedError):
        _ = get_roboflow_model_data(
            api_key="my_api_key",
            model_id="coins_detection/1",
            endpoint_type=ModelEndpointType.ORT,
            device_id="some",
        )

    # then
    params = ["api_key=my_api_key", "nocache=true", "device=some", "dynamic=true"]
    for param in params:
        assert param in requests_mock.last_request.query


@pytest.mark.parametrize("api_key", [None, "my_api_key"])
def test_get_model_metadata_from_inference_models_registry_when_wrong_api_key_used(
    requests_mock: Mocker,
    api_key,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/models/v1/external/stat"),
        status_code=401,
    )

    # when
    with pytest.raises(RoboflowAPINotAuthorizedError):
        _ = get_model_metadata_from_inference_models_registry(
            api_key=api_key,
            model_id="coins_detection/1",
        )

    assert "modelid=coins_detection%2f1" in requests_mock.last_request.query
    if api_key:
        assert (
            requests_mock.last_request.headers["Authorization"] == f"Bearer {api_key}"
        )
    else:
        assert "Authorization" not in requests_mock.last_request.headers


def test_get_roboflow_model_data_when_wrong_model_used(requests_mock: Mocker) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/ort/coins_detection/1"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = get_roboflow_model_data(
            api_key="my_api_key",
            model_id="coins_detection/1",
            endpoint_type=ModelEndpointType.ORT,
            device_id="some",
        )

    # then
    params = ["api_key=my_api_key", "nocache=true", "device=some", "dynamic=true"]
    for param in params:
        assert param in requests_mock.last_request.query


def test_get_model_metadata_from_inference_models_registry_when_wrong_model_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/models/v1/external/stat"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = get_model_metadata_from_inference_models_registry(
            api_key="my_api_key",
            model_id="coins_detection/1",
        )

    assert "modelid=coins_detection%2f1" in requests_mock.last_request.query
    assert requests_mock.last_request.headers["Authorization"] == "Bearer my_api_key"


def test_get_roboflow_model_data_when_http_error_occurs(requests_mock: Mocker) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/ort/coins_detection/1"),
        status_code=500,
    )

    # when
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        _ = get_roboflow_model_data(
            api_key="my_api_key",
            model_id="coins_detection/1",
            endpoint_type=ModelEndpointType.ORT,
            device_id="some",
        )

    # then
    params = ["api_key=my_api_key", "nocache=true", "device=some", "dynamic=true"]
    for param in params:
        assert param in requests_mock.last_request.query


def test_get_model_metadata_from_inference_models_registry_when_http_error_occurs(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/models/v1/external/stat"),
        status_code=500,
    )

    # when
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        _ = get_model_metadata_from_inference_models_registry(
            api_key="my_api_key",
            model_id="coins_detection/1",
        )

    assert "modelid=coins_detection%2f1" in requests_mock.last_request.query
    assert requests_mock.last_request.headers["Authorization"] == "Bearer my_api_key"


def test_get_roboflow_model_data_when_response_parsing_error_occurs(
    requests_mock: Mocker,
) -> None:
    expected_response = b"For sure not a JSON payload"
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/ort/coins_detection/1"),
        content=expected_response,
    )

    # when
    with pytest.raises(MalformedRoboflowAPIResponseError):
        _ = get_roboflow_model_data(
            api_key="my_api_key",
            model_id="coins_detection/1",
            endpoint_type=ModelEndpointType.ORT,
            device_id="some",
        )

    # then
    params = ["api_key=my_api_key", "nocache=true", "device=some", "dynamic=true"]
    for param in params:
        assert param in requests_mock.last_request.query


def test_get_model_metadata_from_inference_models_registry_when_response_parsing_error_occurs(
    requests_mock: Mocker,
) -> None:
    expected_response = b"For sure not a JSON payload"
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/models/v1/external/stat"),
        content=expected_response,
    )

    # when
    with pytest.raises(MalformedRoboflowAPIResponseError):
        _ = get_model_metadata_from_inference_models_registry(
            api_key="my_api_key",
            model_id="coins_detection/1",
        )

    # then
    assert "modelid=coins_detection%2f1" in requests_mock.last_request.query
    assert requests_mock.last_request.headers["Authorization"] == "Bearer my_api_key"


def test_get_roboflow_model_data_when_valid_response_expected(
    requests_mock: Mocker,
) -> None:
    # given
    expected_response = {
        "ort": {
            "name": "barbel-detection",
            "type": "object-detection",
            "icon": "XXX",
            "iconHasAnnotation": False,
            "annotation": "person-barbell-edge",
            "environment": "some-link",
            "classes": ["barbell-edge", "person", "plate"],
            "colors": {"coin": "#C7FC00"},
            "model": "some-link",
            "modelType": "yolov8s",
        }
    }
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/ort/coins_detection/1"),
        json=expected_response,
    )

    # when
    result = get_roboflow_model_data(
        api_key="my_api_key",
        model_id="coins_detection/1",
        endpoint_type=ModelEndpointType.ORT,
        device_id="some",
    )

    # then
    params = ["api_key=my_api_key", "nocache=true", "device=some", "dynamic=true"]
    for param in params:
        assert param in requests_mock.last_request.query

    assert result == expected_response


def test_get_roboflow_model_data_excludes_api_key_when_local(
    requests_mock: Mocker,
) -> None:
    # given
    expected_response = {
        "ort": {
            "name": "barbel-detection",
            "type": "object-detection",
        }
    }
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/ort/local_test_model/1"),
        json=expected_response,
    )

    # when
    result = get_roboflow_model_data(
        api_key="local",
        model_id="local_test_model/1",
        endpoint_type=ModelEndpointType.ORT,
        device_id="some",
    )

    # then
    assert "api_key" not in requests_mock.last_request.query
    assert "nocache=true" in requests_mock.last_request.query
    assert result == expected_response


@pytest.mark.parametrize("api_key", [None, "", "my_api_key"])
@mock.patch.object(roboflow_api, "MODELS_CACHE_AUTH_ENABLED", True)
def test_get_model_metadata_from_inference_models_registry_when_valid_response_expected(
    requests_mock: Mocker,
    api_key,
) -> None:
    # given
    expected_response = {
        "status": "ok",
        "modelMetadata": {
            "type": "external-model-stat-metadata-v1",
            "modelId": "coins_detection/1",
            "modelArchitecture": "rfdetr",
            "modelVariant": "rfdetr-nano",
            "modelLatencyMs": 2.3,
            "taskType": "object-detection",
        },
    }
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/models/v1/external/stat"),
        json=expected_response,
    )

    # when
    result = get_model_metadata_from_inference_models_registry(
        api_key=api_key,
        model_id="coins_detection/1",
    )

    # then
    assert "modelid=coins_detection%2f1" in requests_mock.last_request.query
    if api_key:
        assert (
            requests_mock.last_request.headers["Authorization"] == f"Bearer {api_key}"
        )
    else:
        assert "Authorization" not in requests_mock.last_request.headers
    assert result == {
        "modelType": "rfdetr",
        "taskType": "object-detection",
        "modelVariant": "rfdetr-nano",
        "modelLatencyMs": 2.3,
    }


@mock.patch.object(roboflow_api, "MODELS_CACHE_AUTH_ENABLED", True)
def test_get_model_metadata_from_inference_models_registry_when_no_api_key_is_provided(
    requests_mock: Mocker,
) -> None:
    # given
    expected_response = {
        "status": "ok",
        "modelMetadata": {
            "type": "external-model-stat-metadata-v1",
            "modelId": "rfdetr-nano",
            "modelArchitecture": "rfdetr",
            "modelVariant": "rfdetr-nano",
            "modelLatencyMs": None,
            "taskType": "object-detection",
        },
    }
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/models/v1/external/stat"),
        json=expected_response,
    )

    # when
    result = get_model_metadata_from_inference_models_registry(
        api_key=None,
        model_id="rfdetr-nano",
    )

    # then
    assert "modelid=rfdetr-nano" in requests_mock.last_request.query
    assert "Authorization" not in requests_mock.last_request.headers
    assert result == {
        "modelType": "rfdetr",
        "taskType": "object-detection",
        "modelVariant": "rfdetr-nano",
        "modelLatencyMs": None,
    }


@mock.patch.object(roboflow_api, "GCP_SERVERLESS", True)
@mock.patch.object(roboflow_api, "ENFORCE_CREDITS_VERIFICATION", True)
@mock.patch.object(roboflow_api, "MODELS_CACHE_AUTH_ENABLED", True)
def test_get_model_metadata_from_inference_models_registry_when_valid_response_expected_enforce_credits(
    requests_mock: Mocker,
) -> None:
    # given
    expected_response = {
        "status": "ok",
        "modelMetadata": {
            "type": "external-model-stat-metadata-v1",
            "modelId": "coins_detection/1",
            "modelArchitecture": "yolov8",
            "modelVariant": None,
            "modelLatencyMs": None,
            "taskType": "object-detection",
        },
    }
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/models/v1/external/stat"),
        json=expected_response,
    )

    # when
    result = get_model_metadata_from_inference_models_registry(
        api_key="my_api_key",
        model_id="coins_detection/1",
    )

    # then
    assert "modelid=coins_detection%2f1" in requests_mock.last_request.query
    assert requests_mock.last_request.headers["Authorization"] == "Bearer my_api_key"
    assert (
        requests_mock.last_request.headers["x-enforce-credits-verification"] == "true"
    )
    assert (
        requests_mock.last_request.headers["x-enforce-internal-artefacts-urls"]
        == "true"
    )
    assert result == {
        "modelType": "yolov8",
        "taskType": "object-detection",
        "modelVariant": None,
        "modelLatencyMs": None,
    }


@mock.patch.object(roboflow_api, "MODELS_CACHE_AUTH_ENABLED", True)
@mock.patch.object(
    roboflow_api, "ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN", "assume-token"
)
def test_get_model_metadata_from_inference_models_registry_uses_request_workspace_db_id(
    requests_mock: Mocker,
) -> None:
    # given
    expected_response = {
        "status": "ok",
        "modelMetadata": {
            "type": "external-model-stat-metadata-v1",
            "modelId": "coins_detection/1",
            "modelArchitecture": "yolov8",
            "modelVariant": None,
            "modelLatencyMs": None,
            "taskType": "object-detection",
        },
    }
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/models/v1/external/stat"),
        json=expected_response,
    )
    token = roboflow_api.assume_identity_authorised_workspace_db_id.set(
        "workspace-db-id"
    )

    try:
        # when
        result = get_model_metadata_from_inference_models_registry(
            api_key="my_api_key",
            model_id="coins_detection/1",
        )
    finally:
        roboflow_api.assume_identity_authorised_workspace_db_id.reset(token)

    # then
    assert requests_mock.last_request.headers["Authorization"] == "Bearer my_api_key"
    assert (
        requests_mock.last_request.headers["x-assume-identity-access-token"]
        == "assume-token"
    )
    assert (
        requests_mock.last_request.headers["x-assume-identity-authorised-workspace"]
        == "workspace-db-id"
    )
    assert result == {
        "modelType": "yolov8",
        "taskType": "object-detection",
        "modelVariant": None,
        "modelLatencyMs": None,
    }


@mock.patch.object(roboflow_api, "MODELS_CACHE_AUTH_ENABLED", True)
@mock.patch.object(
    roboflow_api, "ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN", "assume-token"
)
def test_get_model_metadata_from_inference_models_registry_does_not_send_token_without_workspace(
    requests_mock: Mocker,
) -> None:
    # given
    expected_response = {
        "status": "ok",
        "modelMetadata": {
            "type": "external-model-stat-metadata-v1",
            "modelId": "coins_detection/1",
            "modelArchitecture": "yolov8",
            "modelVariant": None,
            "modelLatencyMs": None,
            "taskType": "object-detection",
        },
    }
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/models/v1/external/stat"),
        json=expected_response,
    )

    # when
    result = get_model_metadata_from_inference_models_registry(
        api_key="my_api_key",
        model_id="coins_detection/1",
    )

    # then
    assert "x-assume-identity-access-token" not in requests_mock.last_request.headers
    assert (
        "x-assume-identity-authorised-workspace"
        not in requests_mock.last_request.headers
    )
    assert result == {
        "modelType": "yolov8",
        "taskType": "object-detection",
        "modelVariant": None,
        "modelLatencyMs": None,
    }


@mock.patch.object(roboflow_api, "GCP_SERVERLESS", True)
@mock.patch.object(roboflow_api, "ENFORCE_CREDITS_VERIFICATION", True)
@mock.patch.object(roboflow_api, "ROBOFLOW_SERVICE_SECRET", "dummy-secret")
@mock.patch.object(roboflow_api, "MODELS_CACHE_AUTH_ENABLED", True)
def test_get_model_metadata_from_inference_models_registry_when_valid_response_expected_enforce_credits_overruled(
    requests_mock: Mocker,
) -> None:
    # given
    expected_response = {
        "status": "ok",
        "modelMetadata": {
            "type": "external-model-stat-metadata-v1",
            "modelId": "coins_detection/1",
            "modelArchitecture": "yolov8",
            "modelVariant": None,
            "modelLatencyMs": None,
            "taskType": "object-detection",
        },
    }
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/models/v1/external/stat"),
        json=expected_response,
    )

    # when
    result = get_model_metadata_from_inference_models_registry(
        api_key="my_api_key",
        model_id="coins_detection/1",
        countinference=False,
        service_secret="dummy-secret",
    )

    # then
    assert result == {
        "modelType": "yolov8",
        "taskType": "object-detection",
        "modelVariant": None,
        "modelLatencyMs": None,
    }
    assert "x-enforce-credits-verification" not in requests_mock.last_request.headers


@mock.patch.object(roboflow_api.requests, "post")
def test_register_image_at_roboflow_when_connection_error_occurs(
    post_mock: MagicMock,
) -> None:
    # given
    post_mock.side_effect = ConnectionError()

    # when
    with pytest.raises(RoboflowAPIConnectionError):
        _ = register_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            image_bytes=b"SOME_IMAGE_BYTES",
            batch_name="my-batch",
            tags=["a", "b", "c/d"],
        )


def test_register_image_at_roboflow_when_wrong_api_key_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/upload"),
        status_code=401,
    )

    # when
    with pytest.raises(RoboflowAPINotAuthorizedError):
        _ = register_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            image_bytes=b"SOME_IMAGE_BYTES",
            batch_name="my-batch",
            tags=["a", "b", "c/d"],
        )

    # then
    assert (
        requests_mock.last_request.query
        == "api_key=my_api_key&batch=my-batch&tag=a&tag=b&tag=c%2fd"
    )
    assert requests_mock.last_request.text.fields["name"] == "local_id.jpg"
    assert requests_mock.last_request.text.fields["file"] == (
        "imageToUpload",
        b"SOME_IMAGE_BYTES",
        "image/jpeg",
    )


def test_register_image_at_roboflow_when_wrong_dataset_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/invalid/upload"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = register_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="invalid",
            local_image_id="local_id",
            image_bytes=b"SOME_IMAGE_BYTES",
            batch_name="my-batch",
            tags=["a", "b", "c/d"],
        )

    # then
    assert (
        requests_mock.last_request.query
        == "api_key=my_api_key&batch=my-batch&tag=a&tag=b&tag=c%2fd"
    )
    assert requests_mock.last_request.text.fields["name"] == "local_id.jpg"
    assert requests_mock.last_request.text.fields["file"] == (
        "imageToUpload",
        b"SOME_IMAGE_BYTES",
        "image/jpeg",
    )


def test_register_image_at_roboflow_when_http_error_occurs(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/upload"),
        status_code=500,
    )

    # when
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        _ = register_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            image_bytes=b"SOME_IMAGE_BYTES",
            batch_name="my-batch",
            tags=["a", "b", "c/d"],
        )

    # then
    assert (
        requests_mock.last_request.query
        == "api_key=my_api_key&batch=my-batch&tag=a&tag=b&tag=c%2fd"
    )
    assert requests_mock.last_request.text.fields["name"] == "local_id.jpg"
    assert requests_mock.last_request.text.fields["file"] == (
        "imageToUpload",
        b"SOME_IMAGE_BYTES",
        "image/jpeg",
    )


def test_register_image_at_roboflow_when_response_parsing_error_occurs(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/upload"),
        content=b"For sure not a JSON payload",
    )

    # when
    with pytest.raises(MalformedRoboflowAPIResponseError):
        _ = register_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            image_bytes=b"SOME_IMAGE_BYTES",
            batch_name="my-batch",
            tags=["a", "b", "c/d"],
        )

    # then
    assert (
        requests_mock.last_request.query
        == "api_key=my_api_key&batch=my-batch&tag=a&tag=b&tag=c%2fd"
    )
    assert requests_mock.last_request.text.fields["name"] == "local_id.jpg"
    assert requests_mock.last_request.text.fields["file"] == (
        "imageToUpload",
        b"SOME_IMAGE_BYTES",
        "image/jpeg",
    )


@pytest.mark.parametrize("operation", ["upload", "annotate"])
@pytest.mark.parametrize(
    "failure, expected_error",
    [
        (503, RoboflowAPIUnsuccessfulRequestError),
        (requests.exceptions.ConnectionError, RoboflowAPIConnectionError),
        (requests.exceptions.Timeout, RoboflowAPITimeoutError),
    ],
)
@pytest.mark.parametrize(
    "retry_enabled, failures, expected_attempts",
    [(False, 1, 1), (True, 1, 2), (True, 3, 3)],
)
def test_dataset_upload_post_retries(
    requests_mock: Mocker,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    failure,
    expected_error,
    retry_enabled: bool,
    failures: int,
    expected_attempts: int,
) -> None:
    monkeypatch.setattr(
        roboflow_api, "TRANSIENT_ROBOFLOW_API_ERRORS", {503} if retry_enabled else set()
    )
    monkeypatch.setattr(
        roboflow_api, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", retry_enabled
    )
    bodies = []

    def respond(request, context):
        body = request.body
        if hasattr(body, "read"):
            body = body.read()
        if isinstance(body, str):
            body = body.encode()
        bodies.append(body)
        if len(bodies) <= failures:
            if isinstance(failure, int):
                context.status_code = failure
                return {}
            raise failure("Transient error")
        return {"success": True, "id": "roboflow_id"}

    endpoint = "upload" if operation == "upload" else "annotate/roboflow_id"
    request_mock = requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/{endpoint}"),
        json=respond,
    )
    succeeds = retry_enabled and failures == 1
    with nullcontext() if succeeds else pytest.raises(expected_error):
        if operation == "upload":
            response = register_image_at_roboflow(
                api_key="my_api_key",
                dataset_id="coins_detection",
                local_image_id="local_id",
                image_bytes=b"SOME_IMAGE_BYTES",
                batch_name="my-batch",
            )
        else:
            response = annotate_image_at_roboflow(
                api_key="my_api_key",
                dataset_id="coins_detection",
                local_image_id="local_id",
                roboflow_image_id="roboflow_id",
                annotation_content="some",
                annotation_file_type="txt",
            )
        assert response == {"success": True, "id": "roboflow_id"}

    assert request_mock.call_count == expected_attempts
    if operation == "upload":
        assert all(b"SOME_IMAGE_BYTES" in body for body in bodies)
        assert all(b"local_id.jpg" in body for body in bodies)
    else:
        assert bodies == [b"some"] * expected_attempts


def test_register_image_at_roboflow_when_valid_response_returned(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/upload"),
        json={"success": True, "id": "xxx"},
    )

    # when
    response = register_image_at_roboflow(
        api_key="my_api_key",
        dataset_id="coins_detection",
        local_image_id="local_id",
        image_bytes=b"SOME_IMAGE_BYTES",
        batch_name="my-batch",
        tags=["a", "b", "c/d"],
    )

    # then
    assert (
        requests_mock.last_request.query
        == "api_key=my_api_key&batch=my-batch&tag=a&tag=b&tag=c%2fd"
    )
    assert requests_mock.last_request.text.fields["name"] == "local_id.jpg"
    assert requests_mock.last_request.text.fields["file"] == (
        "imageToUpload",
        b"SOME_IMAGE_BYTES",
        "image/jpeg",
    )
    assert response == {"success": True, "id": "xxx"}


def test_register_image_at_roboflow_when_valid_response_returned_and_no_tags_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/upload"),
        json={"success": True, "id": "xxx"},
    )

    # when
    response = register_image_at_roboflow(
        api_key="my_api_key",
        dataset_id="coins_detection",
        local_image_id="local_id",
        image_bytes=b"SOME_IMAGE_BYTES",
        batch_name="my-batch",
    )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&batch=my-batch")
    assert requests_mock.last_request.text.fields["name"] == "local_id.jpg"
    assert requests_mock.last_request.text.fields["file"] == (
        "imageToUpload",
        b"SOME_IMAGE_BYTES",
        "image/jpeg",
    )
    assert response == {"success": True, "id": "xxx"}


def test_register_image_at_roboflow_when_duplicate_response_returned(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/upload"),
        json={"duplicate": True, "id": "xxx"},
    )

    # when
    response = register_image_at_roboflow(
        api_key="my_api_key",
        dataset_id="coins_detection",
        local_image_id="local_id",
        image_bytes=b"SOME_IMAGE_BYTES",
        batch_name="my-batch",
    )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&batch=my-batch")
    assert requests_mock.last_request.text.fields["name"] == "local_id.jpg"
    assert requests_mock.last_request.text.fields["file"] == (
        "imageToUpload",
        b"SOME_IMAGE_BYTES",
        "image/jpeg",
    )
    assert response == {"duplicate": True, "id": "xxx"}


@pytest.mark.parametrize(
    "first_attempt_fails, annotation_follows, expect_error",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_register_image_at_roboflow_when_duplicate_returned_after_failed_attempt(
    requests_mock: Mocker,
    monkeypatch: pytest.MonkeyPatch,
    first_attempt_fails: bool,
    annotation_follows: bool,
    expect_error: bool,
) -> None:
    # given
    monkeypatch.setattr(roboflow_api, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", True)
    duplicate = {"json": {"duplicate": True, "id": "xxx"}}
    request_mock = requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/upload"),
        response_list=(
            [{"exc": requests.exceptions.ReadTimeout}, duplicate]
            if first_attempt_fails
            else [duplicate]
        ),
    )

    # when
    with (
        pytest.raises(
            RoboflowAPIImageUploadUncertainError,
            match="may already have been uploaded .* ReadTimeout",
        )
        if expect_error
        else nullcontext()
    ):
        response = register_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            image_bytes=b"SOME_IMAGE_BYTES",
            batch_name="my-batch",
            annotation_follows=annotation_follows,
        )
        assert response == {"duplicate": True, "id": "xxx"}

    # then
    assert request_mock.call_count == (2 if first_attempt_fails else 1)


def test_register_image_at_roboflow_when_error_response_returned(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/upload"),
        json={"error": "some"},
    )

    # when
    with pytest.raises(RoboflowAPIImageUploadRejectionError) as e:
        _ = register_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            image_bytes=b"SOME_IMAGE_BYTES",
            batch_name="my-batch",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&batch=my-batch")
    assert requests_mock.last_request.text.fields["name"] == "local_id.jpg"
    assert requests_mock.last_request.text.fields["file"] == (
        "imageToUpload",
        b"SOME_IMAGE_BYTES",
        "image/jpeg",
    )
    assert str({"error": "some"}) in str(e.value)


def test_register_image_at_roboflow_when_lack_of_success_reported(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/upload"),
        json={"success": False},
    )

    # when
    with pytest.raises(RoboflowAPIImageUploadRejectionError) as e:
        _ = register_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            image_bytes=b"SOME_IMAGE_BYTES",
            batch_name="my-batch",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key&batch=my-batch")
    assert requests_mock.last_request.text.fields["name"] == "local_id.jpg"
    assert requests_mock.last_request.text.fields["file"] == (
        "imageToUpload",
        b"SOME_IMAGE_BYTES",
        "image/jpeg",
    )
    assert str({"success": False}) in str(e.value)


@mock.patch.object(roboflow_api.requests, "post")
def test_annotate_image_at_roboflow_when_connection_error_occurs(
    post_mock: MagicMock,
) -> None:
    # given
    post_mock.side_effect = ConnectionError()

    # when
    with pytest.raises(RoboflowAPIConnectionError):
        _ = annotate_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            roboflow_image_id="roboflow_id",
            annotation_content="some",
            annotation_file_type="txt",
            is_prediction=True,
        )


def test_annotate_image_at_roboflow_when_wrong_api_key_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/annotate/roboflow_id"),
        status_code=401,
    )

    # when
    with pytest.raises(RoboflowAPINotAuthorizedError):
        _ = annotate_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            roboflow_image_id="roboflow_id",
            annotation_content="some",
            annotation_file_type="txt",
            is_prediction=True,
        )

    # then
    assert (
        requests_mock.last_request.query
        == "api_key=my_api_key&name=local_id.txt&prediction=true"
    )


def test_annotate_image_at_roboflow_when_wrong_dataset_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/invalid/annotate/roboflow_id"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = annotate_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="invalid",
            local_image_id="local_id",
            roboflow_image_id="roboflow_id",
            annotation_content="some",
            annotation_file_type="txt",
            is_prediction=True,
        )

    # then
    assert (
        requests_mock.last_request.query
        == "api_key=my_api_key&name=local_id.txt&prediction=true"
    )


def test_annotate_image_at_roboflow_when_wrong_image_id_selected_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/annotate/invalid"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = annotate_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            roboflow_image_id="invalid",
            annotation_content="some",
            annotation_file_type="txt",
            is_prediction=False,
        )

    # then
    assert (
        requests_mock.last_request.query
        == "api_key=my_api_key&name=local_id.txt&prediction=false"
    )


@mock.patch.object(roboflow_api, "TRANSIENT_ROBOFLOW_API_ERRORS", {503})
def test_annotate_image_at_roboflow_when_image_already_annotated(
    requests_mock: Mocker,
) -> None:
    # given
    request_mock = requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/annotate/roboflow_id"),
        status_code=409,
    )

    # when
    with pytest.raises(RoboflowAPIIAlreadyAnnotatedError):
        _ = annotate_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            roboflow_image_id="roboflow_id",
            annotation_content="some",
            annotation_file_type="txt",
            is_prediction=True,
        )

    # then
    assert request_mock.call_count == 1
    assert (
        requests_mock.last_request.query
        == "api_key=my_api_key&name=local_id.txt&prediction=true"
    )


def test_annotate_image_at_roboflow_when_http_error_occurs(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/annotate/roboflow_id"),
        status_code=500,
    )

    # when
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        _ = annotate_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            roboflow_image_id="roboflow_id",
            annotation_content="some",
            annotation_file_type="txt",
            is_prediction=True,
        )

    # then
    assert (
        requests_mock.last_request.query
        == "api_key=my_api_key&name=local_id.txt&prediction=true"
    )


def test_annotate_image_at_roboflow_when_response_parsing_error_occurs(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/annotate/roboflow_id"),
        content=b"For sure not a JSON payload",
    )

    # when
    with pytest.raises(MalformedRoboflowAPIResponseError):
        _ = annotate_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            roboflow_image_id="roboflow_id",
            annotation_content="some",
            annotation_file_type="txt",
            is_prediction=True,
        )

    # then
    assert (
        requests_mock.last_request.query
        == "api_key=my_api_key&name=local_id.txt&prediction=true"
    )


def test_annotate_image_at_roboflow_when_error_description_returned(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/annotate/roboflow_id"),
        json={"error": "some"},
    )

    # when
    with pytest.raises(RoboflowAPIIAnnotationRejectionError) as error:
        _ = annotate_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            roboflow_image_id="roboflow_id",
            annotation_content="some",
            annotation_file_type="txt",
            is_prediction=True,
        )

    # then
    assert (
        requests_mock.last_request.query
        == "api_key=my_api_key&name=local_id.txt&prediction=true"
    )
    assert str({"error": "some"}) in str(error.value)


def test_annotate_image_at_roboflow_when_lack_of_success_reported(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/annotate/roboflow_id"),
        json={"success": False},
    )

    # when
    with pytest.raises(RoboflowAPIIAnnotationRejectionError) as error:
        _ = annotate_image_at_roboflow(
            api_key="my_api_key",
            dataset_id="coins_detection",
            local_image_id="local_id",
            roboflow_image_id="roboflow_id",
            annotation_content="some",
            annotation_file_type="txt",
            is_prediction=True,
        )

    # then
    assert (
        requests_mock.last_request.query
        == "api_key=my_api_key&name=local_id.txt&prediction=true"
    )
    assert str({"success": False}) in str(error.value)


def test_annotate_image_at_roboflow_when_successful_response_expected(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/dataset/coins_detection/annotate/roboflow_id"),
        json={"success": True},
    )

    # when
    result = annotate_image_at_roboflow(
        api_key="my_api_key",
        dataset_id="coins_detection",
        local_image_id="local_id",
        roboflow_image_id="roboflow_id",
        annotation_content="some",
        annotation_file_type="txt",
        is_prediction=True,
    )

    # then
    assert (
        requests_mock.last_request.query
        == "api_key=my_api_key&name=local_id.txt&prediction=true"
    )
    assert result == {"success": True}


def test_update_image_metadata_at_roboflow_when_successful_response_expected(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/images/image_1/metadata"),
        json={"success": True},
    )

    # when
    result = update_image_metadata_at_roboflow(
        api_key="my_api_key",
        workspace_id="my_workspace",
        image_id="image_1",
        metadata={"color": "red", "score": 0.8},
        add_tags=["auto"],
    )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")
    assert requests_mock.last_request.json() == {
        "metadata": {"color": "red", "score": 0.8},
        "addTags": ["auto"],
    }
    assert result == {"success": True}


def test_update_image_metadata_at_roboflow_when_wrong_image_id_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/images/missing/metadata"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = update_image_metadata_at_roboflow(
            api_key="my_api_key",
            workspace_id="my_workspace",
            image_id="missing",
            add_tags=["auto"],
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_update_image_metadata_does_not_make_request_in_offline_mode(
    monkeypatch,
) -> None:
    request_mock = MagicMock()
    monkeypatch.setattr(roboflow_api, "OFFLINE_MODE", True)
    monkeypatch.setattr(roboflow_api.requests, "post", request_mock)

    with pytest.raises(
        RoboflowAPIConnectionError,
        match="Cannot update image metadata at Roboflow - OFFLINE_MODE is enabled",
    ):
        update_image_metadata_at_roboflow(
            api_key="my_api_key",
            workspace_id="my_workspace",
            image_id="image_1",
            metadata={"color": "red"},
        )

    request_mock.assert_not_called()


def test_batch_update_image_metadata_at_roboflow_when_successful_response_expected(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/images/metadata"),
        json={"taskId": "task-123", "url": "/my_workspace/asynctasks/task-123"},
    )
    updates = [
        {"imageId": "image_1", "metadata": {"color": "red"}},
        {"imageId": "image_2", "addTags": ["auto"]},
    ]

    # when
    result = batch_update_image_metadata_at_roboflow(
        api_key="my_api_key",
        workspace_id="my_workspace",
        updates=updates,
    )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")
    assert requests_mock.last_request.json() == {"updates": updates}
    assert result == {"taskId": "task-123", "url": "/my_workspace/asynctasks/task-123"}


def test_batch_update_image_metadata_at_roboflow_when_preflight_error_occurs(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/images/metadata"),
        status_code=400,
    )

    # when
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        _ = batch_update_image_metadata_at_roboflow(
            api_key="my_api_key",
            workspace_id="my_workspace",
            updates=[{"imageId": "image_1", "addTags": ["auto"]}],
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_batch_update_image_metadata_does_not_make_request_in_offline_mode(
    monkeypatch,
) -> None:
    request_mock = MagicMock()
    monkeypatch.setattr(roboflow_api, "OFFLINE_MODE", True)
    monkeypatch.setattr(roboflow_api.requests, "post", request_mock)

    with pytest.raises(
        RoboflowAPIConnectionError,
        match="Cannot update image metadata at Roboflow - OFFLINE_MODE is enabled",
    ):
        batch_update_image_metadata_at_roboflow(
            api_key="my_api_key",
            workspace_id="my_workspace",
            updates=[{"imageId": "image_1", "addTags": ["auto"]}],
        )

    request_mock.assert_not_called()


def test_range_probe_does_not_make_request_in_offline_mode(monkeypatch) -> None:
    request_mock = MagicMock()
    monkeypatch.setattr(roboflow_api, "OFFLINE_MODE", True)
    monkeypatch.setattr(roboflow_api.requests, "get", request_mock)

    assert roboflow_api._test_range_request("https://example.com/weights.bin") is False
    request_mock.assert_not_called()


def test_stream_url_to_cache_fails_before_downloading_in_offline_mode(
    monkeypatch,
) -> None:
    cache_initializer = MagicMock()
    monkeypatch.setattr(roboflow_api, "OFFLINE_MODE", True)
    monkeypatch.setattr(roboflow_api, "initialise_cache", cache_initializer)

    with pytest.raises(
        RoboflowAPIConnectionError,
        match="Cannot download model artifacts - OFFLINE_MODE is enabled",
    ):
        roboflow_api.stream_url_to_cache(
            url="https://example.com/weights.bin",
            filename="weights.bin",
            model_id="workspace/project/1",
        )

    cache_initializer.assert_not_called()


def test_search_project_images_at_roboflow_uses_existing_search_fields(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(
            f"{API_BASE_URL}/my-workspace/my-project/search?api_key=my_api_key"
        ),
        json={"results": []},
    )

    # when
    result = search_project_images_at_roboflow(
        api_key="my_api_key",
        workspace="my-workspace",
        project="my-project",
        image_base64="query-image",
        limit=3,
    )

    # then
    assert result == {"results": []}
    assert requests_mock.last_request.json() == {
        "image_base64": "query-image",
        "limit": 3,
        "fields": [
            "id",
            "name",
            "filename",
            "url",
            "user_metadata",
            "tags",
            "width",
            "height",
            "aspectRatio",
        ],
    }


def test_search_project_images_at_roboflow_forwards_requested_fields(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.post(
        url=wrap_url(
            f"{API_BASE_URL}/my-workspace/my-project/search?api_key=my_api_key"
        ),
        json={
            "results": [
                {"score": 1.87, "labels": [{"class": "pass"}], "annotations": []}
            ]
        },
    )

    # when
    result = search_project_images_at_roboflow(
        api_key="my_api_key",
        workspace="my-workspace",
        project="my-project",
        image_base64="query-image",
        limit=1,
        fields=["id", "score", "labels", "annotations"],
    )

    # then
    assert result == {
        "results": [{"score": 1.87, "labels": [{"class": "pass"}], "annotations": []}]
    }
    assert requests_mock.last_request.json() == {
        "image_base64": "query-image",
        "limit": 1,
        "fields": ["id", "score", "labels", "annotations"],
    }


@mock.patch.object(roboflow_api.requests, "get")
def test_get_roboflow_labeling_batches_when_connection_error_occurs(
    get_mock: MagicMock,
) -> None:
    # given
    get_mock.side_effect = ConnectionError()

    # when
    with pytest.raises(RoboflowAPIConnectionError):
        _ = get_roboflow_labeling_batches(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
        )


def test_get_roboflow_labeling_batches_when_wrong_api_key_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection/batches"),
        status_code=401,
    )

    # when
    with pytest.raises(RoboflowAPINotAuthorizedError):
        _ = get_roboflow_labeling_batches(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_roboflow_labeling_batches_when_wrong_dataset_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/invalid/batches"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = get_roboflow_labeling_batches(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="invalid",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_roboflow_labeling_batches_when_wrong_workspace_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/invalid/coins_detection/batches"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = get_roboflow_labeling_batches(
            api_key="my_api_key",
            workspace_id="invalid",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_roboflow_labeling_batches_when_http_error_occurred(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/invalid/coins_detection/batches"),
        status_code=500,
    )

    # when
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        _ = get_roboflow_labeling_batches(
            api_key="my_api_key",
            workspace_id="invalid",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_roboflow_labeling_batches_when_malformed_response_returned(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/invalid/coins_detection/batches"),
        content=b"Not a JSON :)",
    )

    # when
    with pytest.raises(MalformedRoboflowAPIResponseError):
        _ = get_roboflow_labeling_batches(
            api_key="my_api_key",
            workspace_id="invalid",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_roboflow_labeling_batches_when_valid_response_returned(
    requests_mock: Mocker,
) -> None:
    # given
    expected_result = {
        "batches": [
            {
                "name": "Pip Package Upload",
                "numJobs": 0,
                "uploaded": {"_seconds": 1698060510, "_nanoseconds": 403000000},
                "images": 1,
                "id": "XXX",
            },
            {
                "name": "active-learning-23-10-2023",
                "uploaded": {"_seconds": 1698060589, "_nanoseconds": 416000000},
                "numJobs": 1,
                "images": 2,
                "id": "XXX",
            },
        ]
    }
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection/batches"),
        json=expected_result,
    )

    # when
    result = get_roboflow_labeling_batches(
        api_key="my_api_key",
        workspace_id="my_workspace",
        dataset_id="coins_detection",
    )

    # then
    assert result == expected_result
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


@mock.patch.object(roboflow_api.requests, "get")
def test_get_roboflow_labeling_jobs_when_connection_error_occurs(
    get_mock: MagicMock,
) -> None:
    # given
    get_mock.side_effect = ConnectionError()

    # when
    with pytest.raises(RoboflowAPIConnectionError):
        _ = get_roboflow_labeling_jobs(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
        )


def test_get_roboflow_labeling_jobs_when_wrong_api_key_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection/jobs"),
        status_code=401,
    )

    # when
    with pytest.raises(RoboflowAPINotAuthorizedError):
        _ = get_roboflow_labeling_jobs(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_roboflow_labeling_jobs_when_wrong_dataset_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/invalid/jobs"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = get_roboflow_labeling_jobs(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="invalid",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_roboflow_labeling_jobs_when_wrong_workspace_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/invalid/coins_detection/jobs"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = get_roboflow_labeling_jobs(
            api_key="my_api_key",
            workspace_id="invalid",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_roboflow_labeling_jobs_when_http_error_occurred(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/invalid/coins_detection/jobs"),
        status_code=500,
    )

    # when
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        _ = get_roboflow_labeling_jobs(
            api_key="my_api_key",
            workspace_id="invalid",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_roboflow_labeling_jobs_when_malformed_response_returned(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/invalid/coins_detection/jobs"),
        content=b"Not a JSON :)",
    )

    # when
    with pytest.raises(MalformedRoboflowAPIResponseError):
        _ = get_roboflow_labeling_jobs(
            api_key="my_api_key",
            workspace_id="invalid",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_roboflow_labeling_jobs_when_valid_response_returned(
    requests_mock: Mocker,
) -> None:
    # given
    expected_result = {
        "jobs": [
            {
                "owner": "XXX",
                "rejected": 0,
                "project": "XXX",
                "reviewer": "XXX",
                "sourceBatch": "XXX/YYY",
                "approved": 0,
                "instructionsText": "",
                "createdBy": "XXX",
                "name": "Uploaded on 10/11/23 at 7:20 pm",
                "labeler": "XXX",
                "created": {"_seconds": 1697044995, "_nanoseconds": 375000000},
                "numImages": 161,
                "status": "complete",
                "unannotated": 0,
                "annotated": 161,
                "id": "XXX",
            }
        ],
    }
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/invalid/coins_detection/jobs"),
        json=expected_result,
    )

    # when
    result = get_roboflow_labeling_jobs(
        api_key="my_api_key",
        workspace_id="invalid",
        dataset_id="coins_detection",
    )

    # then
    assert result == expected_result
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


@mock.patch.object(roboflow_api.requests, "get")
def test_get_roboflow_active_learning_configuration_when_connection_error_occurs(
    get_mock: MagicMock,
) -> None:
    # given
    get_mock.side_effect = ConnectionError()

    # when
    with pytest.raises(RoboflowAPIConnectionError):
        _ = get_roboflow_active_learning_configuration(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
        )


def test_get_roboflow_active_learning_configuration_when_wrong_api_key_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection/active_learning"),
        status_code=401,
    )

    # when
    with pytest.raises(RoboflowAPINotAuthorizedError):
        _ = get_roboflow_active_learning_configuration(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_roboflow_active_learning_configuration_when_not_found_returned(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection/active_learning"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = get_roboflow_active_learning_configuration(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_roboflow_active_learning_configuration_when_internal_error_returned(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection/active_learning"),
        status_code=500,
    )

    # when
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        _ = get_roboflow_active_learning_configuration(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_roboflow_active_learning_configuration_when_malformed_response_returned(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/coins_detection/active_learning"),
        content=b"Not a JSON :)",
    )

    # when
    with pytest.raises(MalformedRoboflowAPIResponseError):
        _ = get_roboflow_active_learning_configuration(
            api_key="my_api_key",
            workspace_id="my_workspace",
            dataset_id="coins_detection",
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


@mock.patch.object(roboflow_api.requests, "get")
def test_get_workflow_specification_when_connection_error_occurs_and_no_cache_to_be_used(
    get_mock: MagicMock,
) -> None:
    # given
    delete_cached_workflow_response_if_exists(
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        api_key="my_api_key",
    )
    get_mock.side_effect = ConnectionError()

    # when
    with pytest.raises(RoboflowAPIConnectionError):
        _ = get_workflow_specification(
            api_key="my_api_key",
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            use_cache=False,
        )


@mock.patch.object(roboflow_api.requests, "get")
def test_get_workflow_specification_when_connection_error_occurs_but_file_is_cached_in_file(
    get_mock: MagicMock,
) -> None:
    # given
    delete_cached_workflow_response_if_exists(
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        api_key="my_api_key",
    )
    get_mock.return_value = MagicMock(
        status_code=200,
        json=MagicMock(
            return_value={
                "workflow": {"config": json.dumps({"specification": {"some": "some"}})}
            }
        ),
    )
    _ = get_workflow_specification(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        ephemeral_cache=MemoryCache(),
    )
    get_mock.side_effect = ConnectionError()

    # when
    result = get_workflow_specification(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        ephemeral_cache=MemoryCache(),
    )

    # then
    assert result == {
        "some": "some",
        "id": None,
    }, "Expected workflow specification to be retrieved from file"


def _workflow_cache_response(source: str) -> dict:
    return {"workflow": {"config": json.dumps({"specification": {"source": source}})}}


def test_get_workflow_specification_uses_online_cache_after_switching_offline(
    tmp_path: Path,
) -> None:
    """Load an online hashed Workflow cache after switching to offline mode."""

    response = {
        "workflow": {
            "config": json.dumps({"specification": {"source": "online-cache"}})
        }
    }
    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", False),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", False),
        mock.patch.object(roboflow_api, "_get_from_url", return_value=response),
    ):
        get_workflow_specification(
            api_key="online-api-key",
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            ephemeral_cache=MemoryCache(),
        )

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
        mock.patch.object(
            roboflow_api,
            "_get_from_url",
            side_effect=ConnectionError("offline"),
        ),
    ):
        result = get_workflow_specification(
            api_key=None,
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            ephemeral_cache=MemoryCache(),
        )

    assert result == {"source": "online-cache", "id": None}


def test_get_workflow_specification_uses_ephemeral_cache_offline() -> None:
    ephemeral_cache = MagicMock()
    ephemeral_cache.get.return_value = {
        "source": "ephemeral-cache",
        "id": "workflow-id",
    }

    with (
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "_get_from_url") as get_from_url_mock,
    ):
        result = get_workflow_specification(
            api_key=None,
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            ephemeral_cache=ephemeral_cache,
        )

    assert result == {"source": "ephemeral-cache", "id": "workflow-id"}
    ephemeral_cache.get.assert_called_once()
    ephemeral_cache.set.assert_not_called()
    get_from_url_mock.assert_not_called()


def test_get_pinned_workflow_uses_online_cache_after_switching_offline(
    tmp_path: Path,
) -> None:
    response = _workflow_cache_response("pinned-online-cache")

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", False),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", False),
        mock.patch.object(roboflow_api, "_get_from_url", return_value=response),
    ):
        get_workflow_specification(
            api_key="online-api-key",
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            workflow_version_id="7",
            ephemeral_cache=MemoryCache(),
        )

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
        mock.patch.object(
            roboflow_api,
            "_get_from_url",
            side_effect=ConnectionError("offline"),
        ),
    ):
        result = get_workflow_specification(
            api_key=None,
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            workflow_version_id="7",
            ephemeral_cache=MemoryCache(),
        )

    assert result == {"source": "pinned-online-cache", "id": None}


@pytest.mark.parametrize(
    "workflow_id",
    [
        "base_v1",
        f"base_{'a' * 64}",
        "foo/bar",
    ],
)
@pytest.mark.parametrize("offline_api_key", [None, "", roboflow_api.LOCAL_API_KEY])
def test_transformed_tenanted_workflow_cache_survives_keyless_offline_restart(
    tmp_path: Path,
    workflow_id: str,
    offline_api_key: Optional[str],
) -> None:
    cached_response = _workflow_cache_response("transformed-tenanted")

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", False),
    ):
        roboflow_api.cache_workflow_response(
            workspace_id="my_workspace",
            workflow_id=workflow_id,
            api_key="online-key",
            response=cached_response,
        )

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        result = roboflow_api.load_cached_workflow_response(
            workspace_id="my_workspace",
            workflow_id=workflow_id,
            api_key=offline_api_key,
        )

    assert result == cached_response


def test_offline_workflow_cache_does_not_use_sole_entry_for_wrong_key(
    tmp_path: Path,
) -> None:
    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", False),
    ):
        roboflow_api.cache_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key="first-key",
            response=_workflow_cache_response("first"),
        )

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        result = roboflow_api.load_cached_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key="wrong-key",
        )

    assert result is None


def test_offline_workflow_cache_keeps_pinned_versions_isolated(
    tmp_path: Path,
) -> None:
    responses = {
        "1": _workflow_cache_response("version-1"),
        "2": _workflow_cache_response("version-2"),
    }

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", False),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", False),
    ):
        cache_paths = []
        for workflow_version_id, response in responses.items():
            roboflow_api.cache_workflow_response(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                workflow_version_id=workflow_version_id,
                api_key="online-api-key",
                response=response,
            )
            cache_paths.append(
                roboflow_api.get_workflow_cache_file(
                    workspace_id="my_workspace",
                    workflow_id="some_workflow",
                    workflow_version_id=workflow_version_id,
                    api_key="online-api-key",
                )
            )

    assert len(set(cache_paths)) == 2
    assert all(Path(cache_path).is_file() for cache_path in cache_paths)

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        loaded_responses = {
            workflow_version_id: roboflow_api.load_cached_workflow_response(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                workflow_version_id=workflow_version_id,
                api_key=None,
            )
            for workflow_version_id in responses
        }

    assert loaded_responses == responses


def test_workflow_cache_paths_are_collision_resistant(tmp_path: Path) -> None:
    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        unversioned_suffix_path = roboflow_api.get_workflow_cache_file(
            workspace_id="workspace",
            workflow_id="foo_v1",
            workflow_version_id=None,
            api_key=None,
        )
        pinned_path = roboflow_api.get_workflow_cache_file(
            workspace_id="workspace",
            workflow_id="foo",
            workflow_version_id="1",
            api_key=None,
        )
        sanitized_slash_path = roboflow_api.get_workflow_cache_file(
            workspace_id="workspace",
            workflow_id="foo/bar",
            workflow_version_id=None,
            api_key=None,
        )
        sanitized_underscore_path = roboflow_api.get_workflow_cache_file(
            workspace_id="workspace",
            workflow_id="foo_bar",
            workflow_version_id=None,
            api_key=None,
        )
        version_slash_path = roboflow_api.get_workflow_cache_file(
            workspace_id="workspace",
            workflow_id="foo",
            workflow_version_id="release/1",
            api_key=None,
        )
        version_underscore_path = roboflow_api.get_workflow_cache_file(
            workspace_id="workspace",
            workflow_id="foo",
            workflow_version_id="release_1",
            api_key=None,
        )
        workspace_slash_path = roboflow_api.get_workflow_cache_file(
            workspace_id="workspace/team",
            workflow_id="foo",
            workflow_version_id=None,
            api_key=None,
        )
        workspace_underscore_path = roboflow_api.get_workflow_cache_file(
            workspace_id="workspace_team",
            workflow_id="foo",
            workflow_version_id=None,
            api_key=None,
        )
        uppercase_workflow_path = roboflow_api.get_workflow_cache_file(
            workspace_id="workspace",
            workflow_id="Foo",
            workflow_version_id=None,
            api_key=None,
        )
        lowercase_workflow_path = roboflow_api.get_workflow_cache_file(
            workspace_id="workspace",
            workflow_id="foo",
            workflow_version_id=None,
            api_key=None,
        )
        uppercase_workspace_path = roboflow_api.get_workflow_cache_file(
            workspace_id="Workspace",
            workflow_id="foo",
            workflow_version_id=None,
            api_key=None,
        )
        lowercase_workspace_path = roboflow_api.get_workflow_cache_file(
            workspace_id="workspace",
            workflow_id="foo",
            workflow_version_id=None,
            api_key=None,
        )
        windows_reserved_path = roboflow_api.get_workflow_cache_file(
            workspace_id="NUL",
            workflow_id="CON",
            workflow_version_id=None,
            api_key=None,
        )
        generated_marker_id = roboflow_api._workflow_cache_path_segment("foo/bar")
        generated_marker_path = roboflow_api.get_workflow_cache_file(
            workspace_id="workspace",
            workflow_id=generated_marker_id,
            workflow_version_id=None,
            api_key=None,
        )

    assert unversioned_suffix_path != pinned_path
    assert sanitized_slash_path != sanitized_underscore_path
    assert version_slash_path != version_underscore_path
    assert workspace_slash_path != workspace_underscore_path
    assert uppercase_workflow_path.casefold() != lowercase_workflow_path.casefold()
    assert uppercase_workspace_path.casefold() != lowercase_workspace_path.casefold()
    assert Path(windows_reserved_path).stem.casefold() != "con"
    assert Path(windows_reserved_path).parent.parent.name.casefold() != "nul"
    assert generated_marker_path != sanitized_slash_path
    assert (
        roboflow_api._workflow_cache_path_segment(generated_marker_id)
        != generated_marker_id
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("workflow_" + ("a" * 64), True),
        ("workflow_" + ("0123456789abcdef" * 4), True),
        ("workflow_v1", True),
        ("workflow_v1_v", True),
        ("workflow_v-", True),
        ("workflow_" + ("a" * 64) + "\n", True),
        ("workflow_v1\n", True),
        ("workflow_v\r\n", True),
        ("workflow_v", False),
        ("workflow_" + ("a" * 63), False),
        ("workflow_" + ("a" * 65), False),
        ("workflow_" + ("A" * 64), False),
        ("workflow_" + ("a" * 63) + "g", False),
        ("workflow_" + ("a" * 64) + "\n\n", False),
        ("workflow_v1\nother", False),
    ],
)
def test_workflow_cache_detects_ambiguous_legacy_filename_suffixes(
    value: str,
    expected: bool,
) -> None:
    assert (
        roboflow_api._workflow_cache_has_ambiguous_legacy_filename_suffix(value)
        is expected
    )


def test_workflow_cache_identity_fingerprint_frames_hmac_keys() -> None:
    assert roboflow_api._workflow_cache_identity_fingerprint("identity") == (
        "09c74b50be8892de464c518558570ce8a69009e1fd970904413f0839538adfe4"
    )
    assert roboflow_api._workflow_cache_identity_fingerprint(
        "identity"
    ) != roboflow_api._workflow_cache_identity_fingerprint("identity\0")


def test_workflow_cache_fingerprints_isolated_surrogates_without_aliasing() -> None:
    surrogate_fingerprint = roboflow_api._workflow_cache_identity_fingerprint(
        "identity\ud800"
    )

    assert len(surrogate_fingerprint) == 64
    assert surrogate_fingerprint != (
        roboflow_api._workflow_cache_identity_fingerprint("identity\ufffd")
    )
    assert "~" in roboflow_api._workflow_cache_path_segment("workflow\ud800")
    assert (
        len(
            roboflow_api._workflow_cache_tenant_fingerprint(
                workspace_id="workspace\ud800",
                api_key="key\udfff",
            )
        )
        == 64
    )


@pytest.mark.parametrize("single_tenant", [False, True])
def test_empty_workflow_version_uses_unversioned_cache_namespace(
    tmp_path: Path,
    single_tenant: bool,
) -> None:
    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(
            roboflow_api,
            "SINGLE_TENANT_WORKFLOW_CACHE",
            single_tenant,
        ),
    ):
        unversioned_path = roboflow_api.get_workflow_cache_file(
            workspace_id="workspace",
            workflow_id="workflow",
            workflow_version_id=None,
            api_key="online-key",
        )
        empty_version_path = roboflow_api.get_workflow_cache_file(
            workspace_id="workspace",
            workflow_id="workflow",
            workflow_version_id="",
            api_key="online-key",
        )

    assert empty_version_path == unversioned_path


@pytest.mark.parametrize("single_tenant", [False, True])
def test_workflow_ephemeral_cache_keys_do_not_alias_version_delimiters(
    single_tenant: bool,
) -> None:
    with mock.patch.object(
        roboflow_api,
        "SINGLE_TENANT_WORKFLOW_CACHE",
        single_tenant,
    ):
        unversioned_key = roboflow_api._prepare_workflow_response_cache_key(
            api_key="online-key",
            workspace_id="workspace",
            workflow_id="foo:workflow_version=1",
        )
        pinned_key = roboflow_api._prepare_workflow_response_cache_key(
            api_key="online-key",
            workspace_id="workspace",
            workflow_id="foo",
            workflow_version_id="1",
        )
        empty_version_key = roboflow_api._prepare_workflow_response_cache_key(
            api_key="online-key",
            workspace_id="workspace",
            workflow_id="foo",
            workflow_version_id="",
        )
        latest_key = roboflow_api._prepare_workflow_response_cache_key(
            api_key="online-key",
            workspace_id="workspace",
            workflow_id="foo",
        )

    assert unversioned_key != pinned_key
    assert empty_version_key == latest_key


@pytest.mark.parametrize("invalid_version", [True, 1, ["1"], {"version": "1"}])
def test_workflow_cache_rejects_truthy_non_string_versions(
    tmp_path: Path,
    invalid_version: object,
) -> None:
    with mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)):
        with pytest.raises(TypeError, match="workflow_version_id"):
            roboflow_api.get_workflow_cache_file(
                workspace_id="workspace",
                workflow_id="workflow",
                workflow_version_id=invalid_version,
                api_key="online-key",
            )


def test_workflow_cache_paths_bound_long_segments_without_collisions(
    tmp_path: Path,
) -> None:
    workspace_prefix = "workspace-" + ("w" * 512)
    workflow_prefix = "workflow-" + ("f" * 512)
    version_prefix = "version-" + ("v" * 512)

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", False),
    ):
        paths = [
            roboflow_api.get_workflow_cache_file(
                workspace_id=f"{workspace_prefix}a",
                workflow_id=f"{workflow_prefix}a",
                workflow_version_id=f"{version_prefix}a",
                api_key="online-key",
            ),
            roboflow_api.get_workflow_cache_file(
                workspace_id=f"{workspace_prefix}b",
                workflow_id=f"{workflow_prefix}a",
                workflow_version_id=f"{version_prefix}a",
                api_key="online-key",
            ),
            roboflow_api.get_workflow_cache_file(
                workspace_id=f"{workspace_prefix}a",
                workflow_id=f"{workflow_prefix}b",
                workflow_version_id=f"{version_prefix}a",
                api_key="online-key",
            ),
            roboflow_api.get_workflow_cache_file(
                workspace_id=f"{workspace_prefix}a",
                workflow_id=f"{workflow_prefix}a",
                workflow_version_id=f"{version_prefix}b",
                api_key="online-key",
            ),
        ]
        roboflow_api.cache_workflow_response(
            workspace_id=f"{workspace_prefix}a",
            workflow_id=f"{workflow_prefix}a",
            workflow_version_id=f"{version_prefix}a",
            api_key="online-key",
            response=_workflow_cache_response("long-identifiers"),
        )

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        single_tenant_workspace_paths = [
            roboflow_api.get_workflow_cache_file(
                workspace_id=f"{workspace_prefix}{suffix}",
                workflow_id="workflow",
                api_key=None,
            )
            for suffix in ("a", "b")
        ]

    assert len(set(paths)) == len(paths)
    assert len(set(single_tenant_workspace_paths)) == 2
    assert Path(paths[0]).is_file()
    for cache_path in map(Path, paths + single_tenant_workspace_paths):
        assert all(
            len(path_segment.encode("utf-8")) <= 255
            for path_segment in cache_path.parts
        )


def test_offline_workflow_cache_rejects_ambiguous_hashed_entries(
    tmp_path: Path,
) -> None:
    """Reject hashed Workflow caches when no API key disambiguates them."""

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", False),
    ):
        roboflow_api.cache_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key="first-key",
            response=_workflow_cache_response("first"),
        )
        roboflow_api.cache_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key="second-key",
            response=_workflow_cache_response("second"),
        )

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        result = roboflow_api.load_cached_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key=None,
        )

    assert result is None


def test_offline_workflow_cache_validates_only_matching_candidate_names(
    tmp_path: Path,
) -> None:
    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", False),
    ):
        matching_file = Path(
            roboflow_api.get_workflow_cache_file(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key="online-key",
            )
        )
        matching_file.parent.mkdir(parents=True, exist_ok=True)
        matching_file.write_text(json.dumps(_workflow_cache_response("matching")))
        for index in range(100):
            (matching_file.parent / f"irrelevant-{index}.json").write_text("{}")

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        real_validator = roboflow_api._validated_workflow_cache_path

        with mock.patch.object(
            roboflow_api,
            "_validated_workflow_cache_path",
            wraps=real_validator,
        ) as validator_mock:
            result = roboflow_api._find_offline_hashed_workflow_cache_file(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key=None,
            )

    assert result == str(matching_file)
    assert validator_mock.call_count == 3


def test_offline_workflow_cache_treats_candidate_directory_removal_as_miss(
    tmp_path: Path,
) -> None:
    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", False),
    ):
        cache_file = Path(
            roboflow_api.get_workflow_cache_file(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key="online-key",
            )
        )
        cache_file.parent.mkdir(parents=True)

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
        mock.patch.object(
            Path,
            "iterdir",
            side_effect=FileNotFoundError("cache directory removed"),
        ),
    ):
        result = roboflow_api._find_offline_hashed_workflow_cache_file(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key=None,
        )

    assert result is None


@pytest.mark.parametrize("api_key", [None, "online-key"])
def test_offline_workflow_cache_ignores_ambiguous_legacy_flat_hashed_entry(
    tmp_path: Path,
    api_key: Optional[str],
) -> None:
    if api_key is None:
        cache_fingerprint = "a" * 64
    else:
        # Pre-v2 SHA-256 of ``my_workspace:online-key``. Keep this as a fixture
        # constant so no credential-shaped test value reaches the production
        # public-identity hash helper.
        cache_fingerprint = (
            "154bfb5b9411058e87623f8e11c455ad" "6c9d4d07a06a7205b402c22234ad950e"
        )
    aliased_workflow_id = f"base_{cache_fingerprint}"
    aliased_response = _workflow_cache_response("different-workflow")

    # Reproduce the flat canonical path written by origin/main. The current
    # writer fingerprints marker-like IDs, so using it here would miss the
    # legacy collision this regression test is intended to cover.
    legacy_cache_file = (
        tmp_path / "workflow" / "my_workspace" / f"{aliased_workflow_id}.json"
    )
    legacy_cache_file.parent.mkdir(parents=True)
    legacy_cache_file.write_text(json.dumps(aliased_response))

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        aliased_base_result = roboflow_api.load_cached_workflow_response(
            workspace_id="my_workspace",
            workflow_id="base",
            api_key=api_key,
        )
        ambiguous_exact_result = roboflow_api.load_cached_workflow_response(
            workspace_id="my_workspace",
            workflow_id=aliased_workflow_id,
            api_key=api_key,
        )

    assert aliased_base_result is None
    assert ambiguous_exact_result is None


@pytest.mark.parametrize("api_key", [None, "online-key"])
def test_offline_workflow_cache_ignores_ambiguous_legacy_pinned_entry(
    tmp_path: Path,
    api_key: Optional[str],
) -> None:
    cached_response = _workflow_cache_response("legacy-base-version-1")
    legacy_cache_file = tmp_path / "workflow" / "my_workspace" / "base_v1.json"
    legacy_cache_file.parent.mkdir(parents=True)
    legacy_cache_file.write_text(json.dumps(cached_response))

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        result = roboflow_api.load_cached_workflow_response(
            workspace_id="my_workspace",
            workflow_id="base_v1",
            api_key=api_key,
        )

    assert result is None


@pytest.mark.parametrize(
    "workflow_id",
    [
        f"base_{'a' * 16}",
        f"base_{'a' * 64}",
        "base_v1",
    ],
)
def test_offline_workflow_cache_loads_current_ambiguous_suffix_ids(
    tmp_path: Path,
    workflow_id: str,
) -> None:
    cached_response = _workflow_cache_response("current-canonical")

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        roboflow_api.cache_workflow_response(
            workspace_id="my_workspace",
            workflow_id=workflow_id,
            api_key=None,
            response=cached_response,
        )

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        result = roboflow_api.load_cached_workflow_response(
            workspace_id="my_workspace",
            workflow_id=workflow_id,
            api_key=None,
        )

    assert result == cached_response


@pytest.mark.parametrize(
    "workspace_id",
    [
        "my-workspace",
        "company-v2",
        f"company-{'a' * 64}",
        pytest.param(
            "con",
            marks=pytest.mark.skipif(
                os.name == "nt",
                reason="Windows reserves CON as a path segment",
            ),
        ),
        "w" * 100,
    ],
)
@pytest.mark.parametrize("offline_mode", [False, True])
def test_workflow_cache_loads_injective_legacy_canonical_entry(
    tmp_path: Path,
    workspace_id: str,
    offline_mode: bool,
) -> None:
    cached_response = _workflow_cache_response("legacy-canonical")
    legacy_cache_file = tmp_path / "workflow" / workspace_id / "some-workflow.json"
    legacy_cache_file.parent.mkdir(parents=True)
    legacy_cache_file.write_text(json.dumps(cached_response))
    case_alias = roboflow_api._case_swapped_sibling(legacy_cache_file)
    if case_alias is not None and os.path.lexists(case_alias):
        pytest.skip(
            "Legacy fallback is intentionally disabled on case-insensitive paths"
        )

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", offline_mode),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        result = roboflow_api.load_cached_workflow_response(
            workspace_id=workspace_id,
            workflow_id="some-workflow",
            api_key=None,
        )

    assert result == cached_response


@pytest.mark.parametrize(
    ("workspace_id", "workflow_id"),
    [
        ("company_v2", "workflow"),
        ("company", "workflow_v2"),
        ("Company", "workflow"),
        ("company", "Workflow"),
    ],
)
def test_offline_workflow_cache_rejects_non_injective_legacy_canonical_entry(
    tmp_path: Path,
    workspace_id: str,
    workflow_id: str,
) -> None:
    cached_response = _workflow_cache_response("ambiguous-legacy-canonical")
    legacy_cache_file = tmp_path / "workflow" / workspace_id / f"{workflow_id}.json"
    legacy_cache_file.parent.mkdir(parents=True)
    legacy_cache_file.write_text(json.dumps(cached_response))

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        result = roboflow_api.load_cached_workflow_response(
            workspace_id=workspace_id,
            workflow_id=workflow_id,
            api_key=None,
        )

    assert result is None


def test_offline_workflow_cache_rejects_case_insensitive_legacy_alias(
    tmp_path: Path,
) -> None:
    workspace_id = "company"
    workflow_id = "workflow"
    cached_response = _workflow_cache_response("case-aliased-legacy")
    legacy_cache_file = tmp_path / "workflow" / workspace_id / f"{workflow_id}.json"
    legacy_cache_file.parent.mkdir(parents=True)
    legacy_cache_file.write_text(json.dumps(cached_response))
    real_lexists = os.path.lexists

    def case_insensitive_lexists(path: os.PathLike) -> bool:
        if Path(path).name == "Company":
            return True
        return real_lexists(path)

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
        mock.patch.object(
            roboflow_api.os.path,
            "lexists",
            side_effect=case_insensitive_lexists,
        ),
    ):
        result = roboflow_api._find_legacy_canonical_workflow_cache_file(
            workspace_id=workspace_id,
            workflow_id=workflow_id,
        )

    assert result is None


def test_offline_workflow_cache_uses_matching_hashed_entry_when_ambiguous(
    tmp_path: Path,
) -> None:
    """Use the hashed cache matching the supplied API key among many entries."""

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", False),
    ):
        roboflow_api.cache_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key="first-key",
            response=_workflow_cache_response("first"),
        )
        roboflow_api.cache_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key="second-key",
            response=_workflow_cache_response("second"),
        )

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        result = roboflow_api.load_cached_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key="second-key",
        )

    assert result == _workflow_cache_response("second")


def test_offline_workflow_cache_prefers_canonical_entry_over_hashed_entry(
    tmp_path: Path,
) -> None:
    """Prefer the canonical offline cache over an older hashed entry."""

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", False),
    ):
        roboflow_api.cache_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key="online-key",
            response=_workflow_cache_response("stale"),
        )

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        roboflow_api.cache_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key=None,
            response=_workflow_cache_response("canonical"),
        )

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        result = roboflow_api.load_cached_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key=None,
        )

    assert result == _workflow_cache_response("canonical")


def test_offline_workflow_cache_does_not_use_unversioned_hashed_entry(
    tmp_path: Path,
) -> None:
    """Do not satisfy a pinned Workflow version from an unversioned cache."""

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", False),
    ):
        roboflow_api.cache_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key="online-key",
            response=_workflow_cache_response("unknown-version"),
        )

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        result = roboflow_api.load_cached_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key="online-key",
            workflow_version_id="123",
        )

    assert result is None


def test_offline_workflow_cache_preserves_malformed_hashed_entry(
    tmp_path: Path,
) -> None:
    """Ignore malformed fallback JSON without racing a concurrent writer."""
    # given
    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", False),
    ):
        cache_file = Path(
            roboflow_api.get_workflow_cache_file(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key="online-key",
            )
        )
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text("not-json")

    # when
    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        result = roboflow_api.load_cached_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key=None,
        )

    # then
    assert result is None
    assert cache_file.read_text() == "not-json"


@pytest.mark.parametrize(
    "malformed_config",
    [
        "not-json",
        json.dumps({"not_specification": {}}),
        json.dumps({"specification": []}),
    ],
)
def test_workflow_cache_does_not_store_malformed_inner_config(
    tmp_path: Path,
    malformed_config: str,
) -> None:
    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        cache_file = Path(
            roboflow_api.get_workflow_cache_file(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key=None,
            )
        )
        result = roboflow_api.cache_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key=None,
            response={"workflow": {"config": malformed_config}},
        )

    assert result is None
    assert not cache_file.exists()


def test_get_workflow_rejects_non_mapping_specification_without_caching(
    tmp_path: Path,
) -> None:
    malformed_response = {
        "workflow": {"config": json.dumps({"specification": ["not", "a", "mapping"]})}
    }
    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
        mock.patch.object(
            roboflow_api,
            "_get_from_url",
            return_value=malformed_response,
        ),
    ):
        cache_file = Path(
            roboflow_api.get_workflow_cache_file(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key=None,
            )
        )
        with pytest.raises(MalformedWorkflowResponseError):
            get_workflow_specification(
                api_key=None,
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                ephemeral_cache=MemoryCache(),
            )

    assert not cache_file.exists()


def test_malformed_canonical_workflow_cache_falls_back_to_hashed_entry(
    tmp_path: Path,
) -> None:
    cached_response = _workflow_cache_response("hashed-fallback")
    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", False),
    ):
        roboflow_api.cache_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key="online-key",
            response=cached_response,
        )

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        canonical_cache_file = Path(
            roboflow_api.get_workflow_cache_file(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key=None,
            )
        )
        canonical_cache_file.parent.mkdir(parents=True, exist_ok=True)
        canonical_cache_file.write_text(
            json.dumps({"workflow": {"config": "not-json"}})
        )

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "OFFLINE_MODE", True),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        result = roboflow_api.load_cached_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key=None,
        )

    assert result == cached_response
    assert canonical_cache_file.is_file()


def test_malformed_workflow_cache_reader_preserves_concurrent_replacement(
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "cache"
    valid_response = _workflow_cache_response("concurrent-replacement")

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(cache_root)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        cache_file = Path(
            roboflow_api.get_workflow_cache_file(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key=None,
            )
        )
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text("malformed-old-inode")

        def replace_during_read(_file_handle: object) -> object:
            replacement_file = cache_file.with_suffix(".replacement.json")
            replacement_file.write_text(json.dumps(valid_response))
            os.replace(replacement_file, cache_file)
            return {"malformed": True}

        with mock.patch.object(
            roboflow_api.json,
            "load",
            side_effect=replace_during_read,
        ):
            result = roboflow_api._load_workflow_response_file(str(cache_file))

    assert result is None
    assert json.loads(cache_file.read_text()) == valid_response


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO support is POSIX-only")
def test_workflow_cache_reader_rejects_fifo_without_blocking(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(cache_root)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        cache_file = Path(
            roboflow_api.get_workflow_cache_file(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key=None,
            )
        )
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        os.mkfifo(cache_file)

        result = roboflow_api._load_workflow_response_file(str(cache_file))

    assert result is None
    assert cache_file.exists()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO support is POSIX-only")
def test_json_reader_rejects_fifo_swapped_after_lstat_without_blocking(
    tmp_path: Path,
) -> None:
    cache_file = tmp_path / "cache.json"
    cache_file.write_text(json.dumps(_workflow_cache_response("cached")))
    real_lstat = os.lstat

    def lstat_then_swap_to_fifo(path: str) -> os.stat_result:
        file_status = real_lstat(path)
        Path(path).unlink()
        os.mkfifo(path)
        return file_status

    with mock.patch.object(
        roboflow_api.os,
        "lstat",
        side_effect=lstat_then_swap_to_fifo,
    ):
        with pytest.raises(OSError, match="non-regular JSON"):
            roboflow_api._read_json_regular_file_no_follow(str(cache_file))

    assert cache_file.exists()


def test_workflow_cache_rejects_symlinked_workflow_root(tmp_path: Path) -> None:
    cache_root = tmp_path / "cache"
    outside_dir = tmp_path / "outside"
    cache_root.mkdir()
    outside_dir.mkdir()
    (cache_root / "workflow").symlink_to(outside_dir, target_is_directory=True)

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(cache_root)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        with pytest.raises(ValueError, match="unsafe Workflow cache path"):
            roboflow_api.cache_workflow_response(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key=None,
                response=_workflow_cache_response("must-not-be-written"),
            )

    assert list(outside_dir.iterdir()) == []


def test_workflow_cache_rejects_aliased_workflow_root_not_reported_as_symlink(
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "cache"
    outside_dir = tmp_path / "outside"
    cache_root.mkdir()
    outside_dir.mkdir()
    (cache_root / "workflow").symlink_to(outside_dir, target_is_directory=True)

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(cache_root)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
        mock.patch.object(roboflow_api.os.path, "islink", return_value=False),
    ):
        with pytest.raises(ValueError, match="unsafe Workflow cache path"):
            roboflow_api.cache_workflow_response(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key=None,
                response=_workflow_cache_response("must-not-be-written"),
            )

    assert list(outside_dir.iterdir()) == []


def test_workflow_cache_rejects_symlink_outside_cache_root(tmp_path: Path) -> None:
    """Never read a cache symlink whose resolved target escapes the cache root."""
    # given
    cache_root = tmp_path / "cache"
    outside_file = tmp_path / "outside.json"
    outside_response = _workflow_cache_response("outside")
    outside_file.write_text(json.dumps(outside_response))
    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(cache_root)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        cache_file = Path(
            roboflow_api.get_workflow_cache_file(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key=None,
            )
        )
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.symlink_to(outside_file)

        # when
        result = roboflow_api.load_cached_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key=None,
        )

        with pytest.raises(ValueError, match="unsafe Workflow cache path"):
            roboflow_api.cache_workflow_response(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key=None,
                response=_workflow_cache_response("replacement"),
            )

    # then
    assert result is None
    assert outside_file.exists()
    assert json.loads(outside_file.read_text()) == outside_response
    assert cache_file.is_symlink()


def test_workflow_cache_delete_refuses_symlink_outside_cache_root(
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "cache"
    outside_file = tmp_path / "outside.json"
    outside_response = _workflow_cache_response("outside")
    outside_file.write_text(json.dumps(outside_response))

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(cache_root)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        cache_file = Path(
            roboflow_api.get_workflow_cache_file(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key=None,
            )
        )
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.symlink_to(outside_file)

        delete_cached_workflow_response_if_exists(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key=None,
        )

    assert outside_file.exists()
    assert json.loads(outside_file.read_text()) == outside_response
    assert cache_file.is_symlink()


def test_workflow_cache_delete_tolerates_concurrent_removal(tmp_path: Path) -> None:
    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        roboflow_api.cache_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key=None,
            response=_workflow_cache_response("cached"),
        )

        with mock.patch.object(
            roboflow_api.os,
            "remove",
            side_effect=FileNotFoundError("removed concurrently"),
        ):
            delete_cached_workflow_response_if_exists(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key=None,
            )


def test_workflow_cache_allows_mounted_symlink_cache_root(tmp_path: Path) -> None:
    real_cache_root = tmp_path / "real-cache"
    real_cache_root.mkdir()
    mounted_cache_root = tmp_path / "mounted-cache"
    mounted_cache_root.symlink_to(real_cache_root, target_is_directory=True)
    response = _workflow_cache_response("mounted-cache")

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(mounted_cache_root)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        roboflow_api.cache_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key=None,
            response=response,
        )
        cache_file = Path(
            roboflow_api.get_workflow_cache_file(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key=None,
            )
        )
        loaded_response = roboflow_api.load_cached_workflow_response(
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            api_key=None,
        )

    assert cache_file == (
        mounted_cache_root
        / "workflow"
        / "my_workspace"
        / ".canonical-v2"
        / "some_workflow.json"
    )
    assert cache_file.is_file()
    assert loaded_response == response


def test_workflow_cache_reader_closes_descriptor_when_fdopen_fails(
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "cache"
    opened_descriptors = []
    real_open = os.open

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(cache_root)),
        mock.patch.object(roboflow_api, "SINGLE_TENANT_WORKFLOW_CACHE", True),
    ):
        cache_file = Path(
            roboflow_api.get_workflow_cache_file(
                workspace_id="my_workspace",
                workflow_id="some_workflow",
                api_key=None,
            )
        )
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(_workflow_cache_response("cached")))

        def record_open(*args, **kwargs) -> int:
            descriptor = real_open(*args, **kwargs)
            opened_descriptors.append(descriptor)
            return descriptor

        with (
            mock.patch.object(roboflow_api.os, "open", side_effect=record_open),
            mock.patch.object(
                roboflow_api.os,
                "fdopen",
                side_effect=OSError("fdopen failed"),
            ),
        ):
            result = roboflow_api._load_workflow_response_file(str(cache_file))

    assert result is None
    assert len(opened_descriptors) == 1
    with pytest.raises(OSError):
        os.fstat(opened_descriptors[0])


@pytest.mark.skipif(
    os.name != "posix",
    reason="Symlink-race simulation requires POSIX symlinks",
)
def test_local_workflow_rejects_symlink_swapped_after_validation(
    tmp_path: Path,
) -> None:
    workflow_id = "local-workflow"
    cache_root = tmp_path / "cache"
    outside_file = tmp_path / "outside.json"
    outside_file.write_text(
        json.dumps(
            {"config": json.dumps({"specification": {"source": "outside-cache-root"}})}
        )
    )
    local_cache_file = (
        cache_root
        / "workflow"
        / "local"
        / f"{roboflow_api.sha256(workflow_id.encode()).hexdigest()}.json"
    )
    local_cache_file.parent.mkdir(parents=True)
    local_cache_file.write_text(
        json.dumps(
            {"config": json.dumps({"specification": {"source": "inside-cache-root"}})}
        )
    )
    real_validator = roboflow_api._validated_workflow_cache_path
    real_lstat = os.lstat
    validation_finished = False
    path_swapped = False

    def record_validation(path: str) -> str:
        nonlocal validation_finished
        validated_path = real_validator(path)
        assert validated_path is not None
        validation_finished = True
        return validated_path

    def lstat_then_swap(path: str) -> os.stat_result:
        nonlocal path_swapped
        file_status = real_lstat(path)
        if validation_finished and not path_swapped and Path(path) == local_cache_file:
            Path(path).unlink()
            Path(path).symlink_to(outside_file)
            path_swapped = True
        return file_status

    with (
        mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(cache_root)),
        mock.patch.object(
            roboflow_api,
            "_validated_workflow_cache_path",
            side_effect=record_validation,
        ),
        mock.patch.object(
            roboflow_api.os,
            "lstat",
            side_effect=lstat_then_swap,
        ),
        mock.patch.object(
            roboflow_api.os,
            "O_NOFOLLOW",
            0,
            create=True,
        ),
    ):
        with pytest.raises(FileNotFoundError):
            get_workflow_specification(
                api_key=None,
                workspace_id="local",
                workflow_id=workflow_id,
                use_cache=False,
            )

    assert outside_file.exists()
    assert local_cache_file.is_symlink()
    assert path_swapped


def test_local_workflow_rejects_symlink_outside_cache_root(tmp_path: Path) -> None:
    workflow_id = "local-workflow"
    cache_root = tmp_path / "cache"
    outside_file = tmp_path / "outside.json"
    outside_file.write_text(
        json.dumps(
            {"config": json.dumps({"specification": {"source": "outside-cache-root"}})}
        )
    )
    local_cache_file = (
        cache_root
        / "workflow"
        / "local"
        / f"{roboflow_api.sha256(workflow_id.encode()).hexdigest()}.json"
    )
    local_cache_file.parent.mkdir(parents=True)
    local_cache_file.symlink_to(outside_file)

    with mock.patch.object(roboflow_api, "MODEL_CACHE_DIR", str(cache_root)):
        with pytest.raises(FileNotFoundError):
            get_workflow_specification(
                api_key=None,
                workspace_id="local",
                workflow_id=workflow_id,
                use_cache=False,
            )

    assert outside_file.exists()
    assert local_cache_file.is_symlink()


@mock.patch.object(roboflow_api.requests, "get")
def test_get_workflow_specification_when_consecutive_request_hits_ephemeral_cache(
    get_mock: MagicMock,
) -> None:
    # given
    delete_cached_workflow_response_if_exists(
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        api_key="my_api_key",
    )
    get_mock.return_value = MagicMock(
        status_code=200,
        json=MagicMock(
            return_value={
                "workflow": {"config": json.dumps({"specification": {"some": "some"}})}
            }
        ),
    )
    ephemeral_cache = MemoryCache()
    _ = get_workflow_specification(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        ephemeral_cache=ephemeral_cache,
    )

    # when
    result = get_workflow_specification(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        ephemeral_cache=ephemeral_cache,
    )

    # then
    assert result == {
        "some": "some",
        "id": None,
    }, "Expected workflow specification to be retrieved from file"
    assert get_mock.call_count == 1, "Expected remote API to be only called once"


def test_get_workflow_specification_when_wrong_api_key_used_and_no_cache_allowed_to_be_used(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        status_code=401,
    )

    # when
    with pytest.raises(RoboflowAPINotAuthorizedError):
        _ = get_workflow_specification(
            api_key="my_api_key",
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            use_cache=False,
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_workflow_specification_when_wrong_api_key_used_and_ephemeral_cache_miss_detected(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        status_code=401,
    )

    # when
    with pytest.raises(RoboflowAPINotAuthorizedError):
        _ = get_workflow_specification(
            api_key="my_api_key",
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            ephemeral_cache=MemoryCache(),
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_workflow_specification_when_not_found_returned_and_cache_disabled(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = get_workflow_specification(
            api_key="my_api_key",
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            use_cache=False,
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_workflow_specification_when_not_found_returned_and_ephemeral_cache_miss_detected(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        status_code=404,
    )

    # when
    with pytest.raises(RoboflowAPINotNotFoundError):
        _ = get_workflow_specification(
            api_key="my_api_key",
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            ephemeral_cache=MemoryCache(),
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_workflow_specification_when_internal_error_returned_and_cache_disabled(
    requests_mock: Mocker,
    monkeypatch,
    tmp_path,
) -> None:
    # given
    monkeypatch.setattr(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path))
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        status_code=500,
    )

    # when
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        _ = get_workflow_specification(
            api_key="my_api_key",
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            use_cache=False,
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_workflow_specification_when_internal_error_returned_and_ephemeral_cache_miss_detected(
    requests_mock: Mocker,
    monkeypatch,
    tmp_path,
) -> None:
    # given
    monkeypatch.setattr(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path))
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        status_code=500,
    )
    ephemeral_cache = MemoryCache()

    # when
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        _ = get_workflow_specification(
            api_key="my_api_key",
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            ephemeral_cache=ephemeral_cache,
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")
    assert len(ephemeral_cache.cache) == 0, "Expected nothing saved to cache"


def test_get_workflow_specification_when_malformed_response_returned_and_cache_disabled(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        content=b"Not a JSON :)",
    )

    # when
    with pytest.raises(MalformedRoboflowAPIResponseError):
        _ = get_workflow_specification(
            api_key="my_api_key",
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            use_cache=False,
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_workflow_specification_when_malformed_response_returned_and_ephemeral_cache_miss_detected(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        content=b"Not a JSON :)",
    )
    ephemeral_cache = MemoryCache()

    # when
    with pytest.raises(MalformedRoboflowAPIResponseError):
        _ = get_workflow_specification(
            api_key="my_api_key",
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            ephemeral_cache=ephemeral_cache,
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")
    assert len(ephemeral_cache.cache) == 0, "Expected nothing saved to cache"


def test_get_workflow_specification_when_config_not_provided_and_cache_disabled(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        json={},
    )

    # when
    with pytest.raises(MalformedWorkflowResponseError):
        _ = get_workflow_specification(
            api_key="my_api_key",
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            use_cache=False,
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_workflow_specification_when_config_not_provided_and_ephemeral_cache_miss_detected(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        json={},
    )
    ephemeral_cache = MemoryCache()

    # when
    with pytest.raises(MalformedWorkflowResponseError):
        _ = get_workflow_specification(
            api_key="my_api_key",
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            ephemeral_cache=ephemeral_cache,
        )

    # then
    workflow_requests = [
        request
        for request in requests_mock.request_history
        if request.method == "GET"
        and "/my_workspace/workflows/some_workflow" in request.url
    ]
    assert len(workflow_requests) == 1, "Expected single workflow specification request"
    assert (
        workflow_requests[0].query == "api_key=my_api_key"
    ), "API key must be given in query"
    assert len(ephemeral_cache.cache) == 0, "Expected nothing saved to cache"


def test_get_workflow_specification_when_config_not_parsable_and_cache_disabled(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        json={"config": "Not a JSON"},
    )

    # when
    with pytest.raises(MalformedWorkflowResponseError):
        _ = get_workflow_specification(
            api_key="my_api_key",
            workspace_id="my_workspace",
            workflow_id="some_workflow",
            use_cache=False,
        )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")


def test_get_workflow_specification_when_valid_response_given_and_cache_disabled(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        json={
            "workflow": {
                "owner": "50hbxrck9m8nKykOhCEq",
                "name": "Thermal",
                "url": "thermal",
                "config": '{"specification":{"version":"1.0","inputs":[{"type":"InferenceImage","name":"image"}],"steps":[{"type":"CVModel","name":"step_1","image":"$inputs.image","model_id":"thermal dogs and people/18"}],"outputs":[{"type":"JsonField","name":"a","selector":"$steps.step_1.predictions"}]},"preset":"single-model"}',
                "id": "Har3FW34j1Rjc4p8IX4B",
            },
            "status": "ok",
        },
    )

    # when
    result = get_workflow_specification(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        use_cache=False,
    )

    # then
    _assert_request_query_seen(requests_mock, "api_key=my_api_key")
    assert result == {
        "version": "1.0",
        "inputs": [{"type": "InferenceImage", "name": "image"}],
        "steps": [
            {
                "type": "CVModel",
                "name": "step_1",
                "image": "$inputs.image",
                "model_id": "thermal dogs and people/18",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "a",
                "selector": "$steps.step_1.predictions",
            }
        ],
        "id": "Har3FW34j1Rjc4p8IX4B",
    }


def _requests_for_workflow(requests_mock: Mocker, workflow_id: str) -> List[Any]:
    """The requests this test made, ignoring anything else on the transport.

    requests_mock intercepts the whole process, and the usage collector's sender
    thread outlives whichever test first started it and posts on an interval. So
    ``call_count`` is not a count of what the test under it did, and asserting on
    it fails whenever that timer happens to land inside this test.
    """
    return [
        request
        for request in requests_mock.request_history
        if f"workflows/{workflow_id}" in request.url
    ]


def test_get_workflow_specification_when_valid_response_given_on_consecutive_requests(
    requests_mock: Mocker,
) -> None:
    # given
    workflow_request = requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        json={
            "workflow": {
                "owner": "50hbxrck9m8nKykOhCEq",
                "name": "Thermal",
                "url": "thermal",
                "config": '{"specification":{"version":"1.0","inputs":[{"type":"InferenceImage","name":"image"}],"steps":[{"type":"CVModel","name":"step_1","image":"$inputs.image","model_id":"thermal dogs and people/18"}],"outputs":[{"type":"JsonField","name":"a","selector":"$steps.step_1.predictions"}]},"preset":"single-model"}',
                "id": "Har3FW34j1Rjc4p8IX4B",
            },
            "status": "ok",
        },
    )
    ephemeral_cache = MemoryCache()

    # when
    result_1 = get_workflow_specification(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        ephemeral_cache=ephemeral_cache,
    )
    result_2 = get_workflow_specification(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        ephemeral_cache=ephemeral_cache,
    )

    # then
    workflow_requests = _requests_for_workflow(requests_mock, "some_workflow")
    assert len(workflow_requests) == 1, "Expected remote API to be called only once"
    assert (
        workflow_requests[-1].query == "api_key=my_api_key"
    ), "API key must be given in query"
    assert (
        result_1
        == result_2
        == {
            "version": "1.0",
            "inputs": [{"type": "InferenceImage", "name": "image"}],
            "steps": [
                {
                    "type": "CVModel",
                    "name": "step_1",
                    "image": "$inputs.image",
                    "model_id": "thermal dogs and people/18",
                }
            ],
            "outputs": [
                {
                    "type": "JsonField",
                    "name": "a",
                    "selector": "$steps.step_1.predictions",
                }
            ],
            "id": "Har3FW34j1Rjc4p8IX4B",
        }
    )
    assert len(ephemeral_cache.cache) == 1, "Expected cache content to appear"


def test_get_workflow_specification_with_workflow_version_id(
    requests_mock: Mocker,
) -> None:
    # given
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        json={
            "workflow": {
                "owner": "50hbxrck9m8nKykOhCEq",
                "name": "Thermal",
                "url": "thermal",
                "config": '{"specification":{"version":"1.0","inputs":[{"type":"InferenceImage","name":"image"}],"steps":[{"type":"CVModel","name":"step_1","image":"$inputs.image","model_id":"thermal dogs and people/18"}],"outputs":[{"type":"JsonField","name":"a","selector":"$steps.step_1.predictions"}]},"preset":"single-model"}',
                "id": "Har3FW34j1Rjc4p8IX4B",
            },
            "status": "ok",
        },
    )

    # when
    result = get_workflow_specification(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        workflow_version_id="1771122946631",
        use_cache=False,
    )

    # then
    workflow_requests = _requests_for_workflow(requests_mock, "some_workflow")
    assert workflow_requests, "Expected a workflow specification request"
    assert (
        "workflow_version=1771122946631" in workflow_requests[-1].query
    ), "Workflow version must be given in query"
    assert (
        "api_key=my_api_key" in workflow_requests[-1].query
    ), "API key must be given in query"
    assert result == {
        "version": "1.0",
        "inputs": [{"type": "InferenceImage", "name": "image"}],
        "steps": [
            {
                "type": "CVModel",
                "name": "step_1",
                "image": "$inputs.image",
                "model_id": "thermal dogs and people/18",
            }
        ],
        "outputs": [
            {
                "type": "JsonField",
                "name": "a",
                "selector": "$steps.step_1.predictions",
            }
        ],
        "id": "Har3FW34j1Rjc4p8IX4B",
    }


def test_get_workflow_specification_with_version_id_uses_separate_cache(
    requests_mock: Mocker,
) -> None:
    # given
    workflow_request = requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/my_workspace/workflows/some_workflow"),
        json={
            "workflow": {
                "owner": "50hbxrck9m8nKykOhCEq",
                "name": "Thermal",
                "url": "thermal",
                "config": '{"specification":{"version":"1.0","inputs":[{"type":"InferenceImage","name":"image"}],"steps":[{"type":"CVModel","name":"step_1","image":"$inputs.image","model_id":"thermal dogs and people/18"}],"outputs":[{"type":"JsonField","name":"a","selector":"$steps.step_1.predictions"}]},"preset":"single-model"}',
                "id": "Har3FW34j1Rjc4p8IX4B",
            },
            "status": "ok",
        },
    )
    ephemeral_cache = MemoryCache()

    # when - first call without version
    get_workflow_specification(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        ephemeral_cache=ephemeral_cache,
    )
    # second call with version - should NOT hit cache (different key)
    get_workflow_specification(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        workflow_version_id="1771122946631",
        ephemeral_cache=ephemeral_cache,
    )

    # then
    assert (
        len(_requests_for_workflow(requests_mock, "some_workflow")) == 2
    ), "Expected two API calls since versioned and unversioned use separate cache keys"
    assert len(ephemeral_cache.cache) == 2, "Expected two cache entries"


@mock.patch.object(roboflow_api, "ROBOFLOW_API_EXTRA_HEADERS", None)
def test_build_roboflow_api_headers_when_no_extra_headers() -> None:
    # when
    result = build_roboflow_api_headers()

    # then
    assert result == {
        roboflow_api.ROBOFLOW_INFERENCE_VERSION_HEADER: __version__,
        roboflow_api.ALLOW_CHUNKED_RESPONSE_HEADER: "true",
    }


@mock.patch.object(roboflow_api, "ROBOFLOW_API_EXTRA_HEADERS", None)
def test_build_roboflow_api_headers_when_no_extra_headers_but_explicit_headers_given() -> (
    None
):
    # when
    result = build_roboflow_api_headers(explicit_headers={"my": "header"})

    # then
    assert result == {
        "my": "header",
        roboflow_api.ROBOFLOW_INFERENCE_VERSION_HEADER: __version__,
        roboflow_api.ALLOW_CHUNKED_RESPONSE_HEADER: "true",
    }, "Expected to preserve explicit header and inject version"


@mock.patch.object(
    roboflow_api,
    "ROBOFLOW_API_EXTRA_HEADERS",
    json.dumps({"extra": "header", "another": "extra"}),
)
def test_build_roboflow_api_headers_when_extra_headers_given() -> None:
    # when
    result = build_roboflow_api_headers()

    # then
    assert result == {
        "extra": "header",
        "another": "extra",
        roboflow_api.ROBOFLOW_INFERENCE_VERSION_HEADER: __version__,
        roboflow_api.ALLOW_CHUNKED_RESPONSE_HEADER: "true",
    }, "Expected extra headers to be decoded"


@mock.patch.object(
    roboflow_api,
    "ROBOFLOW_API_EXTRA_HEADERS",
    json.dumps({"extra": "header", "another": "extra"}),
)
def test_build_roboflow_api_headers_when_extra_headers_given_and_explicit_headers_present() -> (
    None
):
    # when
    result = build_roboflow_api_headers(explicit_headers={"my": "header"})

    # then
    assert result == {
        "my": "header",
        "extra": "header",
        "another": "extra",
        roboflow_api.ROBOFLOW_INFERENCE_VERSION_HEADER: __version__,
        roboflow_api.ALLOW_CHUNKED_RESPONSE_HEADER: "true",
    }, "Expected extra headers to be decoded and shipped along with explicit headers"


@mock.patch.object(roboflow_api, "ROBOFLOW_API_EXTRA_HEADERS", "For sure not a JSON :)")
def test_build_roboflow_api_headers_when_extra_headers_given_as_invalid_json() -> None:
    # when
    result = build_roboflow_api_headers(explicit_headers={"my": "header"})

    # then
    assert result == {
        "my": "header",
        roboflow_api.ROBOFLOW_INFERENCE_VERSION_HEADER: __version__,
        roboflow_api.ALLOW_CHUNKED_RESPONSE_HEADER: "true",
    }, "Expected extra headers to be decoded and shipped along with explicit headers"


@mock.patch.object(
    roboflow_api,
    "ROBOFLOW_API_EXTRA_HEADERS",
    json.dumps({"extra": "header", "another": "extra"}),
)
def test_build_roboflow_api_headers_when_extra_headers_given_and_explicit_headers_collide_with_extras() -> (
    None
):
    # when
    result = build_roboflow_api_headers(
        explicit_headers={
            "extra": "explicit-is-better",
            "my": "header",
        }
    )

    # then
    assert result == {
        "another": "extra",
        "extra": "explicit-is-better",
        "my": "header",
        roboflow_api.ROBOFLOW_INFERENCE_VERSION_HEADER: __version__,
        roboflow_api.ALLOW_CHUNKED_RESPONSE_HEADER: "true",
    }, "Expected extra headers to be decoded and explicit header to override implicit one while keeping version header"


def test_build_roboflow_api_headers_always_sets_version_header() -> None:
    # when
    result = build_roboflow_api_headers(
        explicit_headers={
            roboflow_api.ROBOFLOW_INFERENCE_VERSION_HEADER: "should-be-overwritten",
            "custom": "value",
        }
    )

    # then
    assert result[roboflow_api.ROBOFLOW_INFERENCE_VERSION_HEADER] == __version__
    assert result[roboflow_api.ALLOW_CHUNKED_RESPONSE_HEADER] == "true"
    assert result["custom"] == "value"


@pytest.mark.parametrize(
    "endpoint",
    [
        "inferenceproxy/seg-preview",
        "inferenceproxy/sam3-pvs",
        "",
        "apiproxy/google_vision_ocr",
        "apiproxy/openai/decisions",
    ],
)
def test_workflow_grant_authenticates_direct_platform_calls(
    monkeypatch, requests_mock, endpoint
):
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", " internal ")
    requests_mock.register_uri(ANY, ANY, json={"workspace": "owner"})
    if endpoint:
        post_to_roboflow_api(endpoint, "wfgr_scoped")
    else:
        assert get_roboflow_workspace("wfgr_scoped") == "owner"
    request = requests_mock.last_request
    assert "wfgr_" not in request.url
    assert request.headers["Authorization"] == "Bearer wfgr_scoped"
    assert request.headers[roboflow_api.INTERNAL_SERVICE_SECRET_HEADER] == "internal"

    if endpoint:
        post_to_roboflow_api(endpoint, "ordinary")
    else:
        assert get_roboflow_workspace("ordinary") == "owner"
    ordinary = requests_mock.last_request
    assert ordinary.qs["api_key"] == ["ordinary"]
    assert "Authorization" not in ordinary.headers
    assert roboflow_api.INTERNAL_SERVICE_SECRET_HEADER not in ordinary.headers


def test_workspace_cache_only_reuses_ordinary_keys(monkeypatch, requests_mock):
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "internal")
    requests_mock.register_uri(ANY, ANY, json={"workspace": "owner"})

    for _ in range(2):
        assert get_roboflow_workspace("regular-cache-check") == "owner"
    assert requests_mock.call_count == 1
    for _ in range(2):
        assert get_roboflow_workspace("wfgr_cache_check") == "owner"
    assert requests_mock.call_count == 3


def test_workflow_grant_refuses_lora_before_cache_or_request(
    monkeypatch, requests_mock
):
    monkeypatch.setattr(roboflow_api, "MODELS_CACHE_AUTH_ENABLED", False)
    with pytest.raises(roboflow_api.RoboflowAPINotAuthorizedError):
        roboflow_api.get_roboflow_base_lora("wfgr_lora", "repo", "revision", "device")
    assert not requests_mock.called


@pytest.mark.parametrize(
    "endpoint",
    [
        "inferenceproxy/seg-preview",
        "inferenceproxy/sam3-pvs",
        "",
        "apiproxy/google_vision_ocr",
    ],
)
def test_workflow_grant_rejects_redirects(monkeypatch, requests_mock, endpoint):
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "internal")
    requests_mock.register_uri(
        ANY,
        ANY,
        status_code=307,
        headers={"Location": "https://other.example/"},
        json={"workspace": "other"},
    )
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        if endpoint:
            post_to_roboflow_api(endpoint, "wfgr_redirect")
        else:
            get_roboflow_workspace("wfgr_redirect")
    assert requests_mock.call_count == 1


@pytest.mark.parametrize(
    "settings",
    [
        {
            "API_BASE_URL": "http://api.example",
            "API_PROXY_BASE_URL": "http://api.example",
        },
        {"ROBOFLOW_API_VERIFY_SSL": False},
        {"API_PROXY_BASE_URL": "https://api.example.other.example"},
        {"ROBOFLOW_INTERNAL_SERVICE_SECRET": "bad\nvalue"},
        {"ROBOFLOW_INTERNAL_SERVICE_SECRET": ""},
    ],
)
def test_workflow_grant_refuses_untrusted_platform_request(
    monkeypatch, requests_mock, settings
):
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "internal")
    for key, value in settings.items():
        monkeypatch.setattr(roboflow_api, key, value)
    with pytest.raises(RoboflowAPIConnectionError):
        post_to_roboflow_api("apiproxy/openai/decisions", "wfgr_denied")
    assert not requests_mock.called


def test_workflow_grant_never_uses_gateway_or_other_origins(monkeypatch, requests_mock):
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "internal")
    monkeypatch.setattr(
        roboflow_api, "INTERNAL_WEIGHTS_URL_SUFFIX", "https://other.example/"
    )
    with pytest.raises(RoboflowAPIConnectionError):
        get_roboflow_model_data("wfgr_blocked", "sample/1", "ort", "device")
    monkeypatch.setattr(url_utils, "SECURE_GATEWAY", "https://gateway.example")
    with pytest.raises(RoboflowAPIConnectionError):
        post_to_roboflow_api("apiproxy/google_vision_ocr", "wfgr_blocked")
    with pytest.raises(RoboflowAPIConnectionError):
        get_roboflow_workspace("wfgr_blocked")
    assert not requests_mock.called


@pytest.mark.parametrize(
    "endpoint,params",
    [
        ("apiproxy/email", None),
        ("apiproxy/openai", [("api_key", "other")]),
        ("apiproxy/openai/../email", None),
    ],
)
def test_workflow_grant_rejects_unapproved_or_ambiguous_posts(
    monkeypatch, requests_mock, endpoint, params
):
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "internal")
    with pytest.raises(RoboflowAPIConnectionError):
        post_to_roboflow_api(endpoint, "wfgr_denied", params=params)
    assert not requests_mock.called


@pytest.mark.parametrize("suffix", ["", "serverless"])
@pytest.mark.parametrize("route", ["ort", "core_model", "getWeights", "stat"])
def test_workflow_model_grants_never_share_cached_responses(
    monkeypatch, requests_mock, route, suffix
):
    monkeypatch.setattr(roboflow_api, "INTERNAL_WEIGHTS_URL_SUFFIX", suffix)
    monkeypatch.setattr(roboflow_api, "MODELS_CACHE_AUTH_ENABLED", False)
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "internal")
    cache = MagicMock()
    monkeypatch.setattr(roboflow_api, "cache", cache)
    payload = {"modelMetadata": {"modelArchitecture": "test", "taskType": "test"}}
    requests_mock.get(ANY, [{"json": payload}, {"status_code": 401}])

    def read(key):
        if route == "stat":
            return get_model_metadata_from_inference_models_registry(key, "sample/1")
        if route == "getWeights":
            return roboflow_api.get_roboflow_instant_model_data(key, "sample")
        return get_roboflow_model_data(key, "sample/1", route, "device")

    read("wfgr_saved")
    with pytest.raises(RoboflowAPINotAuthorizedError):
        read("wfgr_other")
    cache.get.assert_not_called()
    cache.set.assert_not_called()
    assert requests_mock.call_count == 2
    for request, key in zip(
        requests_mock.request_history, ("wfgr_saved", "wfgr_other")
    ):
        assert "wfgr_" not in request.url
        assert request.headers["Authorization"] == f"Bearer {key}"
        assert (
            request.headers[roboflow_api.INTERNAL_SERVICE_SECRET_HEADER] == "internal"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("authorized", [True, False])
async def test_only_approved_dispatches_carry_grant_expiry(monkeypatch, authorized):
    from inference.core.interfaces.http.workflow_dispatch import WorkflowDispatch

    monkeypatch.setattr(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "internal")
    expiry = int(time.time()) + 120
    payload = {
        "workspace": "owner",
        "workspaceId": "id",
        "underCap": True,
        "workflowGrant": {
            "workflowId": "a" if authorized else "other",
            "operation": "stream",
            "expiresAt": expiry,
        },
    }
    with aioresponses() as issuer:
        issuer.get(
            f"{API_BASE_URL}/serverless/usage-check?nocache=true", payload=payload
        )
        result = await roboflow_api.get_workflow_dispatch_authorization(
            WorkflowDispatch("wfgr_scoped", "a", "stream")
        )
    assert result.status_code == (200 if authorized else 401)
    assert result.grant_expires_at == (expiry if authorized else None)


def test_post_to_roboflow_api_uses_api_base_url_by_default_for_api_proxy(
    requests_mock: Mocker,
) -> None:
    requests_mock.post(
        url=wrap_url(f"{API_BASE_URL}/apiproxy/openai?api_key=my_api_key"),
        json={"status": "ok"},
    )

    result = post_to_roboflow_api(
        endpoint="apiproxy/openai",
        api_key="my_api_key",
        payload={"prompt": "hello"},
    )

    assert result == {"status": "ok"}
    assert requests_mock.last_request.url == wrap_url(
        f"{API_BASE_URL}/apiproxy/openai?api_key=my_api_key"
    )


@mock.patch.object(
    roboflow_api,
    "API_PROXY_BASE_URL",
    "https://heavy-v2-api-li37nwjfaq-uc.a.run.app/",
)
def test_post_to_roboflow_api_uses_api_proxy_base_url_for_api_proxy_endpoint(
    requests_mock: Mocker,
) -> None:
    expected_url = wrap_url(
        "https://heavy-v2-api-li37nwjfaq-uc.a.run.app/apiproxy/openai"
        "?api_key=my_api_key&nocache=true"
    )
    requests_mock.post(url=expected_url, json={"status": "ok"})

    result = post_to_roboflow_api(
        endpoint="/apiproxy/openai",
        api_key="my_api_key",
        payload={"prompt": "hello"},
        params=[("nocache", "true")],
    )

    assert result == {"status": "ok"}
    assert requests_mock.last_request.url == expected_url


@mock.patch.object(
    roboflow_api,
    "API_PROXY_BASE_URL",
    "https://heavy-v2-api-li37nwjfaq-uc.a.run.app",
)
def test_post_to_roboflow_api_does_not_use_api_proxy_base_url_for_other_endpoints(
    requests_mock: Mocker,
) -> None:
    expected_url = wrap_url(f"{API_BASE_URL}/some/endpoint?api_key=my_api_key")
    requests_mock.post(url=expected_url, json={"status": "ok"})

    result = post_to_roboflow_api(
        endpoint="some/endpoint",
        api_key="my_api_key",
        payload={"prompt": "hello"},
    )

    assert result == {"status": "ok"}
    assert requests_mock.last_request.url == expected_url


@mock.patch.object(roboflow_api, "ROBOFLOW_API_REQUEST_TIMEOUT", 120)
@mock.patch.object(roboflow_api, "ROBOFLOW_API_PROXY_REQUEST_TIMEOUT", 330)
@pytest.mark.parametrize(
    "endpoint, expected_timeout, expected_client_timeout_header",
    [
        ("apiproxy/gemini/gemini-4-carbon", 330, "330"),
        ("/api-proxy/openai/", 330, "330"),
        ("apiproxy", 330, "330"),
        ("some/endpoint", 120, None),
        ("apiproxyfoo", 120, None),
        ("x/apiproxy/y", 120, None),
    ],
)
def test_post_to_roboflow_api_waits_and_declares_the_api_proxy_timeout(
    requests_mock: Mocker,
    endpoint: str,
    expected_timeout: int,
    expected_client_timeout_header: Optional[str],
) -> None:
    requests_mock.post(ANY, json={"status": "ok"})

    post_to_roboflow_api(endpoint=endpoint, api_key="my_api_key")

    assert requests_mock.last_request.timeout == expected_timeout
    assert (
        requests_mock.last_request.headers.get("X-Roboflow-Client-Timeout")
        == expected_client_timeout_header
    )


@mock.patch.object(roboflow_api, "ROBOFLOW_API_PROXY_REQUEST_TIMEOUT", 330)
@pytest.mark.parametrize(
    "extra_headers",
    [
        {"X-Roboflow-Client-Timeout": "10", "x-roboflow-client-timeout": "20"},
        {"x-roboflow-client-timeout": "20", "X-Roboflow-Client-Timeout": "10"},
    ],
)
def test_post_to_roboflow_api_sends_one_client_timeout_whatever_the_extra_headers(
    requests_mock: Mocker,
    extra_headers: Dict[str, str],
) -> None:
    requests_mock.post(ANY, json={"status": "ok"})

    with mock.patch.object(
        roboflow_api,
        "ROBOFLOW_API_EXTRA_HEADERS",
        json.dumps({**extra_headers, "x-allow-chunked": "false", "X-Other": "kept"}),
    ):
        post_to_roboflow_api(endpoint="apiproxy/gemini", api_key="my_api_key")

    sent_headers = requests_mock.last_request.headers
    client_timeouts = [
        value
        for name, value in sent_headers.items()
        if name.lower() == "x-roboflow-client-timeout"
    ]
    assert client_timeouts == ["330"]
    assert sent_headers["X-Allow-Chunked"] == "true"
    assert sent_headers["X-Other"] == "kept"


def test_build_roboflow_api_headers_drops_every_spelling_of_an_explicit_header() -> (
    None
):
    with mock.patch.object(
        roboflow_api,
        "ROBOFLOW_API_EXTRA_HEADERS",
        json.dumps(
            {
                "x-roboflow-client-timeout": "20",
                "X-ROBOFLOW-INFERENCE-VERSION": "extra",
                "X-Other": "kept",
            }
        ),
    ):
        headers = roboflow_api.build_roboflow_api_headers(
            explicit_headers={"X-Roboflow-Client-Timeout": "330"}
        )

    assert headers == {
        "X-Other": "kept",
        "X-Roboflow-Client-Timeout": "330",
        roboflow_api.ROBOFLOW_INFERENCE_VERSION_HEADER: roboflow_api.__version__,
        roboflow_api.ALLOW_CHUNKED_RESPONSE_HEADER: "true",
    }


@mock.patch.object(roboflow_api, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", False)
@mock.patch.object(roboflow_api, "TRANSIENT_ROBOFLOW_API_ERRORS", set())
def test_get_from_url_when_no_retires_possible(
    requests_mock: Mocker,
) -> None:
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/some"),
        json={
            "status": "fail",
        },
        status_code=500,
    )

    # when
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        _ = get_from_url(url=wrap_url(f"{API_BASE_URL}/some"), json_response=True)


@pytest.mark.parametrize("retry_connections", [False, True])
def test_get_from_url_retries_interrupted_body(
    requests_mock: Mocker, monkeypatch, retry_connections: bool
) -> None:
    monkeypatch.setattr(
        roboflow_api, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", retry_connections
    )
    monkeypatch.setattr(roboflow_api, "MD5_VERIFICATION_ENABLED", False)
    url = wrap_url(f"{API_BASE_URL}/weights")
    requests_mock.get(
        url,
        response_list=[
            {"exc": requests.exceptions.ChunkedEncodingError("incomplete body")},
            {"content": b"complete weights"},
        ],
    )

    response = get_from_url(url, json_response=False)

    assert response.content == b"complete weights"
    assert requests_mock.call_count == 2


def test_get_from_url_stops_retrying_interrupted_body(
    requests_mock: Mocker, monkeypatch
) -> None:
    monkeypatch.setattr(roboflow_api, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", False)
    url = wrap_url(f"{API_BASE_URL}/weights")
    requests_mock.get(
        url, exc=requests.exceptions.ChunkedEncodingError("incomplete body")
    )

    with pytest.raises(requests.exceptions.ChunkedEncodingError):
        get_from_url(url, json_response=False)

    assert (
        requests_mock.call_count == roboflow_api.TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES
    )


@mock.patch.object(roboflow_api, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", True)
@mock.patch.object(roboflow_api, "TRANSIENT_ROBOFLOW_API_ERRORS", {503})
def test_get_from_url_when_retires_possible(
    requests_mock: Mocker,
) -> None:
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/some"),
        response_list=[
            {"json": {"status": "fail"}, "status_code": 503},
            {"json": {"status": "ok"}, "status_code": 200},
        ],
    )

    # when
    result = get_from_url(url=wrap_url(f"{API_BASE_URL}/some"), json_response=True)

    # then
    assert result == {"status": "ok"}


@mock.patch.object(roboflow_api, "TRANSIENT_ROBOFLOW_API_ERRORS_RETRIES", 1)
@mock.patch.object(roboflow_api, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", True)
@mock.patch.object(roboflow_api, "TRANSIENT_ROBOFLOW_API_ERRORS", {503})
def test_get_from_url_when_retires_possible_but_given_up(
    requests_mock: Mocker,
) -> None:
    requests_mock.get(
        url=wrap_url(f"{API_BASE_URL}/some"),
        response_list=[
            {"json": {"status": "fail"}, "status_code": 503},
            {"json": {"status": "fail"}, "status_code": 503},
        ],
    )

    # when
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError):
        _ = get_from_url(url=wrap_url(f"{API_BASE_URL}/some"), json_response=True)


@mock.patch.object(roboflow_api, "MD5_VERIFICATION_ENABLED", True)
@mock.patch.object(roboflow_api, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", False)
@mock.patch.object(roboflow_api, "TRANSIENT_ROBOFLOW_API_ERRORS", set())
def test_get_from_url_when_md5_verification_enabled_but_x_goog_hash_header_missing(
    requests_mock: Mocker,
) -> None:
    request_url = wrap_url(f"{API_BASE_URL}/some")
    requests_mock.get(
        url=request_url,
        json={"status": "ok"},
        status_code=200,
        headers={},
    )

    with mock.patch.object(roboflow_api, "logger") as logger_mock:
        result = get_from_url(url=request_url, json_response=True)

    assert result == {"status": "ok"}
    logger_mock.warning.assert_called_once()
    call_args = logger_mock.warning.call_args[0][0]
    assert "x-goog-hash" in call_args
    assert request_url in call_args


@mock.patch.object(roboflow_api, "MD5_VERIFICATION_ENABLED", True)
@mock.patch.object(roboflow_api, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", False)
@mock.patch.object(roboflow_api, "TRANSIENT_ROBOFLOW_API_ERRORS", set())
def test_get_from_url_when_md5_verification_enabled_but_x_goog_hash_missing_does_not_log_api_key(
    requests_mock: Mocker,
) -> None:
    secret_api_key = "my-secret-api-key-12345"
    request_url = wrap_url(f"{API_BASE_URL}/some?api_key={secret_api_key}")
    requests_mock.get(
        url=request_url,
        json={"status": "ok"},
        status_code=200,
        headers={},
    )

    with mock.patch.object(roboflow_api, "logger") as logger_mock:
        get_from_url(url=request_url, json_response=True)

    logged_message = logger_mock.warning.call_args[0][0]
    assert secret_api_key not in logged_message
    assert "x-goog-hash" in logged_message
    assert "/some" in logged_message  # URL path logged without query params


@mock.patch.object(roboflow_api, "MD5_VERIFICATION_ENABLED", True)
@mock.patch.object(roboflow_api, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", False)
@mock.patch.object(roboflow_api, "TRANSIENT_ROBOFLOW_API_ERRORS", set())
def test_get_from_url_when_md5_verification_enabled_but_x_goog_hash_has_no_md5_part(
    requests_mock: Mocker,
) -> None:
    request_url = wrap_url(f"{API_BASE_URL}/some")
    header_value = "crc32c=abc123"
    requests_mock.get(
        url=request_url,
        json={"status": "ok"},
        status_code=200,
        headers={"x-goog-hash": header_value},
    )

    with mock.patch.object(roboflow_api, "logger") as logger_mock:
        result = get_from_url(url=request_url, json_response=True)

    assert result == {"status": "ok"}
    logger_mock.warning.assert_called_once()
    logged_message = logger_mock.warning.call_args[0][0]
    assert "no md5= part" in logged_message
    assert "/some" in logged_message


@mock.patch.object(roboflow_api, "MD5_VERIFICATION_ENABLED", True)
@mock.patch.object(roboflow_api, "RETRY_CONNECTION_ERRORS_TO_ROBOFLOW_API", False)
@mock.patch.object(roboflow_api, "TRANSIENT_ROBOFLOW_API_ERRORS", set())
def test_get_from_url_when_md5_verification_enabled_but_md5_part_is_invalid_base64(
    requests_mock: Mocker,
) -> None:
    request_url = wrap_url(f"{API_BASE_URL}/some")
    requests_mock.get(
        url=request_url,
        json={"status": "ok"},
        status_code=200,
        headers={"x-goog-hash": "md5=!!!invalid-base64!!!"},
    )

    with pytest.raises(RoboflowAPIUnsuccessfulRequestError) as exc_info:
        get_from_url(url=request_url, json_response=True)

    assert "not valid base64" in str(exc_info.value)
    assert exc_info.value.__cause__ is not None


@mock.patch.object(roboflow_api.requests, "get")
def test_get_workflow_specification_falls_back_to_cache_on_timeout(
    get_mock: MagicMock,
) -> None:
    # given - populate the file cache with a successful call first
    delete_cached_workflow_response_if_exists(
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        api_key="my_api_key",
    )
    get_mock.return_value = MagicMock(
        status_code=200,
        json=MagicMock(
            return_value={
                "workflow": {
                    "config": json.dumps({"specification": {"timeout": "fallback"}})
                }
            }
        ),
    )
    _ = get_workflow_specification(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        ephemeral_cache=MemoryCache(),
    )
    get_mock.side_effect = requests.exceptions.Timeout()

    # when
    result = get_workflow_specification(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        ephemeral_cache=MemoryCache(),
    )

    # then
    assert result == {
        "timeout": "fallback",
        "id": None,
    }, "Expected workflow specification to be retrieved from file cache on Timeout"


@mock.patch.object(roboflow_api.requests, "get")
def test_get_workflow_specification_raises_timeout_when_no_cache(
    get_mock: MagicMock,
) -> None:
    # given - no cached file exists
    delete_cached_workflow_response_if_exists(
        workspace_id="my_workspace",
        workflow_id="timeout_no_cache_workflow",
        api_key="my_api_key",
    )
    get_mock.side_effect = requests.exceptions.Timeout()

    # when
    with pytest.raises(RoboflowAPITimeoutError):
        _ = get_workflow_specification(
            api_key="my_api_key",
            workspace_id="my_workspace",
            workflow_id="timeout_no_cache_workflow",
            use_cache=False,
        )


@pytest.mark.parametrize("status_code", [500, 502, 503, 504])
@pytest.mark.parametrize("retried", [False, True])
def test_workflow_file_cache_survives_server_errors(
    monkeypatch, tmp_path, status_code, retried
) -> None:
    monkeypatch.setattr(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(roboflow_api, "USE_FILE_CACHE_FOR_WORKFLOWS_DEFINITIONS", True)
    response = requests.Response()
    response.status_code = status_code
    error = requests.exceptions.HTTPError(response=response)
    if retried:
        error = RetryRequestError(message="Retries exhausted", inner_error=error)
    fetch = MagicMock(
        side_effect=[
            {"workflow": {"config": json.dumps({"specification": {"steps": []}})}},
            error,
        ]
    )
    monkeypatch.setattr(roboflow_api, "_get_from_url", fetch)
    params = dict(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        workflow_version_id="pinned-version",
        use_cache=False,
    )
    expected = get_workflow_specification(**params)

    result = get_workflow_specification(**params)

    assert result == expected
    assert fetch.call_count == 2


@pytest.mark.parametrize("status_code", [401, 403, 404, 429, 500, 503])
@pytest.mark.parametrize("has_cache", [False, True])
def test_workflow_server_error_fallback_preserves_other_failures(
    monkeypatch, tmp_path, status_code, has_cache
) -> None:
    monkeypatch.setattr(roboflow_api, "MODEL_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(roboflow_api, "USE_FILE_CACHE_FOR_WORKFLOWS_DEFINITIONS", True)
    params = dict(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="some_workflow",
        use_cache=False,
    )
    fetch = MagicMock(
        return_value={"workflow": {"config": json.dumps({"specification": {}})}}
    )
    monkeypatch.setattr(roboflow_api, "_get_from_url", fetch)
    if has_cache:
        get_workflow_specification(**params)

    response = requests.Response()
    response.status_code = status_code
    fetch.side_effect = requests.exceptions.HTTPError(response=response)
    # A cached workflow must not bypass an authorization/resource error, and a
    # missing cache must preserve a server error. Disabled file caching also
    # preserves server errors even when an older cache entry exists.
    if status_code >= 500 and has_cache:
        monkeypatch.setattr(
            roboflow_api, "USE_FILE_CACHE_FOR_WORKFLOWS_DEFINITIONS", False
        )
    with pytest.raises(RoboflowAPIUnsuccessfulRequestError) as exc_info:
        get_workflow_specification(**params)

    assert isinstance(exc_info.value.__cause__, requests.exceptions.HTTPError)
    assert exc_info.value.__cause__.response.status_code == status_code


@mock.patch.object(roboflow_api.requests, "get")
def test_get_workflow_specification_falls_back_to_api_when_ephemeral_cache_get_fails(
    get_mock: MagicMock,
) -> None:
    # Previously redis connection error would bubble up and look like a Roboflow API outage
    # this was because redis.exceptions.ConnectionError subclasses builtin ConnectionError,
    # which wrap_roboflow_api_errors would map to RoboflowAPIConnectionError if it
    # escaped the ephemeral cache layer.

    # given
    delete_cached_workflow_response_if_exists(
        workspace_id="my_workspace",
        workflow_id="cache_unavailable_workflow",
        api_key="my_api_key",
    )
    get_mock.return_value = MagicMock(
        status_code=200,
        json=MagicMock(
            return_value={
                "workflow": {
                    "config": json.dumps(
                        {"specification": {"from": "api_after_cache_failure"}}
                    )
                }
            }
        ),
    )
    ephemeral_cache = MagicMock()
    ephemeral_cache.get.side_effect = RedisConnectionError("Dragonfly unreachable")

    # when
    result = get_workflow_specification(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="cache_unavailable_workflow",
        ephemeral_cache=ephemeral_cache,
    )

    # then
    assert result == {
        "from": "api_after_cache_failure",
        "id": None,
    }
    assert get_mock.call_count == 1


@mock.patch.object(roboflow_api.requests, "get")
def test_get_workflow_specification_returns_when_ephemeral_cache_set_fails(
    get_mock: MagicMock,
) -> None:
    # given
    delete_cached_workflow_response_if_exists(
        workspace_id="my_workspace",
        workflow_id="cache_set_failure_workflow",
        api_key="my_api_key",
    )
    get_mock.return_value = MagicMock(
        status_code=200,
        json=MagicMock(
            return_value={
                "workflow": {
                    "config": json.dumps(
                        {"specification": {"from": "api_despite_cache_set_failure"}}
                    )
                }
            }
        ),
    )
    ephemeral_cache = MagicMock()
    ephemeral_cache.get.return_value = None
    ephemeral_cache.set.side_effect = RedisTimeoutError("Dragonfly write timeout")

    # when
    result = get_workflow_specification(
        api_key="my_api_key",
        workspace_id="my_workspace",
        workflow_id="cache_set_failure_workflow",
        ephemeral_cache=ephemeral_cache,
    )

    # then
    assert result == {
        "from": "api_despite_cache_set_failure",
        "id": None,
    }
    assert get_mock.call_count == 1


# --- LICENSE_SERVER / wrap_url proxy tests ---
# These verify that all API calls route through the license server proxy
# when LICENSE_SERVER is configured (air-gapped deployment support).

SECURE_GATEWAY_HOST = "gateway.local"
PROXY_PREFIX = f"https://{SECURE_GATEWAY_HOST}/proxy?url="


@mock.patch.object(url_utils, "SECURE_GATEWAY", SECURE_GATEWAY_HOST)
@pytest.mark.asyncio
async def test_get_roboflow_workspace_async_routes_through_secure_gateway() -> None:
    """When LICENSE_SERVER is set, async workspace lookup goes through the proxy."""
    expected_proxy_url = wrap_url(f"{API_BASE_URL}/?api_key=my_api_key&nocache=true")
    assert expected_proxy_url.startswith(PROXY_PREFIX)

    with aioresponses() as request_mock:
        request_mock.get(
            expected_proxy_url,
            payload={"workspace": "my_workspace"},
        )

        result = await get_roboflow_workspace_async(api_key="my_api_key")

        assert result == "my_workspace"
        # Verify the request went to the proxy URL, not directly to API_BASE_URL
        called_urls = [str(k[1]) for k in request_mock.requests.keys()]
        assert any(
            PROXY_PREFIX in u for u in called_urls
        ), f"Expected request through proxy ({PROXY_PREFIX}), got: {called_urls}"


@mock.patch.object(url_utils, "SECURE_GATEWAY", SECURE_GATEWAY_HOST)
@pytest.mark.asyncio
async def test_get_serverless_usage_check_async_routes_through_secure_gateway() -> None:
    """When LICENSE_SERVER is set, async usage check goes through the proxy."""
    expected_proxy_url = wrap_url(
        f"{API_BASE_URL}/serverless/usage-check?api_key=my_api_key&nocache=true"
    )
    assert expected_proxy_url.startswith(PROXY_PREFIX)

    with aioresponses() as request_mock:
        request_mock.get(
            expected_proxy_url,
            payload={
                "workspace": "my-workspace",
                "workspaceId": "ws-id",
                "underCap": True,
            },
        )

        result = await get_serverless_usage_check_async(api_key="my_api_key")

        assert result.status_code == 200
        assert result.workspace_id == "my-workspace"
        assert result.workspace_db_id == "ws-id"
        called_urls = [str(k[1]) for k in request_mock.requests.keys()]
        assert any(
            PROXY_PREFIX in u for u in called_urls
        ), f"Expected request through proxy ({PROXY_PREFIX}), got: {called_urls}"


USAGE_CHECK_PAYLOAD = {
    "workspace": "my-workspace",
    "workspaceId": "ws-id",
    "underCap": True,
}


async def _sent_key_check(path: str, call, payload: dict) -> tuple:
    url = wrap_url(f"{API_BASE_URL}{path}?api_key=my_api_key&nocache=true")
    with aioresponses() as request_mock:
        request_mock.get(url, payload=payload)
        await call(api_key="my_api_key")
        ((request,),) = request_mock.requests.values()
    headers = {name.lower(): value for name, value in request.kwargs["headers"].items()}
    return headers, request.kwargs["allow_redirects"]


@mock.patch.object(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "s3cret")
@pytest.mark.asyncio
async def test_get_roboflow_workspace_async_sends_internal_service_secret() -> None:
    headers, allow_redirects = await _sent_key_check(
        "/", get_roboflow_workspace_async, {"workspace": "my-workspace"}
    )

    assert headers["x-roboflow-internal-service-secret"] == "s3cret"
    assert allow_redirects is False


@mock.patch.object(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "s3cret")
@pytest.mark.asyncio
async def test_get_serverless_usage_check_async_sends_internal_service_secret() -> None:
    headers, allow_redirects = await _sent_key_check(
        "/serverless/usage-check",
        get_serverless_usage_check_async,
        USAGE_CHECK_PAYLOAD,
    )

    assert headers["x-roboflow-internal-service-secret"] == "s3cret"
    assert allow_redirects is False


@mock.patch.object(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", None)
@pytest.mark.asyncio
async def test_get_serverless_usage_check_async_without_secret_sends_no_secret() -> (
    None
):
    headers, allow_redirects = await _sent_key_check(
        "/serverless/usage-check",
        get_serverless_usage_check_async,
        USAGE_CHECK_PAYLOAD,
    )

    assert "x-roboflow-internal-service-secret" not in headers
    assert allow_redirects is True


@mock.patch.object(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "s3cret")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,call",
    [
        ("/", get_roboflow_workspace_async),
        ("/serverless/usage-check", get_serverless_usage_check_async),
    ],
)
async def test_key_check_redirect_raises_without_the_url(path, call) -> None:
    url = f"{API_BASE_URL}{path}?api_key=my_api_key&nocache=true"
    with aioresponses() as request_mock:
        request_mock.get(
            url,
            status=301,
            headers={"Location": "https://elsewhere.example/"},
            body="<html>moved</html>",
            content_type="text/html",
        )
        with pytest.raises(RoboflowAPIUnsuccessfulRequestError) as error:
            await call(api_key="my_api_key")

    assert "301" in str(error.value)
    assert "my_api_key" not in str(error.value)


@mock.patch.object(url_utils, "SECURE_GATEWAY", SECURE_GATEWAY_HOST)
@mock.patch.object(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "s3cret")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,call,payload",
    [
        ("/", get_roboflow_workspace_async, {"workspace": "my-workspace"}),
        (
            "/serverless/usage-check",
            get_serverless_usage_check_async,
            USAGE_CHECK_PAYLOAD,
        ),
    ],
)
async def test_key_check_through_secure_gateway_never_sends_secret(
    path, call, payload
) -> None:
    headers, allow_redirects = await _sent_key_check(path, call, payload)

    assert "x-roboflow-internal-service-secret" not in headers
    assert allow_redirects is True


@mock.patch.object(url_utils, "SECURE_GATEWAY", SECURE_GATEWAY_HOST)
def test_add_custom_metadata_routes_through_secure_gateway(
    requests_mock: Mocker,
) -> None:
    """When LICENSE_SERVER is set, custom metadata POST goes through the proxy."""
    expected_proxy_url = wrap_url(
        f"{API_BASE_URL}/my-workspace/inference-stats/metadata?api_key=my_api_key&nocache=true"
    )
    assert expected_proxy_url.startswith(PROXY_PREFIX)

    requests_mock.post(expected_proxy_url, json={"status": "ok"})

    add_custom_metadata(
        api_key="my_api_key",
        workspace_id="my-workspace",
        inference_ids=["inf-1"],
        field_name="label",
        field_value="cat",
    )

    assert requests_mock.called
    assert requests_mock.last_request.url.startswith(PROXY_PREFIX)


@mock.patch.object(url_utils, "SECURE_GATEWAY", SECURE_GATEWAY_HOST)
def test_send_inference_results_to_model_monitoring_routes_through_secure_gateway(
    requests_mock: Mocker,
) -> None:
    """When LICENSE_SERVER is set, model monitoring POST goes through the proxy."""
    expected_proxy_url = wrap_url(
        f"{API_BASE_URL}/my-workspace/inference-stats?api_key=my_api_key"
    )
    assert expected_proxy_url.startswith(PROXY_PREFIX)

    requests_mock.post(expected_proxy_url, json={"status": "ok"})

    send_inference_results_to_model_monitoring(
        api_key="my_api_key",
        workspace_id="my-workspace",
        inference_data={"predictions": []},
    )

    assert requests_mock.called
    assert requests_mock.last_request.url.startswith(PROXY_PREFIX)


@mock.patch.object(url_utils, "SECURE_GATEWAY", None)
@pytest.mark.asyncio
async def test_get_roboflow_workspace_async_direct_when_no_secure_gateway() -> None:
    """Without LICENSE_SERVER, async workspace lookup goes directly to the API."""
    with aioresponses() as request_mock:
        request_mock.get(
            f"{API_BASE_URL}/?api_key=my_api_key&nocache=true",
            payload={"workspace": "my_workspace"},
        )

        result = await get_roboflow_workspace_async(api_key="my_api_key")

        assert result == "my_workspace"
        called_urls = [str(k[1]) for k in request_mock.requests.keys()]
        assert all("proxy" not in u for u in called_urls)


def test_workflow_grant_never_enters_metadata_query(requests_mock: Mocker) -> None:
    requests_mock.post(ANY, json={})
    with pytest.raises(RoboflowAPIForbiddenError):
        add_custom_metadata("wfgr_scoped", "workspace", ["item"], "field", "value")
    assert not requests_mock.called


def test_workflow_grant_never_enters_upload_query(requests_mock: Mocker) -> None:
    requests_mock.post(ANY, json={"success": True, "id": "upload"})
    with pytest.raises(RoboflowAPIForbiddenError):
        roboflow_api.register_image_at_roboflow(
            "wfgr_scoped", "dataset", "image", b"data", "batch"
        )
    assert not requests_mock.called


@mock.patch.object(url_utils, "SECURE_GATEWAY", None)
def test_add_custom_metadata_direct_when_no_secure_gateway(
    requests_mock: Mocker,
) -> None:
    """Without LICENSE_SERVER, custom metadata POST goes directly to the API."""
    requests_mock.post(
        f"{API_BASE_URL}/my-workspace/inference-stats/metadata",
        json={"status": "ok"},
    )

    add_custom_metadata(
        api_key="my_api_key",
        workspace_id="my-workspace",
        inference_ids=["inf-1"],
        field_name="label",
        field_value="cat",
    )

    assert requests_mock.called
    assert "proxy" not in requests_mock.last_request.url


@pytest.mark.parametrize(
    "supplied_secret,expected_warnings",
    [
        ("primary", []),
        (
            "secondary",
            ["Request matched the secondary value of ROBOFLOW_SERVICE_SECRET."],
        ),
    ],
)
def test_service_secret_validation_logs_only_secondary_matches(
    monkeypatch, supplied_secret: str, expected_warnings: List[str]
) -> None:
    monkeypatch.setattr(credentials, "_last_secondary_match_log", {})
    with (
        mock.patch.object(roboflow_api, "ROBOFLOW_SERVICE_SECRET", "primary"),
        mock.patch.object(
            roboflow_api, "ROBOFLOW_SERVICE_SECRET_SECONDARY", "secondary"
        ),
        mock.patch.object(credentials, "logger") as logger,
    ):
        assert service_secret_is_valid(supplied_secret) is True

    warnings = [call.args[0] for call in logger.warning.call_args_list]
    assert warnings == expected_warnings
