import base64
import json
import os.path
import warnings
from glob import glob
from io import BytesIO
from unittest import mock
from unittest.mock import AsyncMock, MagicMock

import cv2
import numpy as np
import pytest
import requests
from aiohttp import ClientConnectionError, ClientResponseError, RequestInfo
from aioresponses import aioresponses
from requests import HTTPError, Request, Response
from requests_mock.mocker import Mocker
from yarl import URL

from inference_sdk.config import (
    InferenceSDKDeprecationWarning,
    InferenceSDKGuidanceWarning,
    RemoteProcessingTimeCollector,
    outbound_service_secret,
    remote_processing_times,
    usage_source_tags,
)
from inference_sdk.http import client
from inference_sdk.http.client import (
    DEFAULT_HEADERS,
    InferenceHTTPClient,
    _determine_client_downsizing_parameters,
    _determine_client_mode,
    _ensure_model_is_selected,
    wrap_errors,
    wrap_errors_async,
)
from inference_sdk.http.entities import (
    CLASSIFICATION_TASK,
    ApiKeyTransport,
    HTTPClientMode,
    InferenceConfiguration,
    ModelDescription,
    RegisteredModels,
)
from inference_sdk.http.errors import (
    HTTPCallErrorError,
    HTTPClientError,
    HTTPServerConnectionError,
    InvalidInputFormatError,
    InvalidModelIdentifier,
    InvalidParameterError,
    ModelNotSelectedError,
    ModelTaskTypeNotSupportedError,
    WrongClientModeError,
)
from inference_sdk.http.utils import executors
from inference_sdk.http.utils.depth_maps import decode_png_normalized_depth


def test_ensure_model_is_selected_when_model_is_selected() -> None:
    # when
    _ensure_model_is_selected(model_id="some/2")


def test_ensure_model_is_selected_when_model_is_not_selected() -> None:
    # when
    with pytest.raises(ModelNotSelectedError):
        _ensure_model_is_selected(model_id=None)


@pytest.mark.parametrize(
    "api_url",
    [
        "https://detect.roboflow.com",
        "https://outline.roboflow.com",
        "https://classify.roboflow.com",
        "https://infer.roboflow.com",
    ],
)
def test_determine_client_mode_when_roboflow_hosted_api_is_used(api_url: str) -> None:
    # when
    result = _determine_client_mode(api_url=api_url)

    # then
    assert result is HTTPClientMode.V0


def test_determine_client_mode_when_self_hosted_api_is_used() -> None:
    # when
    result = _determine_client_mode(api_url="http://127.0.0.1:9090")

    # then
    assert result is HTTPClientMode.V1


def test_determine_client_downsizing_parameters_when_downsizing_is_disabled() -> None:
    # when
    result = _determine_client_downsizing_parameters(
        client_downsizing_disabled=True,
        model_description=ModelDescription(
            model_id="a/1",
            task_type=CLASSIFICATION_TASK,
            input_width=512,
            input_height=512,
        ),
        default_max_input_size=1024,
    )

    # then
    assert result == (None, None)


def test_determine_client_downsizing_parameters_when_model_announce_its_input_dimensions() -> (
    None
):
    # when
    result = _determine_client_downsizing_parameters(
        client_downsizing_disabled=False,
        model_description=ModelDescription(
            model_id="a/1",
            task_type=CLASSIFICATION_TASK,
            input_width=512,
            input_height=384,
        ),
        default_max_input_size=1024,
    )

    # then
    assert result == (384, 512)


def test_determine_client_downsizing_parameters_when_model_does_not_announce_its_input_dimensions() -> (
    None
):
    # when
    result = _determine_client_downsizing_parameters(
        client_downsizing_disabled=False,
        model_description=ModelDescription(
            model_id="a/1",
            task_type=CLASSIFICATION_TASK,
        ),
        default_max_input_size=1024,
    )

    # then
    assert result == (1024, 1024)


def test_wrap_errors_when_no_errors_occurs() -> None:
    # given
    @wrap_errors
    def example(a: int, b: int) -> int:
        return a + b

    # when
    result = example(2, 3)

    # then
    assert result == 5


def test_wrap_errors_when_http_error_occurs() -> None:
    # given
    @wrap_errors
    def example() -> None:
        response = Response()
        response.headers = {"Content-Type": "application/json"}
        response.status_code = 404
        response._content = json.dumps({"message": "Not Found"}).encode("utf-8")
        raise HTTPError(
            request=Request(),
            response=response,
        )

    # when
    with pytest.raises(HTTPCallErrorError) as error:
        example()

    assert error.value.status_code == 404
    assert error.value.api_message == "Not Found"


def test_wrap_errors_when_http_error_uses_fastapi_detail() -> None:
    @wrap_errors
    def example() -> None:
        response = Response()
        response.headers = {"Content-Type": "application/json"}
        response.status_code = 501
        response._content = json.dumps(
            {"detail": "Fine-tuned SAM 3 models are not supported on Serverless."}
        ).encode("utf-8")
        raise HTTPError(
            request=Request(),
            response=response,
        )

    with pytest.raises(HTTPCallErrorError) as error:
        example()

    assert error.value.status_code == 501
    assert (
        error.value.api_message
        == "Fine-tuned SAM 3 models are not supported on Serverless."
    )


@pytest.mark.asyncio
async def test_wrap_errors_async_when_http_error_occurs() -> None:
    # given
    @wrap_errors_async
    async def example() -> None:
        raise ClientResponseError(
            request_info=RequestInfo(
                url=URL("https://some.com"),
                method="GET",
                headers={},  # type: ignore
            ),
            history=(),
            status=404,
            message="Not Found",
        )

    # when
    with pytest.raises(HTTPCallErrorError) as error:
        await example()

    assert error.value.status_code == 404
    assert error.value.api_message == "Not Found"


@pytest.mark.asyncio
async def test_wrap_errors_async_redacts_api_key_and_service_secret() -> None:
    # given - the URL carries both the caller's api key and the server's own
    # service secret; neither may leak into the raised error
    @wrap_errors_async
    async def example() -> None:
        raise ClientResponseError(
            request_info=RequestInfo(
                url=URL(
                    "https://some.com/endpoint?api_key=fake12345678"
                    "&service_secret=super-secret&countinference=False"
                ),
                method="GET",
                headers={},  # type: ignore
            ),
            history=(),
            status=500,
            message="Internal Server Error",
        )

    # when
    with pytest.raises(HTTPCallErrorError) as error:
        await example()

    # then
    assert "super-secret" not in str(error.value)
    assert "fake12345678" not in str(error.value)
    assert "service_secret=***" in str(error.value)
    assert "api_key=fa***78" in str(error.value)
    assert "countinference=False" in str(error.value)


def test_wrap_errors_when_connection_error_occurs() -> None:
    # given
    @wrap_errors
    def example() -> None:
        raise ConnectionError()

    # when
    with pytest.raises(HTTPServerConnectionError):
        example()


@pytest.mark.asyncio
async def test_wrap_errors_async_when_connection_error_occurs() -> None:
    # given
    @wrap_errors_async
    async def example() -> None:
        raise ClientConnectionError()

    # when
    with pytest.raises(HTTPServerConnectionError):
        await example()


def test_wrap_errors_when_unknown_error_occurs() -> None:
    # given
    @wrap_errors
    def example() -> None:
        raise Exception()

    # when
    with pytest.raises(Exception):
        example()


@pytest.mark.asyncio
async def test_wrap_errors_async_when_unknown_error_occurs() -> None:
    # given
    @wrap_errors_async
    async def example() -> None:
        raise Exception()

    # when
    with pytest.raises(Exception):
        await example()


def test_setting_configuration_statically() -> None:
    # given
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="https://some.com")
    configuration = InferenceConfiguration(visualize_labels=True, source="source-test")

    # when
    previous_configuration = http_client.inference_configuration
    http_client.configure(inference_configuration=configuration)
    new_configuration = http_client.inference_configuration

    # then
    assert previous_configuration is not configuration
    assert new_configuration is configuration


def test_setting_configuration_with_context_manager() -> None:
    # given
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="https://some.com")
    configuration = InferenceConfiguration(visualize_labels=True)

    # when
    previous_configuration = http_client.inference_configuration
    with http_client.use_configuration(inference_configuration=configuration):
        new_configuration = http_client.inference_configuration

    # then
    assert previous_configuration is not configuration
    assert new_configuration is configuration
    assert http_client.inference_configuration is previous_configuration


def test_setting_model_statically() -> None:
    # given
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="https://some.com")

    # when
    previous_model = http_client.selected_model
    http_client.select_model(model_id="some/1")
    new_model = http_client.selected_model

    # then
    assert previous_model is None
    assert new_model == "some/1"


def test_setting_model_with_context_manager() -> None:
    # given
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="https://some.com")

    # when
    previous_model = http_client.selected_model
    with http_client.use_model(model_id="some/1"):
        new_model = http_client.selected_model

    # then
    assert previous_model is None
    assert new_model == "some/1"
    assert http_client.selected_model is None


def test_setting_mode_statically() -> None:
    # given
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="https://some.com")

    # when
    previous_mode = http_client.client_mode
    http_client.select_api_v0()
    new_mode = http_client.client_mode

    # then
    assert previous_mode is HTTPClientMode.V1
    assert new_mode is HTTPClientMode.V0


def test_setting_mode_with_context_manager() -> None:
    # given
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="https://some.com")

    # when
    previous_mode = http_client.client_mode
    with http_client.use_api_v0():
        new_mode = http_client.client_mode

    # then
    assert previous_mode is HTTPClientMode.V1
    assert new_mode is HTTPClientMode.V0
    assert http_client.client_mode is HTTPClientMode.V1


def test_client_unload_all_models_in_v0_mode() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(WrongClientModeError):
        with http_client.use_api_v0():
            _ = http_client.unload_all_models()


@pytest.mark.asyncio
async def test_client_unload_all_models_async_in_v0_mode() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(WrongClientModeError):
        with http_client.use_api_v0():
            _ = await http_client.unload_all_models_async()


def test_client_unload_all_models_when_successful_response_expected(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.post(f"{api_url}/model/clear", json={"models": []})
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    result = http_client.unload_all_models()

    # then
    assert result == RegisteredModels(models=[])


@pytest.mark.asyncio
async def test_client_unload_all_models_async_when_successful_response_expected() -> (
    None
):
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    with aioresponses() as m:
        m.post(f"{api_url}/model/clear", payload={"models": []})

        # when
        result = await http_client.unload_all_models_async()

    # then
    assert result == RegisteredModels(models=[])


def test_client_unload_all_models_when_error_occurs(requests_mock: Mocker) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.post(
        f"{api_url}/model/clear",
        json={"message": "Internal error."},
        status_code=500,
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = http_client.unload_all_models()


@pytest.mark.asyncio
async def test_client_unload_all_models_async_when_error_occurs() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.post(
            f"{api_url}/model/clear",
            payload={"message": "Internal error."},
            status=500,
        )

        # when
        with pytest.raises(HTTPCallErrorError):
            _ = await http_client.unload_all_models_async()


def test_client_unload_single_model_in_v0_mode() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(WrongClientModeError):
        with http_client.use_api_v0():
            _ = http_client.unload_model(model_id="other/1")


@pytest.mark.asyncio
async def test_client_unload_single_model_async_in_v0_mode() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(WrongClientModeError):
        with http_client.use_api_v0():
            _ = await http_client.unload_model_async(model_id="other/1")


def test_client_unload_single_model_when_successful_response_expected(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.post(
        f"{api_url}/model/remove",
        json={"models": [{"model_id": "some/1", "task_type": "classification"}]},
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    result = http_client.unload_model(model_id="some/1")

    # then
    assert result == RegisteredModels(
        models=[ModelDescription(model_id="some/1", task_type="classification")]
    )
    assert requests_mock.last_request.json() == {
        "model_id": "some/1",
    }


def test_client_unload_single_model_when_successful_response_expected_against_alias(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.post(
        f"{api_url}/model/remove",
        json={"models": [{"model_id": "some/1", "task_type": "classification"}]},
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    http_client.select_model(model_id="yolov8n-640")

    # when
    result = http_client.unload_model(model_id="yolov8n-640")

    # then
    assert result == RegisteredModels(
        models=[ModelDescription(model_id="some/1", task_type="classification")]
    )
    assert requests_mock.last_request.json() == {
        "model_id": "coco/3",
    }
    assert (
        http_client.selected_model is None
    ), "Even when alias is in use - selected model should be emptied"


@pytest.mark.asyncio
async def test_client_unload_single_model_async_when_successful_response_expected() -> (
    None
):
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    with aioresponses() as m:
        m.post(
            f"{api_url}/model/remove",
            payload={"models": [{"model_id": "some/1", "task_type": "classification"}]},
        )
        # when
        result = await http_client.unload_model_async(model_id="some/1")

        # then
        assert result == RegisteredModels(
            models=[ModelDescription(model_id="some/1", task_type="classification")]
        )
        m.assert_called_with(
            url=f"{api_url}/model/remove",
            method="POST",
            json={
                "model_id": "some/1",
            },
            headers=DEFAULT_HEADERS,
        )


@pytest.mark.asyncio
async def test_client_unload_single_model_async_when_successful_response_expected_against_alias() -> (
    None
):
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    http_client.select_model(model_id="yolov8n-640")
    with aioresponses() as m:
        m.post(
            f"{api_url}/model/remove",
            payload={"models": [{"model_id": "some/1", "task_type": "classification"}]},
        )
        # when
        result = await http_client.unload_model_async(model_id="yolov8n-640")

        # then
        assert result == RegisteredModels(
            models=[ModelDescription(model_id="some/1", task_type="classification")]
        )
        m.assert_called_with(
            url=f"{api_url}/model/remove",
            method="POST",
            json={
                "model_id": "coco/3",
            },
            headers=DEFAULT_HEADERS,
        )
        assert (
            http_client.selected_model is None
        ), "Even when alias is in use - selected model should be emptied"


def test_client_unload_single_model_when_error_occurs(requests_mock: Mocker) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.post(
        f"{api_url}/model/remove",
        json={"message": "Internal error."},
        status_code=500,
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = http_client.unload_model(model_id="other/1")
    assert requests_mock.last_request.json() == {
        "model_id": "other/1",
    }


@pytest.mark.asyncio
async def test_client_unload_single_model_async_when_error_occurs() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.post(
            f"{api_url}/model/remove",
            payload={"message": "Internal error."},
            status=500,
        )
        # when
        with pytest.raises(HTTPCallErrorError):
            _ = await http_client.unload_model_async(model_id="other/1")
        m.assert_called_with(
            url=f"{api_url}/model/remove",
            method="POST",
            json={
                "model_id": "other/1",
            },
            headers=DEFAULT_HEADERS,
        )


def test_client_load_model_when_successful_response_expected(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.post(
        f"{api_url}/model/add",
        json={"models": [{"model_id": "some/1", "task_type": "classification"}]},
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    result = http_client.load_model(model_id="some/1", set_as_default=True)

    # then
    assert result == RegisteredModels(
        models=[ModelDescription(model_id="some/1", task_type="classification")]
    )
    assert http_client.selected_model == "some/1"
    assert requests_mock.last_request.json() == {
        "model_id": "some/1",
        "api_key": "my-api-key",
    }


def test_client_load_model_when_successful_response_expected_against_alias(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.post(
        f"{api_url}/model/add",
        json={"models": [{"model_id": "coco/3", "task_type": "object-detection"}]},
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    result = http_client.load_model(model_id="yolov8n-640", set_as_default=True)

    # then
    assert result == RegisteredModels(
        models=[ModelDescription(model_id="coco/3", task_type="object-detection")]
    )
    assert http_client.selected_model == "coco/3"
    assert requests_mock.last_request.json() == {
        "model_id": "coco/3",
        "api_key": "my-api-key",
    }


@pytest.mark.asyncio
async def test_client_load_model_async_when_successful_response_expected() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.post(
            f"{api_url}/model/add",
            payload={"models": [{"model_id": "some/1", "task_type": "classification"}]},
        )

        # when
        result = await http_client.load_model_async(
            model_id="some/1", set_as_default=True
        )

        # then
        assert result == RegisteredModels(
            models=[ModelDescription(model_id="some/1", task_type="classification")]
        )
        assert http_client.selected_model == "some/1"
        m.assert_called_with(
            url=f"{api_url}/model/add",
            method="POST",
            json={"model_id": "some/1", "api_key": "my-api-key"},
            headers=DEFAULT_HEADERS,
        )


@pytest.mark.asyncio
async def test_client_load_model_async_when_successful_response_expected_against_alias() -> (
    None
):
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.post(
            f"{api_url}/model/add",
            payload={
                "models": [{"model_id": "coco/3", "task_type": "object-detection"}]
            },
        )

        # when
        result = await http_client.load_model_async(
            model_id="yolov8n-640", set_as_default=True
        )

        # then
        assert result == RegisteredModels(
            models=[ModelDescription(model_id="coco/3", task_type="object-detection")]
        )
        assert http_client.selected_model == "coco/3"
        m.assert_called_with(
            url=f"{api_url}/model/add",
            method="POST",
            json={"model_id": "coco/3", "api_key": "my-api-key"},
            headers=DEFAULT_HEADERS,
        )


def test_client_load_model_in_v0_mode() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(WrongClientModeError):
        with http_client.use_api_v0():
            _ = http_client.load_model(model_id="other/1")


@pytest.mark.asyncio
async def test_client_load_model_async_in_v0_mode() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(WrongClientModeError):
        with http_client.use_api_v0():
            _ = await http_client.load_model_async(model_id="other/1")


def test_client_load_model_when_unsuccessful_response_expected(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.post(
        f"{api_url}/model/add",
        json={"message": "Internal error."},
        status_code=500,
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = http_client.load_model(model_id="some/1", set_as_default=True)

    # then
    assert http_client.selected_model is None
    assert requests_mock.last_request.json() == {
        "model_id": "some/1",
        "api_key": "my-api-key",
    }


@pytest.mark.asyncio
async def test_client_load_model_async_when_unsuccessful_response_expected() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.post(
            f"{api_url}/model/add",
            payload={"message": "Internal error."},
            status=500,
        )

        # when
        with pytest.raises(HTTPCallErrorError):
            _ = await http_client.load_model_async(
                model_id="some/1", set_as_default=True
            )

        # then
        assert http_client.selected_model is None
        m.assert_called_with(
            url=f"{api_url}/model/add",
            method="POST",
            json={"model_id": "some/1", "api_key": "my-api-key"},
            headers=DEFAULT_HEADERS,
        )


def test_list_loaded_models_in_v0_mode() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(WrongClientModeError):
        with http_client.use_api_v0():
            _ = http_client.list_loaded_models()


@pytest.mark.asyncio
async def test_list_loaded_models_async_in_v0_mode() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(WrongClientModeError):
        with http_client.use_api_v0():
            _ = await http_client.list_loaded_models_async()


def test_list_loaded_models_when_successful_response_expected(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.get(
        f"{api_url}/model/registry",
        json={
            "models": [
                {
                    "model_id": "some/1",
                    "task_type": "classification",
                    "batch_size": "batch",
                }
            ]
        },
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    result = http_client.list_loaded_models()

    # then
    assert result == RegisteredModels(
        models=[
            ModelDescription(
                model_id="some/1", task_type="classification", batch_size="batch"
            )
        ]
    )


@pytest.mark.asyncio
async def test_list_loaded_models_async_when_successful_response_expected() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.get(
            f"{api_url}/model/registry?api_key=my-api-key",
            payload={
                "models": [
                    {
                        "model_id": "some/1",
                        "task_type": "classification",
                        "batch_size": "batch",
                    }
                ]
            },
        )

        # when
        result = await http_client.list_loaded_models_async()

        # then
        assert result == RegisteredModels(
            models=[
                ModelDescription(
                    model_id="some/1", task_type="classification", batch_size="batch"
                )
            ]
        )


def test_list_loaded_models_when_unsuccessful_response_expected(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.get(
        f"{api_url}/model/registry",
        json={"message": "Internal error."},
        status_code=500,
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = http_client.list_loaded_models()


@pytest.mark.asyncio
async def test_list_loaded_models_when_unsuccessful_response_expected() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.get(
            f"{api_url}/model/registry?api_key=my-api-key",
            payload={"message": "Internal error."},
            status=500,
        )
        # when
        with pytest.raises(HTTPCallErrorError):
            _ = await http_client.list_loaded_models_async()


def test_get_model_description_in_v0_mode() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(WrongClientModeError):
        with http_client.use_api_v0():
            _ = http_client.get_model_description(model_id="some/1")


@pytest.mark.asyncio
async def test_get_model_description_async_in_v0_mode() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(WrongClientModeError):
        with http_client.use_api_v0():
            _ = await http_client.get_model_description_async(model_id="some/1")


def test_get_model_description_when_model_when_error_occurs_in_model_listing(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.get(
        f"{api_url}/model/registry",
        json={"message": "Internal error."},
        status_code=500,
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = http_client.get_model_description(model_id="some/1")


@pytest.mark.asyncio
async def test_get_model_description_async_when_model_when_error_occurs_in_model_listing() -> (
    None
):
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.get(
            f"{api_url}/model/registry?api_key=my-api-key",
            payload={"message": "Internal error."},
            status=500,
        )
        # when
        with pytest.raises(HTTPCallErrorError):
            _ = await http_client.get_model_description_async(model_id="some/1")


def test_get_model_description_when_model_was_loaded_already(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.get(
        f"{api_url}/model/registry",
        json={"models": [{"model_id": "some/1", "task_type": "classification"}]},
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    result = http_client.get_model_description(model_id="some/1")

    # then
    assert result == ModelDescription(model_id="some/1", task_type="classification")


def test_get_model_description_when_model_was_loaded_already_and_alias_was_resolved(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.get(
        f"{api_url}/model/registry",
        json={"models": [{"model_id": "coco/3", "task_type": "object-detection"}]},
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    result = http_client.get_model_description(model_id="yolov8n-640")

    # then
    assert result == ModelDescription(model_id="coco/3", task_type="object-detection")


@pytest.mark.asyncio
async def test_get_model_description_async_when_model_was_loaded_already() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.get(
            f"{api_url}/model/registry?api_key=my-api-key",
            payload={"models": [{"model_id": "some/1", "task_type": "classification"}]},
        )
        # when
        result = await http_client.get_model_description_async(model_id="some/1")

        # then
        assert result == ModelDescription(model_id="some/1", task_type="classification")


@pytest.mark.asyncio
async def test_get_model_description_async_when_model_was_loaded_already_and_alias_was_resolved() -> (
    None
):
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.get(
            f"{api_url}/model/registry?api_key=my-api-key",
            payload={
                "models": [{"model_id": "coco/3", "task_type": "object-detection"}]
            },
        )
        # when
        result = await http_client.get_model_description_async(model_id="yolov8n-640")

        # then
        assert result == ModelDescription(
            model_id="coco/3", task_type="object-detection"
        )


def test_get_model_description_when_model_was_not_loaded_before_and_successful_load(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.get(
        f"{api_url}/model/registry",
        [
            {"json": {"models": []}},
        ],
    )
    requests_mock.post(
        f"{api_url}/model/add",
        json={"models": [{"model_id": "some/1", "task_type": "classification"}]},
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    result = http_client.get_model_description(model_id="some/1")

    # then
    assert result == ModelDescription(model_id="some/1", task_type="classification")


def test_get_model_description_when_model_was_not_loaded_before_and_successful_load_with_alias_resolution(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.get(
        f"{api_url}/model/registry",
        [
            {"json": {"models": []}},
        ],
    )
    requests_mock.post(
        f"{api_url}/model/add",
        json={"models": [{"model_id": "coco/3", "task_type": "object-detection"}]},
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    result = http_client.get_model_description(model_id="yolov8n-640")

    # then
    assert result == ModelDescription(model_id="coco/3", task_type="object-detection")


@pytest.mark.asyncio
async def test_get_model_description_async_when_model_was_not_loaded_before_and_successful_load() -> (
    None
):
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.get(
            f"{api_url}/model/registry?api_key=my-api-key",
            payload={"models": []},
        )
        m.post(
            f"{api_url}/model/add",
            payload={"models": [{"model_id": "some/1", "task_type": "classification"}]},
        )

        # when
        result = await http_client.get_model_description_async(model_id="some/1")

        # then
        assert result == ModelDescription(model_id="some/1", task_type="classification")


@pytest.mark.asyncio
async def test_get_model_description_async_when_model_was_not_loaded_before_and_successful_load_with_alias_resolution() -> (
    None
):
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.get(
            f"{api_url}/model/registry?api_key=my-api-key",
            payload={"models": []},
        )
        m.post(
            f"{api_url}/model/add",
            payload={
                "models": [{"model_id": "coco/3", "task_type": "object-detection"}]
            },
        )

        # when
        result = await http_client.get_model_description_async(model_id="yolov8n-640")

        # then
        assert result == ModelDescription(
            model_id="coco/3", task_type="object-detection"
        )


def test_get_model_description_when_model_was_not_loaded_before_and_unsuccessful_load(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.get(
        f"{api_url}/model/registry",
        [
            {"json": {"models": []}},
        ],
    )
    requests_mock.post(
        f"{api_url}/model/add",
        json={"message": "Internal error."},
        status_code=500,
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = http_client.get_model_description(model_id="some/1")


@pytest.mark.asyncio
async def test_get_model_description_async_when_model_was_not_loaded_before_and_unsuccessful_load() -> (
    None
):
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.get(
            f"{api_url}/model/registry?api_key=my-api-key",
            payload={"models": []},
        )
        m.post(
            f"{api_url}/model/add",
            payload={"message": "Internal error."},
            status=500,
        )

        # when
        with pytest.raises(HTTPCallErrorError):
            _ = await http_client.get_model_description_async(model_id="some/1")


def test_infer_from_api_v0_when_model_not_selected() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(ModelNotSelectedError):
        _ = http_client.infer_from_api_v0(inference_input="https://some/image.jpg")


@pytest.mark.asyncio
async def test_infer_from_api_v0_async_when_model_not_selected() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(ModelNotSelectedError):
        _ = await http_client.infer_from_api_v0_async(
            inference_input="https://some/image.jpg"
        )


def test_infer_from_api_v0_when_model_id_is_invalid() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(InvalidModelIdentifier):
        _ = http_client.infer_from_api_v0(
            inference_input="https://some/image.jpg",
            model_id="invalid",
        )


@pytest.mark.asyncio
async def test_infer_from_api_v0_async_when_model_id_is_invalid() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(InvalidModelIdentifier):
        _ = await http_client.infer_from_api_v0_async(
            inference_input="https://some/image.jpg",
            model_id="invalid",
        )


@mock.patch.object(client, "load_static_inference_input")
@pytest.mark.parametrize("model_id_to_use", ["coco/3", "yolov8n-640"])
def test_infer_from_api_v0_when_request_succeed_for_object_detection_with_batch_request(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
    model_id_to_use: str,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.side_effect = [
        [
            ("base64_image", 0.5),
            ("another_image", None),
        ]
    ]
    configuration = InferenceConfiguration(confidence_threshold=0.5)
    http_client.configure(inference_configuration=configuration)
    requests_mock.post(
        f"{api_url}/coco/3",
        [
            {
                "json": {
                    "image": {"height": 480, "width": 640},
                    "predictions": [
                        {
                            "x": 100.0,
                            "y": 200.0,
                            "width": 200.0,
                            "height": 300.0,
                            "confidence": 0.9,
                            "class": "A",
                        }
                    ],
                },
            },
            {
                "json": {
                    "image": {"height": 480, "width": 640},
                    "predictions": [
                        {
                            "x": 100.0,
                            "y": 200.0,
                            "width": 200.0,
                            "height": 300.0,
                            "confidence": 0.9,
                            "class": "B",
                        }
                    ],
                },
            },
        ],
    )

    # when
    result = http_client.infer_from_api_v0(
        inference_input=["https://some/image.jpg"] * 2,
        model_id=model_id_to_use,
    )

    # then
    assert result == [
        {
            "image": {"height": 960, "width": 1280},
            "predictions": [
                {
                    "x": 200.0,
                    "y": 400.0,
                    "width": 400.0,
                    "height": 600.0,
                    "confidence": 0.9,
                    "class": "A",
                }
            ],
        },
        {
            "image": {"height": 480, "width": 640},
            "predictions": [
                {
                    "x": 100.0,
                    "y": 200.0,
                    "width": 200.0,
                    "height": 300.0,
                    "confidence": 0.9,
                    "class": "B",
                }
            ],
        },
    ]
    assert (
        requests_mock.request_history[0].query
        == "api_key=my-api-key&confidence=0.5&allow_reduced_mask_resolution=false&disable_active_learning=false"
    )
    assert (
        requests_mock.request_history[1].query
        == "api_key=my-api-key&confidence=0.5&allow_reduced_mask_resolution=false&disable_active_learning=false"
    )


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
@pytest.mark.parametrize("model_id_to_use", ["coco/3", "yolov8n-640"])
async def test_infer_from_api_v0_async_when_request_succeed_for_object_detection_with_batch_request(
    load_static_inference_input_mock_async: AsyncMock,
    model_id_to_use: str,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock_async.return_value = [
        ("base64_image", 0.5),
        ("another_image", 0.5),
    ]
    configuration = InferenceConfiguration(confidence_threshold=0.5)
    http_client.configure(inference_configuration=configuration)

    with aioresponses() as m:
        m.post(
            f"{api_url}/coco/3?api_key=my-api-key&confidence=0.5&allow_reduced_mask_resolution=False&disable_active_learning=False",
            payload={
                "image": {"height": 480, "width": 640},
                "predictions": [
                    {
                        "x": 100.0,
                        "y": 200.0,
                        "width": 200.0,
                        "height": 300.0,
                        "confidence": 0.9,
                        "class": "A",
                    }
                ],
            },
        )
        m.post(
            f"{api_url}/coco/3?api_key=my-api-key&confidence=0.5&allow_reduced_mask_resolution=False&disable_active_learning=False",
            payload={
                "image": {"height": 480, "width": 640},
                "predictions": [
                    {
                        "x": 100.0,
                        "y": 200.0,
                        "width": 200.0,
                        "height": 300.0,
                        "confidence": 0.9,
                        "class": "A",
                    }
                ],
            },
        )

        # when
        result = await http_client.infer_from_api_v0_async(
            inference_input="https://some/image.jpg",
            model_id=model_id_to_use,
        )
        # then
        assert result == [
            {
                "image": {"height": 960, "width": 1280},
                "predictions": [
                    {
                        "x": 200.0,
                        "y": 400.0,
                        "width": 400.0,
                        "height": 600.0,
                        "confidence": 0.9,
                        "class": "A",
                    }
                ],
            },
            {
                "image": {"height": 960, "width": 1280},
                "predictions": [
                    {
                        "x": 200.0,
                        "y": 400.0,
                        "width": 400.0,
                        "height": 600.0,
                        "confidence": 0.9,
                        "class": "A",
                    }
                ],
            },
        ]


@mock.patch.object(client, "load_static_inference_input")
def test_infer_from_api_v0_when_request_succeed_for_object_detection_with_visualisation_and_json(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    configuration = InferenceConfiguration(
        confidence_threshold=0.5, format="image_and_json"
    )
    http_client.configure(inference_configuration=configuration)
    requests_mock.post(
        f"{api_url}/some/1",
        json={
            "image": {"height": 480, "width": 640},
            "predictions": [
                {
                    "x": 100.0,
                    "y": 200.0,
                    "width": 200.0,
                    "height": 300.0,
                    "confidence": 0.9,
                    "class": "A",
                }
            ],
            "visualization": "aGVsbG8=",
        },
        headers={"content-type": "application/json"},
    )

    # when
    result = http_client.infer_from_api_v0(
        inference_input="https://some/image.jpg", model_id="some/1"
    )

    # then
    assert result == {
        "visualization": "aGVsbG8=",
        "image": {"height": 960, "width": 1280},
        "predictions": [
            {
                "x": 200.0,
                "y": 400.0,
                "width": 400.0,
                "height": 600.0,
                "confidence": 0.9,
                "class": "A",
            }
        ],
    }
    assert (
        requests_mock.last_request.query
        == "api_key=my-api-key&confidence=0.5&format=image_and_json&allow_reduced_mask_resolution=false&disable_active_learning=false"
    )


@mock.patch.object(client, "load_static_inference_input")
def test_infer_from_api_v0_when_request_succeed_for_object_detection_with_visualisation(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    configuration = InferenceConfiguration(confidence_threshold=0.5, format="image")
    http_client.configure(inference_configuration=configuration)
    requests_mock.post(
        f"{api_url}/some/1",
        body=BytesIO(b"data"),
        headers={"content-type": "image/jpeg"},
    )

    # when
    result = http_client.infer_from_api_v0(
        inference_input="https://some/image.jpg", model_id="some/1"
    )

    # then
    assert result == {"visualization": base64.b64encode(b"data").decode("utf-8")}
    assert (
        requests_mock.last_request.query
        == "api_key=my-api-key&confidence=0.5&format=image&allow_reduced_mask_resolution=false&disable_active_learning=false"
    )


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_infer_from_api_v0_async_when_request_succeed_for_object_detection_with_visualisation(
    load_static_inference_input_async_mock: AsyncMock,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async_mock.return_value = [("base64_image", 0.5)]
    configuration = InferenceConfiguration(confidence_threshold=0.5, format="image")
    http_client.configure(inference_configuration=configuration)
    with aioresponses() as m:
        m.post(
            f"{api_url}/some/1?api_key=my-api-key&confidence=0.5&allow_reduced_mask_resolution=False&disable_active_learning=False&format=image",
            body=b"data",
            headers={"content-type": "image/jpeg"},
        )
        # when
        result = await http_client.infer_from_api_v0_async(
            inference_input="https://some/image.jpg", model_id="some/1"
        )

        # then
        assert result == {"visualization": base64.b64encode(b"data").decode("utf-8")}


@mock.patch.object(client, "load_static_inference_input")
def test_infer_from_api_v0_when_request_succeed_for_object_detection(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    configuration = InferenceConfiguration(confidence_threshold=0.5)
    http_client.configure(inference_configuration=configuration)
    requests_mock.post(
        f"{api_url}/some/1",
        json={
            "image": {"height": 480, "width": 640},
            "predictions": [
                {
                    "x": 100.0,
                    "y": 200.0,
                    "width": 200.0,
                    "height": 300.0,
                    "confidence": 0.9,
                    "class": "A",
                }
            ],
        },
    )

    # when
    result = http_client.infer_from_api_v0(
        inference_input="https://some/image.jpg", model_id="some/1"
    )

    # then
    assert result == {
        "image": {"height": 960, "width": 1280},
        "predictions": [
            {
                "x": 200.0,
                "y": 400.0,
                "width": 400.0,
                "height": 600.0,
                "confidence": 0.9,
                "class": "A",
            }
        ],
    }
    assert (
        requests_mock.last_request.query
        == "api_key=my-api-key&confidence=0.5&allow_reduced_mask_resolution=false&disable_active_learning=false"
    )


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_infer_from_api_v0_async_when_request_succeed_for_object_detection(
    load_static_inference_input_mock_async: AsyncMock,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock_async.return_value = [("base64_image", 0.5)]
    configuration = InferenceConfiguration(confidence_threshold=0.5)
    http_client.configure(inference_configuration=configuration)

    with aioresponses() as m:
        m.post(
            f"{api_url}/some/1?api_key=my-api-key&confidence=0.5&allow_reduced_mask_resolution=False&disable_active_learning=False",
            payload={
                "image": {"height": 480, "width": 640},
                "predictions": [
                    {
                        "x": 100.0,
                        "y": 200.0,
                        "width": 200.0,
                        "height": 300.0,
                        "confidence": 0.9,
                        "class": "A",
                    }
                ],
            },
        )

        # when
        result = await http_client.infer_from_api_v0_async(
            inference_input="https://some/image.jpg", model_id="some/1"
        )

        # then
        assert result == {
            "image": {"height": 960, "width": 1280},
            "predictions": [
                {
                    "x": 200.0,
                    "y": 400.0,
                    "width": 400.0,
                    "height": 600.0,
                    "confidence": 0.9,
                    "class": "A",
                }
            ],
        }


def test_infer_from_api_v1_when_model_id_is_not_selected() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(ModelNotSelectedError):
        _ = http_client.infer_from_api_v1(
            inference_input="https://some/image.jpg",
        )


@pytest.mark.asyncio
async def test_infer_from_api_v1_async_when_model_id_is_not_selected() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(ModelNotSelectedError):
        _ = await http_client.infer_from_api_v1_async(
            inference_input="https://some/image.jpg",
        )


def test_infer_from_api_v1_when_v0_mode_enabled() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(WrongClientModeError):
        with http_client.use_api_v0():
            _ = http_client.infer_from_api_v1(
                inference_input="https://some/image.jpg", model_id="some/1"
            )


@pytest.mark.asyncio
async def test_infer_from_api_v1_async_when_v0_mode_enabled() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(WrongClientModeError):
        with http_client.use_api_v0():
            _ = await http_client.infer_from_api_v1_async(
                inference_input="https://some/image.jpg", model_id="some/1"
            )


def test_infer_from_api_v1_when_task_type_is_not_recognised() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    http_client.get_model_description = MagicMock()
    http_client.get_model_description.return_value = ModelDescription(
        model_id="some/1",
        task_type="unknown",
        input_height=480,
        input_width=640,
    )
    # when
    with pytest.raises(ModelTaskTypeNotSupportedError):
        _ = http_client.infer_from_api_v1(
            inference_input="https://some/image.jpg", model_id="some/1"
        )


@pytest.mark.asyncio
async def test_infer_from_api_v1_async_when_task_type_is_not_recognised() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    http_client.get_model_description_async = AsyncMock()
    http_client.get_model_description_async.return_value = ModelDescription(
        model_id="some/1",
        task_type="unknown",
        input_height=480,
        input_width=640,
    )
    # when
    with pytest.raises(ModelTaskTypeNotSupportedError):
        _ = await http_client.infer_from_api_v1_async(
            inference_input="https://some/image.jpg", model_id="some/1"
        )


@mock.patch.object(client, "load_static_inference_input")
@pytest.mark.parametrize("model_id_to_use", ["coco/3", "yolov8n-640"])
def test_infer_from_api_v1_when_request_succeed_for_object_detection_with_batch_request(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
    model_id_to_use: str,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    http_client.get_model_description = MagicMock()
    http_client.get_model_description.return_value = ModelDescription(
        model_id="coco/3",
        task_type="object-detection",
        input_height=480,
        input_width=640,
    )
    load_static_inference_input_mock.return_value = [
        ("base64_image", 0.5),
        ("another_image", None),
    ]
    configuration = InferenceConfiguration(
        confidence_threshold=0.5, disable_active_learning=True
    )
    http_client.configure(inference_configuration=configuration)
    requests_mock.post(
        f"{api_url}/infer/object_detection",
        [
            {
                "json": {
                    "image": {"height": 480, "width": 640},
                    "predictions": [
                        {
                            "x": 100.0,
                            "y": 200.0,
                            "width": 200.0,
                            "height": 300.0,
                            "confidence": 0.9,
                            "class": "A",
                        }
                    ],
                    "visualization": None,
                },
            },
            {
                "json": {
                    "image": {"height": 480, "width": 640},
                    "predictions": [
                        {
                            "x": 100.0,
                            "y": 200.0,
                            "width": 200.0,
                            "height": 300.0,
                            "confidence": 0.9,
                            "class": "B",
                        }
                    ],
                    "visualization": None,
                },
            },
        ],
    )

    # when
    result = http_client.infer_from_api_v1(
        inference_input="https://some/image.jpg",
        model_id=model_id_to_use,
    )
    # then
    assert result == [
        {
            "image": {"height": 960, "width": 1280},
            "predictions": [
                {
                    "x": 200.0,
                    "y": 400.0,
                    "width": 400.0,
                    "height": 600.0,
                    "confidence": 0.9,
                    "class": "A",
                }
            ],
            "visualization": None,
        },
        {
            "image": {"height": 480, "width": 640},
            "predictions": [
                {
                    "x": 100.0,
                    "y": 200.0,
                    "width": 200.0,
                    "height": 300.0,
                    "confidence": 0.9,
                    "class": "B",
                }
            ],
            "visualization": None,
        },
    ]
    assert requests_mock.request_history[0].json() == {
        "model_id": "coco/3",
        "api_key": "my-api-key",
        "image": {"type": "base64", "value": "base64_image"},
        "visualize_predictions": False,
        "confidence": 0.5,
        "disable_active_learning": True,
    }
    assert requests_mock.request_history[1].json() == {
        "model_id": "coco/3",
        "api_key": "my-api-key",
        "image": {"type": "base64", "value": "another_image"},
        "visualize_predictions": False,
        "confidence": 0.5,
        "disable_active_learning": True,
    }


@mock.patch.object(client, "load_static_inference_input")
def test_infer_from_api_v1_threads_service_secret_and_countinference_as_query_params(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    http_client.get_model_description = MagicMock()
    http_client.get_model_description.return_value = ModelDescription(
        model_id="coco/3",
        task_type="object-detection",
        input_height=480,
        input_width=640,
    )
    load_static_inference_input_mock.return_value = [("base64_image", None)]
    configuration = InferenceConfiguration(
        confidence_threshold=0.5,
        service_secret="internal-secret",
        count_inference=False,
    )
    http_client.configure(inference_configuration=configuration)
    requests_mock.post(
        f"{api_url}/infer/object_detection",
        json={"image": {"height": 480, "width": 640}, "predictions": []},
    )

    # when
    http_client.infer_from_api_v1(
        inference_input="https://some/image.jpg",
        model_id="coco/3",
    )

    # then — credentials live on the URL query string, where FastAPI binds them
    qs = requests_mock.request_history[0].qs
    assert qs.get("service_secret") == ["internal-secret"]
    assert qs.get("countinference") == ["false"]
    # and they must NOT leak into the JSON body (the Pydantic body model would drop them anyway)
    body = requests_mock.request_history[0].json()
    assert "service_secret" not in body
    assert "countinference" not in body
    assert "count_inference" not in body


@mock.patch.object(client, "load_static_inference_input")
def test_infer_from_api_v1_sends_outbound_forwarding_authority_when_context_is_set(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given - a bare client, with no billing configuration of its own
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    http_client.get_model_description = MagicMock()
    http_client.get_model_description.return_value = ModelDescription(
        model_id="coco/3",
        task_type="object-detection",
        input_height=480,
        input_width=640,
    )
    load_static_inference_input_mock.return_value = [("base64_image", None)]
    requests_mock.post(
        f"{api_url}/infer/object_detection",
        json={"image": {"height": 480, "width": 640}, "predictions": []},
    )
    token = outbound_service_secret.set("ctx-secret")

    try:
        # when
        http_client.infer_from_api_v1(
            inference_input="https://some/image.jpg",
            model_id="coco/3",
        )
    finally:
        outbound_service_secret.reset(token)

    # then
    qs = requests_mock.request_history[0].qs
    assert qs.get("service_secret") == ["ctx-secret"]
    assert qs.get("countinference") == ["false"]


@mock.patch.object(client, "load_static_inference_input")
def test_infer_from_api_v1_context_overrides_explicit_count_inference_true(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given - explicit configuration asks to be billed, but an outbound
    # authenticated opt-out is active for this call
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    http_client.get_model_description = MagicMock()
    http_client.get_model_description.return_value = ModelDescription(
        model_id="coco/3",
        task_type="object-detection",
        input_height=480,
        input_width=640,
    )
    load_static_inference_input_mock.return_value = [("base64_image", None)]
    http_client.configure(
        inference_configuration=InferenceConfiguration(count_inference=True)
    )
    requests_mock.post(
        f"{api_url}/infer/object_detection",
        json={"image": {"height": 480, "width": 640}, "predictions": []},
    )
    token = outbound_service_secret.set("ctx-secret")

    try:
        # when
        http_client.infer_from_api_v1(
            inference_input="https://some/image.jpg",
            model_id="coco/3",
        )
    finally:
        outbound_service_secret.reset(token)

    # then - explicit `count_inference=True` never upgrades a suppressed context
    qs = requests_mock.request_history[0].qs
    assert qs.get("countinference") == ["false"]
    assert qs.get("service_secret") == ["ctx-secret"]


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
@pytest.mark.parametrize("model_id_to_use", ["coco/3", "yolov8n-640"])
async def test_infer_from_api_v1_async_when_request_succeed_for_object_detection_with_batch_request(
    load_static_inference_input_async_mock: MagicMock,
    model_id_to_use: str,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    http_client.get_model_description_async = AsyncMock()
    http_client.get_model_description_async.return_value = ModelDescription(
        model_id="coco/3",
        task_type="object-detection",
        input_height=480,
        input_width=640,
    )
    load_static_inference_input_async_mock.return_value = [
        ("base64_image", 0.5),
        ("another_image", 0.5),
    ]
    configuration = InferenceConfiguration(
        confidence_threshold=0.5, disable_active_learning=True
    )
    http_client.configure(inference_configuration=configuration)

    with aioresponses() as m:
        m.post(
            f"{api_url}/infer/object_detection",
            payload={
                "image": {"height": 480, "width": 640},
                "predictions": [
                    {
                        "x": 100.0,
                        "y": 200.0,
                        "width": 200.0,
                        "height": 300.0,
                        "confidence": 0.9,
                        "class": "A",
                    }
                ],
                "visualization": None,
            },
        )
        m.post(
            f"{api_url}/infer/object_detection",
            payload={
                "image": {"height": 480, "width": 640},
                "predictions": [
                    {
                        "x": 100.0,
                        "y": 200.0,
                        "width": 200.0,
                        "height": 300.0,
                        "confidence": 0.9,
                        "class": "A",
                    }
                ],
                "visualization": None,
            },
        )

        # when
        result = await http_client.infer_from_api_v1_async(
            inference_input="https://some/image.jpg",
            model_id=model_id_to_use,
        )
        # then
        assert result == [
            {
                "image": {"height": 960, "width": 1280},
                "predictions": [
                    {
                        "x": 200.0,
                        "y": 400.0,
                        "width": 400.0,
                        "height": 600.0,
                        "confidence": 0.9,
                        "class": "A",
                    }
                ],
                "visualization": None,
            },
            {
                "image": {"height": 960, "width": 1280},
                "predictions": [
                    {
                        "x": 200.0,
                        "y": 400.0,
                        "width": 400.0,
                        "height": 600.0,
                        "confidence": 0.9,
                        "class": "A",
                    }
                ],
                "visualization": None,
            },
        ]


@mock.patch.object(client, "load_static_inference_input")
def test_infer_from_api_v1_when_request_succeed_for_object_detection_with_visualisation(
    load_static_inference_input_mock: AsyncMock,
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    http_client.get_model_description = MagicMock()
    http_client.get_model_description.return_value = ModelDescription(
        model_id="some/1",
        task_type="object-detection",
        input_height=480,
        input_width=640,
    )
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    configuration = InferenceConfiguration(
        confidence_threshold=0.5, visualize_predictions=True
    )
    http_client.configure(inference_configuration=configuration)
    requests_mock.post(
        f"{api_url}/infer/object_detection",
        json={
            "image": {"height": 480, "width": 640},
            "predictions": [
                {
                    "x": 100.0,
                    "y": 200.0,
                    "width": 200.0,
                    "height": 300.0,
                    "confidence": 0.9,
                    "class": "A",
                }
            ],
            "visualization": "aGVsbG8=",
        },
    )

    # when
    result = http_client.infer_from_api_v1(
        inference_input="https://some/image.jpg", model_id="some/1"
    )

    # then
    assert result == {
        "image": {"height": 960, "width": 1280},
        "predictions": [
            {
                "x": 200.0,
                "y": 400.0,
                "width": 400.0,
                "height": 600.0,
                "confidence": 0.9,
                "class": "A",
            },
        ],
        "visualization": "aGVsbG8=",
    }
    assert requests_mock.request_history[0].json() == {
        "model_id": "some/1",
        "api_key": "my-api-key",
        "image": {"type": "base64", "value": "base64_image"},
        "visualize_predictions": True,
        "confidence": 0.5,
        "disable_active_learning": False,
    }


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_infer_from_api_v1_async_when_request_succeed_for_object_detection_with_visualisation(
    load_static_inference_input_async_mock: AsyncMock,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    http_client.get_model_description_async = AsyncMock()
    http_client.get_model_description_async.return_value = ModelDescription(
        model_id="some/1",
        task_type="object-detection",
        input_height=480,
        input_width=640,
    )
    load_static_inference_input_async_mock.return_value = [("base64_image", 0.5)]
    configuration = InferenceConfiguration(
        confidence_threshold=0.5, visualize_predictions=True
    )
    http_client.configure(inference_configuration=configuration)
    with aioresponses() as m:
        m.post(
            f"{api_url}/infer/object_detection",
            payload={
                "image": {"height": 480, "width": 640},
                "predictions": [
                    {
                        "x": 100.0,
                        "y": 200.0,
                        "width": 200.0,
                        "height": 300.0,
                        "confidence": 0.9,
                        "class": "A",
                    }
                ],
                "visualization": "aGVsbG8=",
            },
        )

        # when
        result = await http_client.infer_from_api_v1_async(
            inference_input="https://some/image.jpg", model_id="some/1"
        )

        # then
        assert result == {
            "image": {"height": 960, "width": 1280},
            "predictions": [
                {
                    "x": 200.0,
                    "y": 400.0,
                    "width": 400.0,
                    "height": 600.0,
                    "confidence": 0.9,
                    "class": "A",
                },
            ],
            "visualization": "aGVsbG8=",
        }


@mock.patch.object(client, "load_static_inference_input")
def test_ocr_image_when_single_image_given_in_v1_mode(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/doctr/ocr",
        json={
            "response": "Image text 1.",
            "time": 0.33,
        },
    )

    # when
    result = http_client.ocr_image(inference_input="/some/image.jpg")

    # then
    assert result == {
        "response": "Image text 1.",
        "time": 0.33,
    }, "Result must match the value returned by HTTP endpoint"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "image": {"type": "base64", "value": "base64_image"},
    }, "Request must contain API key and image encoded in standard format"


@mock.patch.object(client, "load_static_inference_input")
def test_ocr_image_when_trocr_selected(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/ocr/trocr",
        json={
            "response": "Image text 1.",
            "time": 0.33,
        },
    )

    # when
    result = http_client.ocr_image(inference_input="/some/image.jpg", model="trocr")

    # then
    assert result == {
        "response": "Image text 1.",
        "time": 0.33,
    }, "Result must match the value returned by HTTP endpoint"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "image": {"type": "base64", "value": "base64_image"},
    }, "Request must contain API key and image encoded in standard format"


@mock.patch.object(client, "load_static_inference_input")
def test_ocr_image_when_trocr_selected_in_specific_variant(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/ocr/trocr",
        json={
            "response": "Image text 1.",
            "time": 0.33,
        },
    )

    # when
    result = http_client.ocr_image(
        inference_input="/some/image.jpg", model="trocr", version="trocr-small-printed"
    )

    # then
    assert result == {
        "response": "Image text 1.",
        "time": 0.33,
    }, "Result must match the value returned by HTTP endpoint"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "image": {"type": "base64", "value": "base64_image"},
        "trocr_version_id": "trocr-small-printed",
    }, "Request must contain API key and image encoded in standard format"


@mock.patch.object(client, "load_static_inference_input")
def test_ocr_image_when_pp_ocr_selected(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/ocr/pp-ocr",
        json={
            "response": "Image text 1.",
            "time": 0.33,
        },
    )

    # when
    result = http_client.ocr_image(inference_input="/some/image.jpg", model="pp_ocr")

    # then
    assert result == {
        "response": "Image text 1.",
        "time": 0.33,
    }, "Result must match the value returned by HTTP endpoint"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "image": {"type": "base64", "value": "base64_image"},
    }, "Request must contain API key and image encoded in standard format"


@mock.patch.object(client, "load_static_inference_input")
def test_ocr_image_when_pp_ocr_selected_in_specific_variant(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/ocr/pp-ocr",
        json={
            "response": "Image text 1.",
            "time": 0.33,
        },
    )

    # when
    result = http_client.ocr_image(
        inference_input="/some/image.jpg", model="pp_ocr", version="medium"
    )

    # then
    assert result == {
        "response": "Image text 1.",
        "time": 0.33,
    }, "Result must match the value returned by HTTP endpoint"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "image": {"type": "base64", "value": "base64_image"},
        "pp_ocr_version_id": "medium",
    }, "Request must contain API key and image encoded in standard format"


@mock.patch.object(client, "load_static_inference_input")
def test_ocr_image_when_pp_ocr_selected_with_compound_version(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/ocr/pp-ocr",
        json={
            "response": "",
            "time": 0.33,
        },
    )

    # when
    result = http_client.ocr_image(
        inference_input="/some/image.jpg", model="pp_ocr", version="small-none"
    )

    # then
    assert result == {
        "response": "",
        "time": 0.33,
    }, "Result must match the value returned by HTTP endpoint"
    request_json = requests_mock.request_history[0].json()
    assert request_json == {
        "api_key": "my-api-key",
        "image": {"type": "base64", "value": "base64_image"},
        "pp_ocr_version_id": "small-none",
    }, "Request must carry the compound pp_ocr_version_id untouched"
    assert "quantize" not in request_json
    assert "language_codes" not in request_json


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_ocr_image_async_when_single_image_given_in_v1_mode(
    load_static_inference_input_async_mock: AsyncMock,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async_mock.return_value = [("base64_image", 0.5)]

    with aioresponses() as m:
        m.post(
            f"{api_url}/doctr/ocr",
            payload={
                "response": "Image text 1.",
                "time": 0.33,
            },
        )
        # when
        result = await http_client.ocr_image_async(inference_input="/some/image.jpg")

        # then
        assert result == {
            "response": "Image text 1.",
            "time": 0.33,
        }, "Result must match the value returned by HTTP endpoint"
        m.assert_called_with(
            f"{api_url}/doctr/ocr",
            "POST",
            json={
                "api_key": "my-api-key",
                "image": {"type": "base64", "value": "base64_image"},
            },
            params=None,
            data=None,
            headers={"Content-Type": "application/json"},
        )


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_ocr_image_async_when_trocr_selected(
    load_static_inference_input_async_mock: AsyncMock,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async_mock.return_value = [("base64_image", 0.5)]

    with aioresponses() as m:
        m.post(
            f"{api_url}/ocr/trocr",
            payload={
                "response": "Image text 1.",
                "time": 0.33,
            },
        )
        # when
        result = await http_client.ocr_image_async(
            inference_input="/some/image.jpg", model="trocr"
        )

        # then
        assert result == {
            "response": "Image text 1.",
            "time": 0.33,
        }, "Result must match the value returned by HTTP endpoint"
        m.assert_called_with(
            f"{api_url}/ocr/trocr",
            "POST",
            json={
                "api_key": "my-api-key",
                "image": {"type": "base64", "value": "base64_image"},
            },
            params=None,
            data=None,
            headers={"Content-Type": "application/json"},
        )


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_ocr_image_async_when_trocr_selected_in_specific_variant(
    load_static_inference_input_async_mock: AsyncMock,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async_mock.return_value = [("base64_image", 0.5)]

    with aioresponses() as m:
        m.post(
            f"{api_url}/ocr/trocr",
            payload={
                "response": "Image text 1.",
                "time": 0.33,
            },
        )
        # when
        result = await http_client.ocr_image_async(
            inference_input="/some/image.jpg",
            model="trocr",
            version="trocr-small-printed",
        )

        # then
        assert result == {
            "response": "Image text 1.",
            "time": 0.33,
        }, "Result must match the value returned by HTTP endpoint"
        m.assert_called_with(
            f"{api_url}/ocr/trocr",
            "POST",
            json={
                "api_key": "my-api-key",
                "image": {"type": "base64", "value": "base64_image"},
                "trocr_version_id": "trocr-small-printed",
            },
            params=None,
            data=None,
            headers={"Content-Type": "application/json"},
        )


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_ocr_image_async_when_pp_ocr_selected(
    load_static_inference_input_async_mock: AsyncMock,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async_mock.return_value = [("base64_image", 0.5)]

    with aioresponses() as m:
        m.post(
            f"{api_url}/ocr/pp-ocr",
            payload={
                "response": "Image text 1.",
                "time": 0.33,
            },
        )
        # when
        result = await http_client.ocr_image_async(
            inference_input="/some/image.jpg", model="pp_ocr"
        )

        # then
        assert result == {
            "response": "Image text 1.",
            "time": 0.33,
        }, "Result must match the value returned by HTTP endpoint"
        m.assert_called_with(
            f"{api_url}/ocr/pp-ocr",
            "POST",
            json={
                "api_key": "my-api-key",
                "image": {"type": "base64", "value": "base64_image"},
            },
            params=None,
            data=None,
            headers={"Content-Type": "application/json"},
        )


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_ocr_image_async_when_pp_ocr_selected_in_specific_variant(
    load_static_inference_input_async_mock: AsyncMock,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async_mock.return_value = [("base64_image", 0.5)]

    with aioresponses() as m:
        m.post(
            f"{api_url}/ocr/pp-ocr",
            payload={
                "response": "Image text 1.",
                "time": 0.33,
            },
        )
        # when
        result = await http_client.ocr_image_async(
            inference_input="/some/image.jpg",
            model="pp_ocr",
            version="medium",
        )

        # then
        assert result == {
            "response": "Image text 1.",
            "time": 0.33,
        }, "Result must match the value returned by HTTP endpoint"
        m.assert_called_with(
            f"{api_url}/ocr/pp-ocr",
            "POST",
            json={
                "api_key": "my-api-key",
                "image": {"type": "base64", "value": "base64_image"},
                "pp_ocr_version_id": "medium",
            },
            params=None,
            data=None,
            headers={"Content-Type": "application/json"},
        )


@mock.patch.object(client, "load_static_inference_input")
def test_ocr_image_when_single_image_given_in_v0_mode(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "https://infer.roboflow.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/doctr/ocr?api_key=my-api-key",
        json={
            "response": "Image text 1.",
            "time": 0.33,
        },
    )

    # when
    result = http_client.ocr_image(inference_input="/some/image.jpg")

    # then
    assert result == {
        "response": "Image text 1.",
        "time": 0.33,
    }, "Result must match the value returned by HTTP endpoint"
    assert requests_mock.request_history[0].json() == {
        "image": {"type": "base64", "value": "base64_image"},
    }, "Request must image encoded in standard format"


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_ocr_image_async_when_single_image_given_in_v0_mode(
    load_static_inference_input_async_mock: AsyncMock,
) -> None:
    api_url = "https://infer.roboflow.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async_mock.return_value = [("base64_image", 0.5)]

    with aioresponses() as m:
        m.post(
            f"{api_url}/doctr/ocr?api_key=my-api-key",
            payload={
                "response": "Image text 1.",
                "time": 0.33,
            },
        )

        # when
        result = await http_client.ocr_image_async(inference_input="/some/image.jpg")

        # then
        assert result == {
            "response": "Image text 1.",
            "time": 0.33,
        }, "Result must match the value returned by HTTP endpoint"
        m.assert_called_with(
            f"{api_url}/doctr/ocr?api_key=my-api-key",
            "POST",
            json={
                "image": {"type": "base64", "value": "base64_image"},
            },
            params=None,
            data=None,
            headers={"Content-Type": "application/json"},
        )


@mock.patch.object(client, "load_static_inference_input")
def test_ocr_image_when_multiple_images_given(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [
        ("base64_image_1", 0.5),
        ("base64_image_2", 0.6),
    ]
    requests_mock.post(
        f"{api_url}/doctr/ocr",
        response_list=[
            {
                "json": {
                    "response": "Image text 1.",
                    "time": 0.33,
                }
            },
            {
                "json": {
                    "response": "Image text 2.",
                    "time": 0.33,
                }
            },
        ],
    )

    # when
    result = http_client.ocr_image(inference_input=["/some/image.jpg"] * 2)

    # then
    assert result == [
        {
            "response": "Image text 1.",
            "time": 0.33,
        },
        {
            "response": "Image text 2.",
            "time": 0.33,
        },
    ], "Result must match the value returned by HTTP endpoint"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "image": {"type": "base64", "value": "base64_image_1"},
    }, "First request must contain API key and first image encoded in standard format"
    assert requests_mock.request_history[1].json() == {
        "api_key": "my-api-key",
        "image": {"type": "base64", "value": "base64_image_2"},
    }, "Second request must contain API key and second image encoded in standard format"


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_ocr_image_async_when_multiple_images_given(
    load_static_inference_input_async: AsyncMock,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async.return_value = [
        ("base64_image_1", 0.5),
        ("base64_image_2", 0.6),
    ]

    with aioresponses() as m:
        m.post(
            f"{api_url}/doctr/ocr",
            payload={
                "response": "Image text 1.",
                "time": 0.33,
            },
        )
        m.post(
            f"{api_url}/doctr/ocr",
            payload={
                "response": "Image text 1.",
                "time": 0.33,
            },
        )

        # when
        result = await http_client.ocr_image_async(
            inference_input=["/some/image.jpg"] * 2
        )

        # then
        assert result == [
            {
                "response": "Image text 1.",
                "time": 0.33,
            },
            {
                "response": "Image text 1.",
                "time": 0.33,
            },
        ], "Result must match the value returned by HTTP endpoint"


@mock.patch.object(client, "load_static_inference_input")
def test_ocr_image_when_faulty_response_returned(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/doctr/ocr",
        json={
            "message": "Cannot load DocTR model.",
        },
        status_code=500,
    )

    with pytest.raises(HTTPCallErrorError):
        _ = http_client.ocr_image(inference_input="/some/image.jpg")


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_ocr_image_async_hen_faulty_response_returned(
    load_static_inference_input_async_mock: MagicMock,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async_mock.return_value = [("base64_image", 0.5)]

    with aioresponses() as m:
        m.post(
            f"{api_url}/doctr/ocr",
            payload={"message": "Cannot load DocTR model."},
            status=500,
        )

        # when
        with pytest.raises(HTTPCallErrorError):
            _ = await http_client.ocr_image_async(inference_input="/some/image.jpg")


@mock.patch.object(client, "load_static_inference_input")
def test_get_clip_image_embeddings_when_single_image_given_in_v1_mode(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    expected_prediction = {
        "frame_id": None,
        "time": 0.05899370899714995,
        "embeddings": [
            [
                0.38750073313713074,
                -0.1737658828496933,
                -0.6624148488044739,
                0.129795640707016,
                0.10291421413421631,
                0.42692098021507263,
                -0.07305282354354858,
                0.030459187924861908,
            ]
        ],
    }
    requests_mock.post(
        f"{api_url}/clip/embed_image",
        json=expected_prediction,
    )

    # when
    result = http_client.get_clip_image_embeddings(inference_input="/some/image.jpg")

    # then
    assert (
        result == expected_prediction
    ), "Result must match the value returned by HTTP endpoint"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "image": {"type": "base64", "value": "base64_image"},
    }, "Request must contain API key and image encoded in standard format"


@mock.patch.object(client, "load_static_inference_input")
def test_get_clip_image_embeddings_sends_outbound_forwarding_authority_when_context_is_set(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given - get_clip_image_embeddings routes through the shared _post_images
    # path, so this pins the seam every other _post_images caller relies on
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/clip/embed_image",
        json={"frame_id": None, "time": 0.1, "embeddings": [[0.1]]},
    )
    token = outbound_service_secret.set("ctx-secret")

    try:
        # when
        http_client.get_clip_image_embeddings(inference_input="/some/image.jpg")
    finally:
        outbound_service_secret.reset(token)

    # then
    sent_url = requests_mock.request_history[0].url
    assert "countinference=False" in sent_url
    assert "service_secret=ctx-secret" in sent_url


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_get_clip_image_embeddings_async_when_single_image_given_in_v1_mode(
    load_static_inference_input_async_mock: AsyncMock,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async_mock.return_value = [("base64_image", 0.5)]
    expected_prediction = {
        "frame_id": None,
        "time": 0.05899370899714995,
        "embeddings": [
            [
                0.38750073313713074,
                -0.1737658828496933,
                -0.6624148488044739,
                0.129795640707016,
                0.10291421413421631,
                0.42692098021507263,
                -0.07305282354354858,
                0.030459187924861908,
            ]
        ],
    }

    with aioresponses() as m:
        m.post(
            f"{api_url}/clip/embed_image",
            payload=expected_prediction,
        )

        # when
        result = await http_client.get_clip_image_embeddings_async(
            inference_input="/some/image.jpg"
        )

        # then
        assert (
            result == expected_prediction
        ), "Result must match the value returned by HTTP endpoint"
        m.assert_called_with(
            f"{api_url}/clip/embed_image",
            "POST",
            params=None,
            data=None,
            json={
                "api_key": "my-api-key",
                "image": {"type": "base64", "value": "base64_image"},
            },
            headers={"Content-Type": "application/json"},
        )


@mock.patch.object(client, "load_static_inference_input")
def test_get_clip_image_embeddings_when_single_image_given_in_v0_mode(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "https://infer.roboflow.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    expected_prediction = {
        "frame_id": None,
        "time": 0.05899370899714995,
        "embeddings": [
            [
                0.38750073313713074,
                -0.1737658828496933,
                -0.6624148488044739,
                0.129795640707016,
                0.10291421413421631,
                0.42692098021507263,
                -0.07305282354354858,
                0.030459187924861908,
            ]
        ],
    }
    requests_mock.post(
        f"{api_url}/clip/embed_image?api_key=my-api-key",
        json=expected_prediction,
    )

    # when
    result = http_client.get_clip_image_embeddings(
        inference_input="/some/image.jpg", clip_version="ViT-B-32"
    )

    # then
    assert (
        result == expected_prediction
    ), "Result must match the value returned by HTTP endpoint"
    assert requests_mock.request_history[0].json() == {
        "image": {"type": "base64", "value": "base64_image"},
        "clip_version_id": "ViT-B-32",
    }, "Request must contain image encoded in standard format"


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_get_clip_image_embeddings_async_when_single_image_given_in_v0_mode(
    load_static_inference_input_async_mock: AsyncMock,
) -> None:
    api_url = "https://infer.roboflow.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async_mock.return_value = [("base64_image", 0.5)]
    expected_prediction = {
        "frame_id": None,
        "time": 0.05899370899714995,
        "embeddings": [
            [
                0.38750073313713074,
                -0.1737658828496933,
                -0.6624148488044739,
                0.129795640707016,
                0.10291421413421631,
                0.42692098021507263,
                -0.07305282354354858,
                0.030459187924861908,
            ]
        ],
    }

    with aioresponses() as m:
        m.post(
            f"{api_url}/clip/embed_image?api_key=my-api-key",
            payload=expected_prediction,
        )

        # when
        result = await http_client.get_clip_image_embeddings_async(
            inference_input="/some/image.jpg",
            clip_version="ViT-B-32",
        )

        # then
        assert (
            result == expected_prediction
        ), "Result must match the value returned by HTTP endpoint"
        m.assert_called_with(
            f"{api_url}/clip/embed_image?api_key=my-api-key",
            "POST",
            params=None,
            data=None,
            json={
                "image": {"type": "base64", "value": "base64_image"},
                "clip_version_id": "ViT-B-32",
            },
            headers={"Content-Type": "application/json"},
        )


@mock.patch.object(client, "load_static_inference_input")
def test_get_clip_image_embeddings_when_faulty_response_returned(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/clip/embed_image",
        json={
            "message": "Cannot load Clip model.",
        },
        status_code=500,
    )

    with pytest.raises(HTTPCallErrorError):
        _ = http_client.get_clip_image_embeddings(inference_input="/some/image.jpg")


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_get_clip_image_embeddings_when_faulty_response_returned(
    load_static_inference_input_async_mock: AsyncMock,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async_mock.return_value = [("base64_image", 0.5)]

    with aioresponses() as m:
        m.post(
            f"{api_url}/clip/embed_image",
            payload={
                "message": "Cannot load Clip model.",
            },
            status=500,
        )

        with pytest.raises(HTTPCallErrorError):
            _ = await http_client.get_clip_image_embeddings_async(
                inference_input="/some/image.jpg"
            )


def test_get_clip_text_embeddings_when_single_text_given(
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    expected_prediction = {
        "frame_id": None,
        "time": 0.05899370899714995,
        "embeddings": [
            [
                0.38750073313713074,
                -0.1737658828496933,
                -0.6624148488044739,
                0.129795640707016,
                0.10291421413421631,
                0.42692098021507263,
                -0.07305282354354858,
                0.030459187924861908,
            ]
        ],
    }
    requests_mock.post(
        f"{api_url}/clip/embed_text",
        json=expected_prediction,
    )

    # when
    result = http_client.get_clip_text_embeddings(text="some", clip_version="ViT-B-32")

    # then
    assert (
        result == expected_prediction
    ), "Result must match the value returned by HTTP endpoint"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "text": "some",
        "clip_version_id": "ViT-B-32",
    }, "Request must contain API key and text"


@pytest.mark.asyncio
async def test_get_clip_text_embeddings_async_when_single_text_given() -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    collector = RemoteProcessingTimeCollector()
    token = remote_processing_times.set(collector)
    expected_prediction = {
        "frame_id": None,
        "time": 0.05899370899714995,
        "embeddings": [
            [
                0.38750073313713074,
                -0.1737658828496933,
                -0.6624148488044739,
                0.129795640707016,
                0.10291421413421631,
                0.42692098021507263,
                -0.07305282354354858,
                0.030459187924861908,
            ]
        ],
    }

    try:
        with aioresponses() as m:
            m.post(
                f"{api_url}/clip/embed_text",
                payload=expected_prediction,
                headers={
                    "X-Processing-Time": "1.5",
                    "X-Model-Id": "clip/ViT-B-32",
                    "X-Model-Cold-Start": "true",
                    "X-Model-Load-Time": "3.2",
                },
            )

            # when
            result = await http_client.get_clip_text_embeddings_async(
                text="some", clip_version="ViT-B-32"
            )
    finally:
        remote_processing_times.reset(token)

    # then
    assert (
        result == expected_prediction
    ), "Result must match the value returned by HTTP endpoint"
    m.assert_called_with(
        f"{api_url}/clip/embed_text",
        "POST",
        data=None,
        json={
            "api_key": "my-api-key",
            "text": "some",
            "clip_version_id": "ViT-B-32",
        },
        headers={"Content-Type": "application/json"},
        params=None,
    )
    assert collector.drain() == [("ViT-B-32", 1.5)]
    assert collector.snapshot_model_ids() == {"clip/ViT-B-32"}
    assert collector.snapshot_cold_start_count() == 1
    assert abs(collector.snapshot_cold_start_total_load_time() - 3.2) < 1e-9
    assert collector.snapshot_cold_start_entries() == [("clip/ViT-B-32", 3.2)]


def test_get_clip_text_embeddings_when_faulty_response_returned(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}/clip/embed_text",
        json={
            "message": "Cannot load Clip model.",
        },
        status_code=500,
    )

    with pytest.raises(HTTPCallErrorError):
        _ = http_client.get_clip_text_embeddings(text="some")


@pytest.mark.asyncio
async def test_get_clip_text_embeddings_async_when_faulty_response_returned() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.post(
            f"{api_url}/clip/embed_text",
            payload={
                "message": "Cannot load Clip model.",
            },
            status=500,
        )

        with pytest.raises(HTTPCallErrorError):
            _ = await http_client.get_clip_text_embeddings_async(text="some")


def test_clip_compare_when_invalid_subject_given() -> None:
    # given
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="http://some.com")

    # when
    with pytest.raises(InvalidParameterError):
        _ = http_client.clip_compare(
            subject="/some/image.jpg", prompt=["dog", "house"], subject_type="unknown"
        )


@pytest.mark.asyncio
async def test_clip_compare_async_when_invalid_subject_given() -> None:
    # given
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="http://some.com")

    # when
    with pytest.raises(InvalidParameterError):
        _ = await http_client.clip_compare_async(
            subject="/some/image.jpg", prompt=["dog", "house"], subject_type="unknown"
        )


def test_clip_compare_when_invalid_prompt_given() -> None:
    # given
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="http://some.com")

    # when
    with pytest.raises(InvalidParameterError):
        _ = http_client.clip_compare(
            subject="/some/image.jpg", prompt=["dog", "house"], prompt_type="unknown"
        )


@pytest.mark.asyncio
async def test_clip_compare_async_when_invalid_prompt_given() -> None:
    # given
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="http://some.com")

    # when
    with pytest.raises(InvalidParameterError):
        _ = await http_client.clip_compare_async(
            subject="/some/image.jpg", prompt=["dog", "house"], prompt_type="unknown"
        )


def test_clip_compare_when_both_prompt_and_subject_are_texts(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}/clip/compare",
        json={
            "frame_id": None,
            "time": 0.1435863340011565,
            "similarity": [0.8963012099266052, 0.8830886483192444],
        },
    )

    # when
    result = http_client.clip_compare(
        subject="some",
        prompt=["dog", "house"],
        subject_type="text",
        prompt_type="text",
        clip_version="ViT-B-32",
    )

    # then
    assert result == {
        "frame_id": None,
        "time": 0.1435863340011565,
        "similarity": [0.8963012099266052, 0.8830886483192444],
    }, "Result must match the value returned by HTTP endpoint"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "subject": "some",
        "prompt": ["dog", "house"],
        "prompt_type": "text",
        "subject_type": "text",
        "clip_version_id": "ViT-B-32",
    }, "Request must contain API key, subject and prompt types as text, exact values of subject and list of prompt values"


@pytest.mark.asyncio
async def test_clip_compare_async_when_both_prompt_and_subject_are_texts() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    collector = RemoteProcessingTimeCollector()
    token = remote_processing_times.set(collector)

    try:
        with aioresponses() as m:
            m.post(
                f"{api_url}/clip/compare",
                payload={
                    "frame_id": None,
                    "time": 0.1435863340011565,
                    "similarity": [0.8963012099266052, 0.8830886483192444],
                },
                headers={
                    "X-Processing-Time": "1.5",
                    "X-Model-Id": "clip/ViT-B-32",
                    "X-Model-Cold-Start": "true",
                    "X-Model-Load-Time": "3.2",
                },
            )
            # when
            result = await http_client.clip_compare_async(
                subject="some",
                prompt=["dog", "house"],
                subject_type="text",
                prompt_type="text",
                clip_version="ViT-B-32",
            )
    finally:
        remote_processing_times.reset(token)

    # then
    assert result == {
        "frame_id": None,
        "time": 0.1435863340011565,
        "similarity": [0.8963012099266052, 0.8830886483192444],
    }, "Result must match the value returned by HTTP endpoint"
    m.assert_called_with(
        f"{api_url}/clip/compare",
        "POST",
        json={
            "api_key": "my-api-key",
            "subject": "some",
            "prompt": ["dog", "house"],
            "prompt_type": "text",
            "subject_type": "text",
            "clip_version_id": "ViT-B-32",
        },
        params=None,
        headers={"Content-Type": "application/json"},
    )
    assert collector.drain() == [("ViT-B-32", 1.5)]
    assert collector.snapshot_model_ids() == {"clip/ViT-B-32"}
    assert collector.snapshot_cold_start_count() == 1
    assert abs(collector.snapshot_cold_start_total_load_time() - 3.2) < 1e-9
    assert collector.snapshot_cold_start_entries() == [("clip/ViT-B-32", 3.2)]


@mock.patch.object(client, "load_static_inference_input")
def test_clip_compare_when_mixed_input_is_given(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.side_effect = [[("base64_image_1", 0.5)]]
    requests_mock.post(
        f"{api_url}/clip/compare",
        json={
            "frame_id": None,
            "time": 0.1435863340011565,
            "similarity": [0.8963012099266052, 0.8830886483192444],
        },
    )

    # when
    result = http_client.clip_compare(
        subject="/some/image.jpg",
        prompt=["dog", "house"],
    )

    # then
    assert result == {
        "frame_id": None,
        "time": 0.1435863340011565,
        "similarity": [0.8963012099266052, 0.8830886483192444],
    }, "Result must match the value returned by HTTP endpoint"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "subject": {"type": "base64", "value": "base64_image_1"},
        "prompt": ["dog", "house"],
        "prompt_type": "text",
        "subject_type": "image",
    }, "Request must contain API key, subject and prompt types as text, exact values of subject and list of prompt values"


@mock.patch.object(client, "load_static_inference_input")
def test_clip_compare_sends_the_billing_parameters_when_configured(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given - clip_compare builds its request by hand rather than through
    # _post_images, so it has to serialize the configuration on its own
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    http_client.configure(
        InferenceConfiguration(count_inference=False, service_secret="my-secret")
    )
    load_static_inference_input_mock.side_effect = [[("base64_image_1", 0.5)]]
    requests_mock.post(f"{api_url}/clip/compare", json={"similarity": [0.5]})

    # when
    http_client.clip_compare(subject="/some/image.jpg", prompt=["dog"])

    # then
    sent_url = requests_mock.request_history[0].url
    assert "countinference=False" in sent_url
    assert "service_secret=my-secret" in sent_url


@mock.patch.object(client, "load_static_inference_input")
def test_clip_compare_sends_outbound_forwarding_authority_when_context_is_set(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given - a bare client, with no billing configuration of its own
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.side_effect = [[("base64_image_1", 0.5)]]
    requests_mock.post(f"{api_url}/clip/compare", json={"similarity": [0.5]})
    token = outbound_service_secret.set("ctx-secret")

    try:
        # when
        http_client.clip_compare(subject="/some/image.jpg", prompt=["dog"])
    finally:
        outbound_service_secret.reset(token)

    # then
    sent_url = requests_mock.request_history[0].url
    assert "countinference=False" in sent_url
    assert "service_secret=ctx-secret" in sent_url


@mock.patch.object(client, "load_static_inference_input")
def test_clip_compare_sends_no_billing_parameters_without_context_or_configuration(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given - neither an outbound context nor explicit configuration is set
    assert outbound_service_secret.get() is None
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.side_effect = [[("base64_image_1", 0.5)]]
    requests_mock.post(f"{api_url}/clip/compare", json={"similarity": [0.5]})

    # when
    http_client.clip_compare(subject="/some/image.jpg", prompt=["dog"])

    # then
    sent_url = requests_mock.request_history[0].url.lower()
    assert "countinference" not in sent_url
    assert "service_secret" not in sent_url


@pytest.mark.parametrize("endpoint", ["/clip/compare", "/infer/lmm"])
def test_core_model_requests_forward_source_context(
    monkeypatch, requests_mock: Mocker, endpoint: str
) -> None:
    """Forward origin tags through both hand-built and shared model requests.

    Args:
        monkeypatch: Fixture replacing image encoding.
        requests_mock (Mocker): HTTP request recorder.
        endpoint (str): Core model endpoint to exercise.
    """
    monkeypatch.setattr(
        client, "load_static_inference_input", lambda **_: [("base64_image", None)]
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="http://some.com")
    requests_mock.post(f"http://some.com{endpoint}", json={"similarity": [0.5]})
    token = usage_source_tags.set({"source": "app", "source_info": "workflowEvals"})
    try:
        if endpoint == "/clip/compare":
            http_client.clip_compare(subject="cat", prompt="dog", subject_type="text")
        else:
            http_client.infer_lmm(inference_input="image", model_id="qwen-pretrains/2")
    finally:
        usage_source_tags.reset(token)

    request = requests_mock.request_history[0]
    assert request.json()["source"] == "app"
    assert request.json()["source_info"] == "workflowEvals"
    assert request.qs["source_info"] == ["workflowevals"]
    assert request.qs["source_info_origin"] == ["context"]
    assert "countinference" not in request.qs


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["/clip/compare", "/infer/lmm"])
async def test_async_core_model_requests_forward_source_context(
    monkeypatch, endpoint: str
) -> None:
    """Forward attribution through asynchronous core model requests.

    Args:
        monkeypatch: Fixture replacing asynchronous image encoding.
        endpoint (str): Core model endpoint to exercise.
    """
    monkeypatch.setattr(
        client,
        "load_static_inference_input_async",
        AsyncMock(return_value=[("base64_image", None)]),
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="http://some.com")
    url = (
        f"http://some.com{endpoint}?source=app&source_info=workflowEvals"
        "&source_info_origin=context"
    )
    token = usage_source_tags.set({"source": "app", "source_info": "workflowEvals"})
    try:
        with aioresponses() as responses:
            responses.post(url, payload={"similarity": [0.5]})
            if endpoint == "/clip/compare":
                await http_client.clip_compare_async(
                    subject="cat", prompt="dog", subject_type="text"
                )
            else:
                await http_client.infer_lmm_async(
                    inference_input="image", model_id="qwen-pretrains/2"
                )
            body = responses.requests[("POST", URL(url))][0].kwargs["json"]
    finally:
        usage_source_tags.reset(token)

    assert body["source"] == "app"
    assert body["source_info"] == "workflowEvals"


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_clip_compare_when_mixed_input_is_given(
    load_static_inference_input_async_mock: AsyncMock,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async_mock.side_effect = [[("base64_image_1", 0.5)]]

    with aioresponses() as m:
        m.post(
            f"{api_url}/clip/compare",
            payload={
                "frame_id": None,
                "time": 0.1435863340011565,
                "similarity": [0.8963012099266052, 0.8830886483192444],
            },
        )

        # when
        result = await http_client.clip_compare_async(
            subject="/some/image.jpg",
            prompt=["dog", "house"],
        )

        # then
        assert result == {
            "frame_id": None,
            "time": 0.1435863340011565,
            "similarity": [0.8963012099266052, 0.8830886483192444],
        }, "Result must match the value returned by HTTP endpoint"
        m.assert_called_with(
            f"{api_url}/clip/compare",
            "POST",
            json={
                "api_key": "my-api-key",
                "subject": {"type": "base64", "value": "base64_image_1"},
                "prompt": ["dog", "house"],
                "prompt_type": "text",
                "subject_type": "image",
            },
            params=None,
            headers={"Content-Type": "application/json"},
        )


@mock.patch.object(client, "load_static_inference_input")
def test_clip_compare_when_both_prompt_and_subject_are_images(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.side_effect = [
        [("base64_image_1", 0.5)],
        [("base64_image_2", 0.5), ("base64_image_3", 0.5)],
    ]
    requests_mock.post(
        f"{api_url}/clip/compare",
        json={
            "frame_id": None,
            "time": 0.1435863340011565,
            "similarity": [0.8963012099266052, 0.8830886483192444],
        },
    )

    # when
    result = http_client.clip_compare(
        subject="/some/image_1.jpg",
        prompt=["/some/image_2.jpg", "/some/image_3.jpg"],
        subject_type="image",
        prompt_type="image",
    )

    # then
    assert result == {
        "frame_id": None,
        "time": 0.1435863340011565,
        "similarity": [0.8963012099266052, 0.8830886483192444],
    }, "Result must match the value returned by HTTP endpoint"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "subject": {"type": "base64", "value": "base64_image_1"},
        "prompt": [
            {"type": "base64", "value": "base64_image_2"},
            {"type": "base64", "value": "base64_image_3"},
        ],
        "prompt_type": "image",
        "subject_type": "image",
    }, "Request must contain API key, subject and prompt types as image, and encoded image - image 1 as subject, images 2 and 3 as prompt"


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_clip_compare_when_both_prompt_and_subject_are_images(
    load_static_inference_input_async_mock: MagicMock,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async_mock.side_effect = [
        [("base64_image_1", 0.5)],
        [("base64_image_2", 0.5), ("base64_image_3", 0.5)],
    ]

    with aioresponses() as m:
        m.post(
            f"{api_url}/clip/compare",
            payload={
                "frame_id": None,
                "time": 0.1435863340011565,
                "similarity": [0.8963012099266052, 0.8830886483192444],
            },
        )

        # when
        result = await http_client.clip_compare_async(
            subject="/some/image_1.jpg",
            prompt=["/some/image_2.jpg", "/some/image_3.jpg"],
            subject_type="image",
            prompt_type="image",
        )

        # then
        assert result == {
            "frame_id": None,
            "time": 0.1435863340011565,
            "similarity": [0.8963012099266052, 0.8830886483192444],
        }, "Result must match the value returned by HTTP endpoint"
        m.assert_called_with(
            f"{api_url}/clip/compare",
            "POST",
            json={
                "api_key": "my-api-key",
                "subject": {"type": "base64", "value": "base64_image_1"},
                "prompt": [
                    {"type": "base64", "value": "base64_image_2"},
                    {"type": "base64", "value": "base64_image_3"},
                ],
                "prompt_type": "image",
                "subject_type": "image",
            },
            params=None,
            headers={"Content-Type": "application/json"},
        )


def test_clip_compare_when_faulty_response_returned(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}/clip/compare",
        json={
            "message": "Cannot load Clip model.",
        },
        status_code=500,
    )

    with pytest.raises(HTTPCallErrorError):
        _ = http_client.clip_compare(
            subject="some", prompt=["dog", "house"], subject_type="text"
        )


@pytest.mark.asyncio
async def test_clip_compare_when_faulty_response_returned() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    with aioresponses() as m:
        m.post(
            f"{api_url}/clip/compare",
            payload={
                "message": "Cannot load Clip model.",
            },
            status=500,
        )

        # when
        with pytest.raises(HTTPCallErrorError):
            _ = await http_client.clip_compare_async(
                subject="some", prompt=["dog", "house"], subject_type="text"
            )


@pytest.mark.parametrize(
    "legacy_endpoints, endpoint_to_use, parameter_name",
    [
        (True, "/infer/workflows/my_workspace/my_workflow", "workflow_name"),
        (False, "/my_workspace/workflows/my_workflow", "workflow_id"),
    ],
)
def test_infer_from_workflow_when_v0_mode_used(
    requests_mock: Mocker,
    legacy_endpoints: bool,
    endpoint_to_use: str,
    parameter_name: str,
) -> None:
    # given
    api_url = "http://infer.roboflow.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}{endpoint_to_use}",
        json={
            "outputs": [{"some": 3, "other": [1, {"a": "b"}]}],
        },
    )
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    result = method(
        workspace_name="my_workspace",
        **{parameter_name: "my_workflow"},
    )

    # then
    assert result == [
        {"some": 3, "other": [1, {"a": "b"}]}
    ], "Response from API must be properly decoded"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "inputs": {},
        "use_cache": True,
        "enable_profiling": False,
    }, "Request payload must contain api key and inputs"


@pytest.mark.parametrize(
    "legacy_endpoints",
    [(True,), (False,)],
)
@mock.patch.object(executors, "requests")
def test_infer_from_workflow_when_connection_error_to_be_retried_successfully(
    requests_mock: MagicMock,
    legacy_endpoints: bool,
) -> None:
    # given
    api_url = "http://infer.roboflow.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    valid_response = Response()
    valid_response.status_code = 200
    valid_response._content = json.dumps(
        {"outputs": [{"some": 3, "other": [1, {"a": "b"}]}]}
    ).encode("utf-8")
    requests_mock.exceptions.ConnectionError = requests.exceptions.ConnectionError
    requests_mock.post.side_effect = [ConnectionError, valid_response]
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    result = method(
        workspace_name="my_workspace",
        workflow_name="my_workflow",
    )

    # then
    assert result == [
        {"some": 3, "other": [1, {"a": "b"}]}
    ], "Response from API must be properly decoded"


@pytest.mark.parametrize(
    "legacy_endpoints",
    [(True,), (False,)],
)
@mock.patch.object(executors, "requests")
def test_infer_from_workflow_when_connection_error_cannot_be_retried_successfully(
    requests_mock: MagicMock,
    legacy_endpoints: bool,
) -> None:
    # given
    api_url = "http://infer.roboflow.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.exceptions.ConnectionError = requests.exceptions.ConnectionError
    requests_mock.post.side_effect = ConnectionError
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    with pytest.raises(HTTPClientError):
        _ = method(
            workspace_name="my_workspace",
            workflow_name="my_workflow",
        )


@pytest.mark.parametrize(
    "legacy_endpoints",
    [(True,), (False,)],
)
@mock.patch.object(executors, "requests")
def test_infer_from_workflow_when_connection_error_happens_and_retries_disabled(
    requests_mock: MagicMock,
    legacy_endpoints: bool,
) -> None:
    # given
    api_url = "http://infer.roboflow.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    config = InferenceConfiguration(workflow_run_retries_enabled=False)
    http_client.configure(config)
    requests_mock.exceptions.ConnectionError = requests.exceptions.ConnectionError
    valid_response = Response()
    valid_response.url = api_url
    valid_response.status_code = 200
    valid_response._content = json.dumps(
        {"outputs": [{"some": 3, "other": [1, {"a": "b"}]}]}
    ).encode("utf-8")
    requests_mock.exceptions.ConnectionError = requests.exceptions.ConnectionError
    requests_mock.post.side_effect = [ConnectionError, valid_response]
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    with pytest.raises(HTTPClientError):
        _ = method(
            workspace_name="my_workspace",
            workflow_name="my_workflow",
        )


@pytest.mark.parametrize(
    "legacy_endpoints",
    [(True,), (False,)],
)
@mock.patch.object(executors, "requests")
def test_infer_from_workflow_when_transient_error_to_be_retried_successfully(
    requests_mock: MagicMock,
    legacy_endpoints: bool,
) -> None:
    # given
    api_url = "http://infer.roboflow.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    invalid_response = Response()
    invalid_response.status_code = 503
    valid_response = Response()
    valid_response.status_code = 200
    valid_response._content = json.dumps(
        {"outputs": [{"some": 3, "other": [1, {"a": "b"}]}]}
    ).encode("utf-8")
    requests_mock.exceptions.ConnectionError = requests.exceptions.ConnectionError
    requests_mock.post.side_effect = [
        invalid_response,
        invalid_response,
        valid_response,
    ]
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    result = method(
        workspace_name="my_workspace",
        workflow_name="my_workflow",
    )

    # then
    assert result == [
        {"some": 3, "other": [1, {"a": "b"}]}
    ], "Response from API must be properly decoded"


@pytest.mark.parametrize(
    "legacy_endpoints",
    [(True,), (False,)],
)
@mock.patch.object(executors, "requests")
def test_infer_from_workflow_when_transient_error_happens_with_retries_disabled(
    requests_mock: MagicMock,
    legacy_endpoints: bool,
) -> None:
    # given
    api_url = "http://infer.roboflow.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    config = InferenceConfiguration(workflow_run_retries_enabled=False)
    http_client.configure(config)
    invalid_response = Response()
    invalid_response.url = api_url
    invalid_response.status_code = 503
    valid_response = Response()
    valid_response.url = api_url
    valid_response.status_code = 200
    valid_response._content = json.dumps(
        {"outputs": [{"some": 3, "other": [1, {"a": "b"}]}]}
    ).encode("utf-8")
    requests_mock.exceptions.ConnectionError = requests.exceptions.ConnectionError
    requests_mock.post.side_effect = [
        invalid_response,
        invalid_response,
        valid_response,
    ]
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = method(
            workspace_name="my_workspace",
            workflow_name="my_workflow",
        )


@pytest.mark.parametrize(
    "legacy_endpoints",
    [(True,), (False,)],
)
@mock.patch.object(executors, "requests")
def test_infer_from_workflow_when_transient_error_cannot_be_retried_successfully(
    requests_mock: MagicMock,
    legacy_endpoints: bool,
) -> None:
    # given
    api_url = "http://infer.roboflow.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    invalid_response = Response()
    invalid_response.status_code = 503
    requests_mock.post.side_effect = [invalid_response] * 3
    requests_mock.exceptions.ConnectionError = requests.exceptions.ConnectionError
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = method(
            workspace_name="my_workspace",
            workflow_name="my_workflow",
        )


@pytest.mark.parametrize(
    "legacy_endpoints",
    [(True,), (False,)],
)
@mock.patch.object(executors, "requests")
def test_infer_from_workflow_when_non_transient_error_occurred(
    requests_mock: MagicMock,
    legacy_endpoints: bool,
) -> None:
    # given
    api_url = "http://infer.roboflow.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    invalid_response = Response()
    invalid_response.url = api_url
    invalid_response.status_code = 500
    requests_mock.post.return_value = invalid_response
    requests_mock.exceptions.ConnectionError = requests.exceptions.ConnectionError
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = method(
            workspace_name="my_workspace",
            workflow_name="my_workflow",
        )


@pytest.mark.parametrize(
    "legacy_endpoints, endpoint_to_use, parameter_name",
    [
        (True, "/infer/workflows/my_workspace/my_workflow", "workflow_name"),
        (False, "/my_workspace/workflows/my_workflow", "workflow_id"),
    ],
)
def test_infer_from_workflow_when_no_parameters_given(
    requests_mock: Mocker,
    legacy_endpoints: bool,
    endpoint_to_use: str,
    parameter_name: str,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}{endpoint_to_use}",
        json={
            "outputs": [{"some": 3}],
        },
    )
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    result = method(
        workspace_name="my_workspace",
        **{parameter_name: "my_workflow"},
    )

    # then
    assert result == [{"some": 3}], "Response from API must be properly decoded"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "inputs": {},
        "use_cache": True,
        "enable_profiling": False,
    }, "Request payload must contain api key and inputs"


@mock.patch.object(client, "load_static_inference_input")
def test_infer_lmm_when_generation_parameters_given(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/infer/lmm/glm-ocr",
        json={"response": "recognized text"},
    )

    result = http_client.infer_lmm(
        inference_input="/some/image.jpg",
        model_id="glm-ocr",
        prompt="Text Recognition:",
        model_id_in_path=True,
        max_new_tokens=4096,
        enable_thinking=True,
    )

    assert result == {"response": "recognized text"}
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "image": {"type": "base64", "value": "base64_image"},
        "model_id": "glm-ocr",
        "prompt": "Text Recognition:",
        "max_new_tokens": 4096,
        "enable_thinking": True,
    }


@mock.patch.object(client, "load_static_inference_input")
def test_depth_estimation_when_model_id_in_path(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/infer/depth-estimation/depth-anything-v3/small",
        json={"normalized_depth": [[0.0]], "image": "depth-image"},
    )

    result = http_client.depth_estimation(
        inference_input="/some/image.jpg",
        model_id="depth-anything-v3/small",
        model_id_in_path=True,
    )

    assert result == {"normalized_depth": [[0.0]], "image": "depth-image"}
    # default stays the legacy list format until the announced 2027 switch
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "image": {"type": "base64", "value": "base64_image"},
        "model_id": "depth-anything-v3/small",
        "depth_map_format": "json",
    }


@mock.patch.object(client, "load_nested_batches_of_inference_input")
@pytest.mark.parametrize(
    "legacy_endpoints, endpoint_to_use, parameter_name",
    [
        (True, "/infer/workflows/my_workspace/my_workflow", "workflow_name"),
        (False, "/my_workspace/workflows/my_workflow", "workflow_id"),
    ],
)
def test_infer_from_workflow_when_parameters_and_excluded_fields_given(
    load_nested_batches_of_inference_input_mock: MagicMock,
    requests_mock: Mocker,
    legacy_endpoints: bool,
    endpoint_to_use: str,
    parameter_name: str,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}{endpoint_to_use}",
        json={
            "outputs": [{"some": 3}],
        },
    )
    load_nested_batches_of_inference_input_mock.side_effect = [
        ("base64_image_1", 0.5),
        [("base64_image_2", 0.5), ("base64_image_3", 0.5)],
    ]
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    result = method(
        workspace_name="my_workspace",
        images={"image_1": "https://...", "image_2": ["https://...", "https://..."]},
        parameters={
            "some": 10,
        },
        excluded_fields=["some"],
        **{parameter_name: "my_workflow"},
    )

    # then
    assert result == [{"some": 3}], "Response from API must be properly decoded"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "use_cache": True,
        "enable_profiling": False,
        "inputs": {
            "image_1": {
                "type": "base64",
                "value": "base64_image_1",
            },
            "image_2": [
                {
                    "type": "base64",
                    "value": "base64_image_2",
                },
                {
                    "type": "base64",
                    "value": "base64_image_3",
                },
            ],
            "some": 10,
        },
        "excluded_fields": ["some"],
    }, "Request payload must contain api key and inputs"


@mock.patch.object(client, "load_nested_batches_of_inference_input")
@pytest.mark.parametrize(
    "legacy_endpoints, endpoint_to_use, parameter_name",
    [
        (True, "/infer/workflows/my_workspace/my_workflow", "workflow_name"),
        (False, "/my_workspace/workflows/my_workflow", "workflow_id"),
    ],
)
def test_infer_from_workflow_when_usage_of_cache_disabled(
    load_nested_batches_of_inference_input_mock: MagicMock,
    requests_mock: Mocker,
    legacy_endpoints: bool,
    endpoint_to_use: str,
    parameter_name: str,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}{endpoint_to_use}",
        json={
            "outputs": [{"some": 3}],
        },
    )
    load_nested_batches_of_inference_input_mock.side_effect = [
        ("base64_image_1", 0.5),
        [("base64_image_2", 0.5), ("base64_image_3", 0.5)],
    ]
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    result = method(
        workspace_name="my_workspace",
        images={"image_1": "https://...", "image_2": ["https://...", "https://..."]},
        use_cache=False,
        **{parameter_name: "my_workflow"},
    )

    # then
    assert result == [{"some": 3}], "Response from API must be properly decoded"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "use_cache": False,
        "enable_profiling": False,
        "inputs": {
            "image_1": {
                "type": "base64",
                "value": "base64_image_1",
            },
            "image_2": [
                {
                    "type": "base64",
                    "value": "base64_image_2",
                },
                {
                    "type": "base64",
                    "value": "base64_image_3",
                },
            ],
        },
    }, "Request payload must contain api key, inputs and no cache flag"


@mock.patch.object(client, "load_nested_batches_of_inference_input")
@pytest.mark.parametrize(
    "legacy_endpoints, endpoint_to_use, parameter_name",
    [
        (True, "/infer/workflows/my_workspace/my_workflow", "workflow_name"),
        (False, "/my_workspace/workflows/my_workflow", "workflow_id"),
    ],
)
def test_infer_from_workflow_when_usage_of_profiler_enabled(
    load_nested_batches_of_inference_input_mock: MagicMock,
    requests_mock: Mocker,
    legacy_endpoints: bool,
    endpoint_to_use: str,
    parameter_name: str,
    empty_directory: str,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url).configure(
        inference_configuration=InferenceConfiguration(
            profiling_directory=empty_directory
        )
    )
    requests_mock.post(
        f"{api_url}{endpoint_to_use}",
        json={"outputs": [{"some": 3}], "profiler_trace": [{"my": "trace"}]},
    )
    load_nested_batches_of_inference_input_mock.side_effect = [
        ("base64_image_1", 0.5),
        [("base64_image_2", 0.5), ("base64_image_3", 0.5)],
    ]
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    result = method(
        workspace_name="my_workspace",
        images={"image_1": "https://...", "image_2": ["https://...", "https://..."]},
        enable_profiling=True,
        **{parameter_name: "my_workflow"},
    )

    # then
    assert result == [{"some": 3}], "Response from API must be properly decoded"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "use_cache": True,
        "enable_profiling": True,
        "inputs": {
            "image_1": {
                "type": "base64",
                "value": "base64_image_1",
            },
            "image_2": [
                {
                    "type": "base64",
                    "value": "base64_image_2",
                },
                {
                    "type": "base64",
                    "value": "base64_image_3",
                },
            ],
        },
    }, "Request payload must contain api key, inputs and no cache flag"
    json_files_in_profiling_directory = glob(os.path.join(empty_directory, "*.json"))
    assert (
        len(json_files_in_profiling_directory) == 1
    ), "Expected to find one JSON file with profiler trace"
    with open(json_files_in_profiling_directory[0], "r") as f:
        data = json.load(f)
    assert data == [{"my": "trace"}], "Trace content must be fully saved"


@mock.patch.object(client, "load_nested_batches_of_inference_input")
@pytest.mark.parametrize(
    "legacy_endpoints, endpoint_to_use, parameter_name",
    [
        (True, "/infer/workflows/my_workspace/my_workflow", "workflow_name"),
        (False, "/my_workspace/workflows/my_workflow", "workflow_id"),
    ],
)
def test_infer_from_workflow_when_nested_batch_of_inputs_provided(
    load_nested_batches_of_inference_input_mock: MagicMock,
    requests_mock: Mocker,
    legacy_endpoints: bool,
    endpoint_to_use: str,
    parameter_name: str,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}{endpoint_to_use}",
        json={
            "outputs": [{"some": 3}],
        },
    )
    load_nested_batches_of_inference_input_mock.side_effect = [
        [
            [("base64_image_1", 0.5), ("base64_image_2", 0.5)],
            [("base64_image_3", 0.5), ("base64_image_4", 0.5), ("base64_image_5", 0.5)],
            [("base64_image_6", 0.5)],
        ],
    ]
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    result = method(
        workspace_name="my_workspace",
        images={"image_1": [["1", "2"], ["3", "4", "5"], ["6"]]},
        parameters={"batch_oriented_param": [["a", "b"], ["c", "d", "e"], ["f"]]},
        **{parameter_name: "my_workflow"},
    )

    # then
    assert result == [{"some": 3}], "Response from API must be properly decoded"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "use_cache": True,
        "enable_profiling": False,
        "inputs": {
            "image_1": [
                [
                    {"type": "base64", "value": "base64_image_1"},
                    {"type": "base64", "value": "base64_image_2"},
                ],
                [
                    {"type": "base64", "value": "base64_image_3"},
                    {"type": "base64", "value": "base64_image_4"},
                    {"type": "base64", "value": "base64_image_5"},
                ],
                [
                    {"type": "base64", "value": "base64_image_6"},
                ],
            ],
            "batch_oriented_param": [
                ["a", "b"],
                ["c", "d", "e"],
                ["f"],
            ],
        },
    }, "Request payload must contain api key, inputs and no cache flag"


@pytest.mark.parametrize(
    "legacy_endpoints, endpoint_to_use, parameter_name",
    [
        (True, "/infer/workflows/my_workspace/my_workflow", "workflow_name"),
        (False, "/my_workspace/workflows/my_workflow", "workflow_id"),
    ],
)
def test_infer_from_workflow_when_faulty_response_given(
    requests_mock: Mocker,
    legacy_endpoints: bool,
    endpoint_to_use: str,
    parameter_name: str,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}{endpoint_to_use}",
        json={"message": "some"},
        status_code=500,
    )
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = method(
            workspace_name="my_workspace",
            **{parameter_name: "my_workflow"},
        )


def test_run_workflow_can_request_sink_disabling(requests_mock: Mocker) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}/workflows/run",
        json={"outputs": [{"some": 3}]},
    )

    result = http_client.run_workflow(
        specification={"my": "specification"},
        disable_sinks=True,
    )

    assert result == [{"some": 3}]
    assert requests_mock.request_history[0].json()["disable_sinks"] is True


def test_infer_from_workflow_when_neither_workflow_name_nor_specs_given() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(InvalidParameterError):
        _ = http_client.infer_from_workflow()


def test_infer_from_workflow_when_both_workflow_name_and_specs_given() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(InvalidParameterError):
        _ = http_client.infer_from_workflow(
            workspace_name="my_workspace",
            workflow_name="some",
            specification={"some": "specs"},
        )


@mock.patch.object(client, "load_nested_batches_of_inference_input")
@pytest.mark.parametrize(
    "legacy_endpoints, endpoint_to_use",
    [(True, "/infer/workflows"), (False, "/workflows/run")],
)
def test_infer_from_workflow_when_custom_workflow_with_both_parameters_and_excluded_fields_given(
    load_nested_batches_of_inference_input_mock: MagicMock,
    requests_mock: Mocker,
    legacy_endpoints: bool,
    endpoint_to_use: str,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}{endpoint_to_use}",
        json={
            "outputs": [{"some": 3}],
        },
    )
    load_nested_batches_of_inference_input_mock.side_effect = [
        ("base64_image_1", 0.5),
        [("base64_image_2", 0.5), ("base64_image_3", 0.5)],
    ]
    method = (
        http_client.infer_from_workflow
        if legacy_endpoints
        else http_client.run_workflow
    )

    # when
    result = method(
        specification={"my": "specification"},
        images={"image_1": "https://...", "image_2": ["https://...", "https://..."]},
        parameters={
            "some": 10,
        },
        excluded_fields=["some"],
    )

    # then
    assert result == [{"some": 3}], "Response from API must be properly decoded"
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "use_cache": True,
        "enable_profiling": False,
        "specification": {"my": "specification"},
        "inputs": {
            "image_1": {
                "type": "base64",
                "value": "base64_image_1",
            },
            "image_2": [
                {
                    "type": "base64",
                    "value": "base64_image_2",
                },
                {
                    "type": "base64",
                    "value": "base64_image_3",
                },
            ],
            "some": 10,
        },
        "excluded_fields": ["some"],
    }, "Request payload must contain api key and inputs"


def test_list_inference_pipelines(requests_mock: Mocker) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.get(
        f"{api_url}/inference_pipelines/list",
        json={
            "status": "success",
            "context": {
                "request_id": "52f5df39-b7de-4a56-8c42-b979d365cfa0",
                "pipeline_id": None,
            },
            "pipelines": ["acd62146-edca-4253-8eeb-40c88906cd70"],
        },
    )

    # when
    result = http_client.list_inference_pipelines()

    # then
    assert result == {
        "status": "success",
        "context": {
            "request_id": "52f5df39-b7de-4a56-8c42-b979d365cfa0",
            "pipeline_id": None,
        },
        "pipelines": ["acd62146-edca-4253-8eeb-40c88906cd70"],
    }
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key"
    }, "Expected payload to contain API key"


def test_list_inference_pipelines_on_auth_error(requests_mock: Mocker) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.get(
        f"{api_url}/inference_pipelines/list",
        status_code=401,
    )

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = http_client.list_inference_pipelines()


def test_get_inference_pipeline_status(requests_mock: Mocker) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.get(
        f"{api_url}/inference_pipelines/my-pipeline/status",
        json={
            "status": "success",
        },
    )

    # when
    result = http_client.get_inference_pipeline_status(pipeline_id="my-pipeline")

    # then
    assert result == {
        "status": "success",
    }
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key"
    }, "Expected payload to contain API key"


def test_get_inference_pipeline_status_when_pipeline_id_empty(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(InvalidParameterError):
        _ = http_client.get_inference_pipeline_status(pipeline_id="")


def test_get_inference_pipeline_status_when_pipeline_id_not_found(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.get(
        f"{api_url}/inference_pipelines/my-pipeline/status",
        status_code=404,
    )

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = http_client.get_inference_pipeline_status(pipeline_id="my-pipeline")


def test_pause_inference_pipeline(requests_mock: Mocker) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}/inference_pipelines/my-pipeline/pause",
        json={
            "status": "success",
        },
    )

    # when
    result = http_client.pause_inference_pipeline(pipeline_id="my-pipeline")

    # then
    assert result == {
        "status": "success",
    }
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key"
    }, "Expected payload to contain API key"


def test_pause_inference_pipeline_when_pipeline_id_empty() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(InvalidParameterError):
        _ = http_client.pause_inference_pipeline(pipeline_id="")


def test_pause_inference_pipeline_when_pipeline_id_not_found(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}/inference_pipelines/my-pipeline/pause",
        status_code=404,
    )

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = http_client.pause_inference_pipeline(pipeline_id="my-pipeline")


def test_resume_inference_pipeline(requests_mock: Mocker) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}/inference_pipelines/my-pipeline/resume",
        json={
            "status": "success",
        },
    )

    # when
    result = http_client.resume_inference_pipeline(pipeline_id="my-pipeline")

    # then
    assert result == {
        "status": "success",
    }
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key"
    }, "Expected payload to contain API key"


def test_resume_inference_pipeline_when_pipeline_id_empty() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(InvalidParameterError):
        _ = http_client.resume_inference_pipeline(pipeline_id="")


def test_resume_inference_pipeline_when_pipeline_id_not_found(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}/inference_pipelines/my-pipeline/resume",
        status_code=404,
    )

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = http_client.resume_inference_pipeline(pipeline_id="my-pipeline")


def test_terminate_inference_pipeline(requests_mock: Mocker) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}/inference_pipelines/my-pipeline/terminate",
        json={
            "status": "success",
        },
    )

    # when
    result = http_client.terminate_inference_pipeline(pipeline_id="my-pipeline")

    # then
    assert result == {
        "status": "success",
    }
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key"
    }, "Expected payload to contain API key"


def test_terminate_inference_pipeline_when_pipeline_id_empty() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(InvalidParameterError):
        _ = http_client.terminate_inference_pipeline(pipeline_id="")


def test_terminate_inference_pipeline_when_pipeline_id_not_found(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}/inference_pipelines/my-pipeline/terminate",
        status_code=404,
    )

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = http_client.terminate_inference_pipeline(pipeline_id="my-pipeline")


def test_consume_inference_pipeline_result(requests_mock: Mocker) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.get(
        f"{api_url}/inference_pipelines/my-pipeline/consume",
        json={
            "status": "success",
        },
    )

    # when
    result = http_client.consume_inference_pipeline_result(
        pipeline_id="my-pipeline",
        excluded_fields=["a"],
    )

    # then
    assert result == {
        "status": "success",
    }
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "excluded_fields": ["a"],
    }, "Expected payload to contain API key"


def test_consume_inference_pipeline_result_when_pipeline_id_empty() -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(InvalidParameterError):
        _ = http_client.consume_inference_pipeline_result(pipeline_id="")


def test_consume_inference_pipeline_result_when_pipeline_id_not_found(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.get(
        f"{api_url}/inference_pipelines/my-pipeline/consume",
        status_code=404,
    )

    # when
    with pytest.raises(HTTPCallErrorError):
        _ = http_client.consume_inference_pipeline_result(pipeline_id="my-pipeline")


def test_start_inference_pipeline_with_workflow_when_configuration_does_not_specify_workflow() -> (
    None
):
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(InvalidParameterError):
        http_client.start_inference_pipeline_with_workflow(
            video_reference="rtsp://some/stream"
        )


def test_start_inference_pipeline_with_workflow_when_configuration_does_over_specify_workflow() -> (
    None
):
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    with pytest.raises(InvalidParameterError):
        http_client.start_inference_pipeline_with_workflow(
            video_reference="rtsp://some/stream",
            workflow_specification={},
            workspace_name="some",
            workflow_id="some",
        )


def test_start_inference_pipeline_with_workflow_when_configuration_is_valid(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    requests_mock.post(
        f"{api_url}/inference_pipelines/initialise",
        json={
            "status": "success",
        },
    )

    # when
    result = http_client.start_inference_pipeline_with_workflow(
        video_reference="rtsp://some/stream",
        workspace_name="some",
        workflow_id="other",
    )

    # then
    assert result == {
        "status": "success",
    }
    assert requests_mock.request_history[0].json() == {
        "api_key": "my-api-key",
        "video_configuration": {
            "type": "VideoConfiguration",
            "video_reference": "rtsp://some/stream",
            "max_fps": None,
            "source_buffer_filling_strategy": "DROP_OLDEST",
            "source_buffer_consumption_strategy": "EAGER",
            "video_source_properties": None,
            "batch_collection_timeout": None,
        },
        "processing_configuration": {
            "type": "WorkflowConfiguration",
            "workflow_specification": None,
            "workspace_name": "some",
            "workflow_id": "other",
            "image_input_name": "image",
            "workflows_parameters": None,
            "workflows_thread_pool_workers": 4,
            "cancel_thread_pool_tasks_on_exit": True,
            "video_metadata_input_name": "video_metadata",
        },
        "sink_configuration": {
            "type": "MemorySinkConfiguration",
            "results_buffer_size": 64,
        },
    }


@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("model_id_in_path", [False, True])
@pytest.mark.parametrize("max_batch_size", [1, 2, 8])
@pytest.mark.asyncio
async def test_depth_estimation_sends_one_image_per_request(
    requests_mock: Mocker,
    async_call: bool,
    model_id_in_path: bool,
    max_batch_size: int,
) -> None:
    api_url = "http://localhost:9001"
    model_id = "depth-anything-v2/small"
    url = f"{api_url}/infer/depth-estimation"
    if model_id_in_path:
        url = f"{url}/{model_id}"

    http_client = InferenceHTTPClient(api_url=api_url)
    http_client.configure(
        InferenceConfiguration(
            max_batch_size=max_batch_size, api_key_transport="header"
        )
    )

    # Use different PNGs as both inputs and depth maps to check both orders.
    values = [127, 0, 255]
    images = []
    for value in values:
        _, buffer = cv2.imencode(".png", np.full((2, 2), value, dtype=np.uint8))
        images.append(base64.b64encode(buffer).decode("ascii"))

    params = dict(
        inference_input=images.copy(),
        model_id=model_id,
        model_id_in_path=model_id_in_path,
        depth_map_format="png8",
    )
    replies = [
        {"normalized_depth": image, "depth_map_format": "png8"} for image in images
    ]
    if async_call:
        with aioresponses() as responses:
            for reply in replies:
                responses.post(url, payload=reply)
            result = await http_client.depth_estimation_async(**params)
            sent = [
                call.kwargs["json"]
                for calls in responses.requests.values()
                for call in calls
            ]
    else:
        requests_mock.post(url, [{"json": reply} for reply in replies])
        result = http_client.depth_estimation(**params)
        sent = [request.json() for request in requests_mock.request_history]

    assert [body["image"] for body in sent] == [
        {"type": "base64", "value": image} for image in images
    ]
    assert all(body["model_id"] == model_id for body in sent)
    assert all(body["depth_map_format"] == "png8" for body in sent)
    assert http_client.inference_configuration.max_batch_size == max_batch_size
    assert len(result) == len(values)
    for item, value in zip(result, values):
        np.testing.assert_allclose(
            item["normalized_depth"], np.full((2, 2), value / 255)
        )


@mock.patch.object(client, "load_static_inference_input")
def test_depth_estimation_decodes_png16_payload(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    depth = np.array([[0.0, 0.5], [0.25, 1.0]], dtype=np.float32)
    _, buffer = cv2.imencode(".png", np.round(depth * 65535).astype(np.uint16))
    payload = base64.b64encode(buffer.tobytes()).decode("ascii")
    requests_mock.post(
        f"{api_url}/infer/depth-estimation/yolo26n-depth-768",
        json={
            "normalized_depth": payload,
            "depth_map_format": "png16",
            "image": "depth-image",
        },
    )

    result = http_client.depth_estimation(
        inference_input="/some/image.jpg",
        model_id="yolo26n-depth-768",
        model_id_in_path=True,
        depth_map_format="png16",
    )

    assert isinstance(result["normalized_depth"], np.ndarray)
    assert np.allclose(result["normalized_depth"], depth, atol=1.0 / 65535)
    assert result["image"] == "depth-image"
    assert requests_mock.request_history[0].json()["depth_map_format"] == "png16"


@mock.patch.object(client, "load_static_inference_input")
def test_depth_estimation_decodes_png8_payload(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    depth = np.array([[0.0, 0.5], [0.25, 1.0]], dtype=np.float32)
    _, buffer = cv2.imencode(".png", np.round(depth * 255).astype(np.uint8))
    payload = base64.b64encode(buffer.tobytes()).decode("ascii")
    requests_mock.post(
        f"{api_url}/infer/depth-estimation/yolo26n-depth-768",
        json={
            "normalized_depth": payload,
            "depth_map_format": "png8",
            "image": "depth-image",
        },
    )

    result = http_client.depth_estimation(
        inference_input="/some/image.jpg",
        model_id="yolo26n-depth-768",
        model_id_in_path=True,
        depth_map_format="png8",
    )

    assert isinstance(result["normalized_depth"], np.ndarray)
    assert np.allclose(result["normalized_depth"], depth, atol=1.0 / 255)
    assert requests_mock.request_history[0].json()["depth_map_format"] == "png8"


@mock.patch.object(client, "load_static_inference_input")
def test_depth_estimation_passes_requested_depth_map_format(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/infer/depth-estimation/depth-anything-v3/small",
        json={"normalized_depth": [[0.0]], "depth_map_format": "json", "image": "i"},
    )

    http_client.depth_estimation(
        inference_input="/some/image.jpg",
        model_id="depth-anything-v3/small",
        model_id_in_path=True,
        depth_map_format="json",
    )

    assert requests_mock.request_history[0].json()["depth_map_format"] == "json"


@mock.patch.object(client, "load_static_inference_input")
def test_depth_estimation_png_opt_in_does_not_emit_deprecation_warning(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    depth = np.array([[0.0, 1.0]], dtype=np.float32)
    _, buffer = cv2.imencode(".png", np.round(depth * 65535).astype(np.uint16))
    payload = base64.b64encode(buffer.tobytes()).decode("ascii")
    requests_mock.post(
        f"{api_url}/infer/depth-estimation/depth-anything-v3/small",
        json={
            "normalized_depth": payload,
            "depth_map_format": "png16",
            "image": "i",
        },
    )

    # when
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        http_client.depth_estimation(
            inference_input="/some/image.jpg",
            model_id="depth-anything-v3/small",
            model_id_in_path=True,
            depth_map_format="png16",
        )

    # then
    sdk_warnings = [
        w for w in captured if issubclass(w.category, InferenceSDKDeprecationWarning)
    ]
    assert len(sdk_warnings) == 0


@pytest.mark.asyncio
@mock.patch.object(client, "load_static_inference_input_async")
async def test_depth_estimation_async_defaults_to_json_and_warns(
    load_static_inference_input_async_mock: AsyncMock,
) -> None:
    # given
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_async_mock.return_value = [("base64_image", 0.5)]

    # when
    with aioresponses() as m:
        m.post(
            f"{api_url}/infer/depth-estimation/depth-anything-v3/small",
            payload={
                "normalized_depth": [[0.0]],
                "depth_map_format": "json",
                "image": "i",
            },
        )
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            result = await http_client.depth_estimation_async(
                inference_input="/some/image.jpg",
                model_id="depth-anything-v3/small",
                model_id_in_path=True,
            )
        sent_payloads = [
            call.kwargs["json"] for calls in m.requests.values() for call in calls
        ]

    # then - async twin shares the json default and the deprecation warning
    assert result["normalized_depth"] == [[0.0]]
    assert len(sent_payloads) == 1
    assert sent_payloads[0]["depth_map_format"] == "json"
    sdk_warnings = [
        w for w in captured if issubclass(w.category, InferenceSDKDeprecationWarning)
    ]
    assert len(sdk_warnings) == 1


# --- api_key_transport (header-based auth) ----------------------------------
#
# "legacy" (default) keeps today's wire behaviour byte-for-byte (covered by
# every other test in this module). "both" adds `Authorization: Bearer` on top
# of the legacy channels; "header" sends the header ONLY - no api_key in URLs
# or bodies.


def test_configuration_rejects_invalid_api_key_transport() -> None:
    # when
    with pytest.raises(InvalidParameterError):
        _ = InferenceConfiguration(api_key_transport="invalid")


def test_list_loaded_models_in_header_mode_sends_key_only_in_header(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.get(
        f"{api_url}/model/registry",
        json={"models": []},
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url).configure(
        InferenceConfiguration(api_key_transport="header")
    )

    # when
    result = http_client.list_loaded_models()

    # then
    assert result == RegisteredModels(models=[])
    assert "api_key" not in requests_mock.request_history[0].url
    assert (
        requests_mock.request_history[0].headers["Authorization"] == "Bearer my-api-key"
    )


def test_list_loaded_models_in_both_mode_sends_key_in_query_and_header(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.get(
        f"{api_url}/model/registry?api_key=my-api-key",
        json={"models": []},
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url).configure(
        InferenceConfiguration(api_key_transport="both")
    )

    # when
    result = http_client.list_loaded_models()

    # then
    assert result == RegisteredModels(models=[])
    assert "api_key=my-api-key" in requests_mock.request_history[0].url
    assert (
        requests_mock.request_history[0].headers["Authorization"] == "Bearer my-api-key"
    )


def test_load_model_in_header_mode_sends_key_only_in_header(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.post(
        f"{api_url}/model/add",
        json={"models": []},
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url).configure(
        InferenceConfiguration(api_key_transport="header")
    )

    # when
    result = http_client.load_model(model_id="some/1")

    # then
    assert result == RegisteredModels(models=[])
    assert requests_mock.request_history[0].json() == {"model_id": "some/1"}
    assert (
        requests_mock.request_history[0].headers["Authorization"] == "Bearer my-api-key"
    )


def test_run_workflow_in_header_mode_sends_key_only_in_header(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.post(
        f"{api_url}/workflows/run",
        json={"outputs": [{"some": 3}]},
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url).configure(
        InferenceConfiguration(api_key_transport="header")
    )

    # when
    result = http_client.run_workflow(specification={"my": "specification"})

    # then
    assert result == [{"some": 3}]
    assert "api_key" not in requests_mock.request_history[0].json()
    assert (
        requests_mock.request_history[0].headers["Authorization"] == "Bearer my-api-key"
    )


def test_run_workflow_in_both_mode_sends_key_in_body_and_header(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.post(
        f"{api_url}/workflows/run",
        json={"outputs": [{"some": 3}]},
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url).configure(
        InferenceConfiguration(api_key_transport="both")
    )

    # when
    result = http_client.run_workflow(specification={"my": "specification"})

    # then
    assert result == [{"some": 3}]
    assert requests_mock.request_history[0].json()["api_key"] == "my-api-key"
    assert (
        requests_mock.request_history[0].headers["Authorization"] == "Bearer my-api-key"
    )


def test_list_inference_pipelines_in_header_mode_sends_key_only_in_header(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.get(
        f"{api_url}/inference_pipelines/list",
        json=[],
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url).configure(
        InferenceConfiguration(api_key_transport="header")
    )

    # when
    result = http_client.list_inference_pipelines()

    # then
    assert result == []
    assert requests_mock.request_history[0].json() == {}
    assert (
        requests_mock.request_history[0].headers["Authorization"] == "Bearer my-api-key"
    )


@mock.patch.object(client, "load_static_inference_input")
def test_ocr_image_in_v0_header_mode_keeps_key_out_of_url(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given - hosted URL puts the client into v0 mode, where the key is
    # normally spliced into the URL
    api_url = "https://infer.roboflow.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url).configure(
        InferenceConfiguration(api_key_transport="header")
    )
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/doctr/ocr",
        json={"response": "Image text 1.", "time": 0.33},
    )

    # when
    result = http_client.ocr_image(inference_input="/some/image.jpg")

    # then
    assert result == {"response": "Image text 1.", "time": 0.33}
    assert "api_key" not in requests_mock.request_history[0].url
    assert "api_key" not in requests_mock.request_history[0].json()
    assert (
        requests_mock.request_history[0].headers["Authorization"] == "Bearer my-api-key"
    )


@mock.patch.object(client, "load_static_inference_input")
def test_infer_from_api_v0_in_header_mode_keeps_key_out_of_query_params(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "https://detect.roboflow.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url).configure(
        InferenceConfiguration(api_key_transport="header")
    )
    load_static_inference_input_mock.return_value = [("base64_image", 0.5)]
    requests_mock.post(
        f"{api_url}/some/1",
        json={
            "image": {"height": 480, "width": 640},
            "predictions": [],
        },
    )

    # when
    result = http_client.infer_from_api_v0(
        inference_input="https://some/image.jpg", model_id="some/1"
    )

    # then
    assert result["predictions"] == []
    assert "api_key" not in requests_mock.request_history[0].url
    assert (
        requests_mock.request_history[0].headers["Authorization"] == "Bearer my-api-key"
    )


def test_legacy_transport_sends_no_authorization_header(
    requests_mock: Mocker,
) -> None:
    # given - the default transport must stay byte-identical on the wire
    api_url = "http://some.com"
    requests_mock.get(
        f"{api_url}/model/registry?api_key=my-api-key",
        json={"models": []},
    )
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    _ = http_client.list_loaded_models()

    # then
    assert "Authorization" not in requests_mock.request_history[0].headers


# --- api_key_transport guidance warning + fluent selection ------------------


def test_default_transport_emits_guidance_warning_once(monkeypatch) -> None:
    # given
    monkeypatch.setattr(client, "_DEFAULT_API_KEY_TRANSPORT_WARNED", False)
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="http://some.com")

    # when
    with pytest.warns(InferenceSDKGuidanceWarning, match="release 1.5.0 onward"):
        _ = http_client._InferenceHTTPClient__resolved_api_key_transport()
    with warnings.catch_warnings():
        warnings.simplefilter("error", InferenceSDKGuidanceWarning)
        # then - second resolution must NOT warn again
        resolved = http_client._InferenceHTTPClient__resolved_api_key_transport()
    assert resolved is ApiKeyTransport.LEGACY


def test_explicitly_selected_legacy_transport_does_not_warn(monkeypatch) -> None:
    # given
    monkeypatch.setattr(client, "_DEFAULT_API_KEY_TRANSPORT_WARNED", False)
    http_client = InferenceHTTPClient(
        api_key="my-api-key", api_url="http://some.com"
    ).configure(InferenceConfiguration(api_key_transport="legacy"))

    # when / then
    with warnings.catch_warnings():
        warnings.simplefilter("error", InferenceSDKGuidanceWarning)
        resolved = http_client._InferenceHTTPClient__resolved_api_key_transport()
    assert resolved is ApiKeyTransport.LEGACY


def test_transport_configured_via_configure_applies_on_the_wire(
    requests_mock: Mocker,
) -> None:
    # given
    api_url = "http://some.com"
    requests_mock.get(f"{api_url}/model/registry", json={"models": []})
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)

    # when
    result = http_client.configure(
        InferenceConfiguration(api_key_transport="header")
    ).list_loaded_models()

    # then
    assert result == RegisteredModels(models=[])
    assert "api_key" not in requests_mock.request_history[0].url
    assert (
        requests_mock.request_history[0].headers["Authorization"] == "Bearer my-api-key"
    )


def test_configure_with_fresh_config_resets_api_key_transport(monkeypatch) -> None:
    # given - configure() swaps the WHOLE configuration object by design, so a
    # fresh config without an explicit transport resets the client back to the
    # unset default. Callers must carry api_key_transport in every
    # InferenceConfiguration they build (see the workflow blocks'
    # run_remotely) - this test documents that semantics.
    monkeypatch.setattr(client, "_DEFAULT_API_KEY_TRANSPORT_WARNED", True)
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="http://some.com")
    http_client.configure(InferenceConfiguration(api_key_transport="header"))

    # when
    http_client.configure(InferenceConfiguration(max_batch_size=2))

    # then
    resolved = http_client._InferenceHTTPClient__resolved_api_key_transport()
    assert resolved is ApiKeyTransport.LEGACY


def test_guidance_warning_suppressed_by_inference_warnings_disabled() -> None:
    # given - INFERENCE_WARNINGS_DISABLED documents itself as disabling all
    # SDK-specific warnings; the guidance warning must honour it. The flag is
    # read at import time, hence the subprocess.
    import subprocess
    import sys

    # NOTE: no warnings.catch_warnings(record=True) here - it would force
    # simplefilter("always"), overriding the very ignore-filter under test.
    # Unsuppressed warnings land on stderr via the default showwarning.
    code = (
        "import inference_sdk\n"
        "from inference_sdk.http.client import InferenceHTTPClient\n"
        "c = InferenceHTTPClient(api_key='k', api_url='http://x')\n"
        "c._InferenceHTTPClient__resolved_api_key_transport()\n"
        "print('DONE')\n"
    )
    env = dict(os.environ)
    env["INFERENCE_WARNINGS_DISABLED"] = "true"

    # when
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env
    )

    # then
    assert result.returncode == 0, result.stderr
    assert "DONE" in result.stdout
    assert "InferenceSDKGuidanceWarning" not in result.stderr


# --- WebRTC transport stickiness --------------------------------------------
#
# client.webrtc captures the api-key transport ONCE at first access and keeps
# it (a streaming session must not change auth mid-flight). Configuration
# changes made afterwards warn instead of silently not applying.


def test_transport_change_after_webrtc_access_warns_about_stickiness(
    monkeypatch,
) -> None:
    # given
    monkeypatch.setattr(client, "_DEFAULT_API_KEY_TRANSPORT_WARNED", True)
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="http://some.com")
    _ = http_client.webrtc  # captures the (default legacy) transport

    # when / then
    with pytest.warns(
        InferenceSDKGuidanceWarning, match="WebRTC namespace was already initialised"
    ):
        http_client.configure(InferenceConfiguration(api_key_transport="header"))

    # and - the warning fires only once per client
    with warnings.catch_warnings():
        warnings.simplefilter("error", InferenceSDKGuidanceWarning)
        http_client.configure(InferenceConfiguration(api_key_transport="both"))


def test_transport_change_without_webrtc_access_does_not_warn(
    monkeypatch,
) -> None:
    # given
    monkeypatch.setattr(client, "_DEFAULT_API_KEY_TRANSPORT_WARNED", True)
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url="http://some.com")

    # when / then
    with warnings.catch_warnings():
        warnings.simplefilter("error", InferenceSDKGuidanceWarning)
        http_client.configure(InferenceConfiguration(api_key_transport="header"))


def test_matching_transport_after_webrtc_access_does_not_warn(monkeypatch) -> None:
    # given - webrtc created AFTER the transport was configured: no divergence
    monkeypatch.setattr(client, "_DEFAULT_API_KEY_TRANSPORT_WARNED", True)
    http_client = InferenceHTTPClient(
        api_key="my-api-key", api_url="http://some.com"
    ).configure(InferenceConfiguration(api_key_transport="header"))
    _ = http_client.webrtc

    # when / then
    with warnings.catch_warnings():
        warnings.simplefilter("error", InferenceSDKGuidanceWarning)
        http_client.configure(InferenceConfiguration(api_key_transport="header"))


def _video_model(task_type: str = "action-recognition") -> MagicMock:
    return MagicMock(
        return_value=ModelDescription(model_id="some/1", task_type=task_type)
    )


@mock.patch.object(client, "requests")
def test_infer_on_video_v1_picks_the_route_for_the_task(requests_mock) -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v1()
    api_client.get_model_description = _video_model()
    requests_mock.post.return_value = MagicMock(
        status_code=200, json=lambda: {"timeline": []}
    )

    api_client.infer_on_video("https://example.com/clip.mp4", model_id="some/1")

    call = requests_mock.post.call_args
    assert call.args[0].startswith("http://some.com/infer/action_recognition")
    assert call.kwargs["json"]["video"] == {
        "type": "url",
        "value": "https://example.com/clip.mp4",
    }


def test_infer_on_video_v1_refuses_an_image_model() -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v1()
    api_client.get_model_description = _video_model("object-detection")

    with pytest.raises(ModelTaskTypeNotSupportedError, match="infer_on_stream"):
        api_client.infer_on_video("https://example.com/clip.mp4", model_id="some/1")


@mock.patch.object(client, "requests")
def test_infer_on_video_follows_the_client_into_v0(requests_mock) -> None:
    # Serverless serves the legacy route, so select_api_v0 has to reach it
    # rather than silently calling v1.
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v0()
    requests_mock.post.return_value = MagicMock(
        status_code=200, json=lambda: {"timeline": []}
    )

    # The filter is client configuration, as it is for the image doors.
    api_client.configure(InferenceConfiguration(class_filter=["walk", "run"]))

    api_client.infer_on_video("https://example.com/clip.mp4", model_id="some/1")

    call = requests_mock.post.call_args
    assert call.args[0] == "http://some.com/some/1"
    # v0 carries the options on the query string.
    assert call.kwargs["params"]["image"] == "https://example.com/clip.mp4"
    assert call.kwargs["params"]["class_filter"] == "walk,run"


def test_infer_on_video_rejects_bytes_like_an_image_reference_does() -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v0()

    with pytest.raises(InvalidInputFormatError, match="URL or a local path"):
        api_client.infer_on_video(b"foo", model_id="some/1")


@mock.patch.object(client, "requests")
def test_infer_on_video_reads_a_local_path_on_purpose(requests_mock, tmp_path) -> None:
    # A path is read as bytes here, not handed to an image loader that only
    # skips decoding while downsizing happens to be off.
    clip = tmp_path / "clip.mov"
    clip.write_bytes(b"foo")
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v0()
    requests_mock.post.return_value = MagicMock(
        status_code=200, json=lambda: {"timeline": []}
    )

    api_client.infer_on_video(str(clip), model_id="some/1")

    call = requests_mock.post.call_args
    assert call.kwargs["data"] == "Zm9v"
    assert "image" not in call.kwargs["params"]


def test_infer_on_video_rejects_a_reference_that_resolves_to_nothing() -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v0()

    with pytest.raises(InvalidInputFormatError):
        api_client.infer_on_video("Zm9v", model_id="some/1")


def test_infer_on_video_v0_rejects_a_model_id_without_a_version() -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v0()

    with pytest.raises(InvalidModelIdentifier):
        api_client.infer_on_video("https://example.com/clip.mp4", model_id="no-version")


def test_infer_v1_refuses_a_video_model_and_names_the_clip_door() -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v1()
    api_client.get_model_description = _video_model()

    with pytest.raises(ModelTaskTypeNotSupportedError, match="infer_on_video"):
        api_client.infer("https://example.com/frame.jpg", model_id="some/1")


@pytest.mark.asyncio
async def test_infer_on_video_async_v1_picks_the_route_for_the_task() -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v1()
    api_client.get_model_description_async = AsyncMock(
        return_value=ModelDescription(model_id="some/1", task_type="action-recognition")
    )
    with aioresponses() as mock:
        # v1 carries the api key in the JSON body, not the query string.
        mock.post(
            "http://some.com/infer/action_recognition",
            payload={"timeline": []},
        )

        result = await api_client.infer_on_video_async(
            "https://example.com/clip.mp4", model_id="some/1"
        )

        assert result == {"timeline": []}
        request = list(mock.requests.values())[0][0]
        assert request.kwargs["json"]["api_key"] == "my-api-key"
        assert request.kwargs["json"]["video"] == {
            "type": "url",
            "value": "https://example.com/clip.mp4",
        }


@pytest.mark.asyncio
async def test_infer_on_video_async_follows_the_client_into_v0() -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v0()
    with aioresponses() as mock:
        mock.post(
            "http://some.com/some/1?api_key=my-api-key&image=https%3A%2F%2Fexample.com%2Fclip.mp4",
            payload={"timeline": []},
        )

        result = await api_client.infer_on_video_async(
            "https://example.com/clip.mp4", model_id="some/1"
        )

        assert result == {"timeline": []}


@pytest.mark.asyncio
async def test_infer_on_video_async_v1_refuses_an_image_model() -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v1()
    api_client.get_model_description_async = AsyncMock(
        return_value=ModelDescription(model_id="some/1", task_type="object-detection")
    )

    with pytest.raises(ModelTaskTypeNotSupportedError, match=r"infer_async\(\)"):
        await api_client.infer_on_video_async(
            "https://example.com/clip.mp4", model_id="some/1"
        )


@mock.patch.object(client, "requests")
def test_infer_on_video_uses_the_model_selected_on_the_client(requests_mock) -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v0()
    api_client.select_model(model_id="some/1")
    requests_mock.post.return_value = MagicMock(
        status_code=200, json=lambda: {"timeline": []}
    )

    api_client.infer_on_video("https://example.com/clip.mp4")

    assert requests_mock.post.call_args.args[0] == "http://some.com/some/1"


def test_infer_on_video_requires_a_model_from_somewhere() -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v0()

    with pytest.raises(ModelNotSelectedError):
        api_client.infer_on_video("https://example.com/clip.mp4")


@mock.patch.object(client, "requests")
def test_infer_on_video_v1_sends_the_configured_class_filter(requests_mock) -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v1()
    api_client.get_model_description = _video_model()
    api_client.configure(InferenceConfiguration(class_filter=["walk"]))
    requests_mock.post.return_value = MagicMock(
        status_code=200, json=lambda: {"timeline": []}
    )

    api_client.infer_on_video("https://example.com/clip.mp4", model_id="some/1")

    assert requests_mock.post.call_args.kwargs["json"]["class_filter"] == ["walk"]


@pytest.mark.asyncio
async def test_infer_async_refuses_a_video_model_and_names_the_async_clip_door() -> (
    None
):
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v1()
    api_client.get_model_description_async = AsyncMock(
        return_value=ModelDescription(model_id="some/1", task_type="action-recognition")
    )

    with pytest.raises(
        ModelTaskTypeNotSupportedError, match=r"infer_on_video_async\(\)"
    ):
        await api_client.infer_async("https://example.com/frame.jpg", model_id="some/1")


@mock.patch.object(client, "requests")
def test_infer_on_video_v1_sends_the_prompt_only_when_given(requests_mock) -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v1()
    api_client.get_model_description = _video_model()
    requests_mock.post.return_value = MagicMock(
        status_code=200, json=lambda: {"timeline": []}
    )

    api_client.infer_on_video("https://example.com/clip.mp4", model_id="some/1")
    api_client.infer_on_video(
        "https://example.com/clip.mp4", model_id="some/1", prompt="List the lifts."
    )

    without_prompt, with_prompt = requests_mock.post.call_args_list
    assert "prompt" not in without_prompt.kwargs["json"]
    assert with_prompt.kwargs["json"]["prompt"] == "List the lifts."


@mock.patch.object(client, "requests")
def test_infer_on_video_v0_sends_the_prompt_only_when_given(requests_mock) -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v0()
    requests_mock.post.return_value = MagicMock(
        status_code=200, json=lambda: {"timeline": []}
    )

    api_client.infer_on_video("https://example.com/clip.mp4", model_id="some/1")
    api_client.infer_on_video(
        "https://example.com/clip.mp4", model_id="some/1", prompt="List the lifts."
    )

    without_prompt, with_prompt = requests_mock.post.call_args_list
    assert "prompt" not in without_prompt.kwargs["params"]
    assert with_prompt.kwargs["params"]["prompt"] == "List the lifts."


@pytest.mark.asyncio
async def test_infer_on_video_async_v1_sends_the_prompt() -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v1()
    api_client.get_model_description_async = AsyncMock(
        return_value=ModelDescription(model_id="some/1", task_type="action-recognition")
    )
    with aioresponses() as mock:
        mock.post(
            "http://some.com/infer/action_recognition",
            payload={"timeline": []},
        )

        await api_client.infer_on_video_async(
            "https://example.com/clip.mp4", model_id="some/1", prompt="List the lifts."
        )

        request = list(mock.requests.values())[0][0]
        assert request.kwargs["json"]["prompt"] == "List the lifts."


@pytest.mark.asyncio
async def test_infer_on_video_async_v0_sends_the_prompt() -> None:
    api_client = InferenceHTTPClient(
        api_url="http://some.com", api_key="my-api-key"
    ).select_api_v0()
    with aioresponses() as mock:
        mock.post(
            "http://some.com/some/1?api_key=my-api-key&image=https%3A%2F%2Fexample.com%2Fclip.mp4&prompt=List+the+lifts.",
            payload={"timeline": []},
        )

        result = await api_client.infer_on_video_async(
            "https://example.com/clip.mp4", model_id="some/1", prompt="List the lifts."
        )

        assert result == {"timeline": []}


@pytest.mark.asyncio
async def test_infer_from_owlv2_async_preserves_image_order_and_prompts():
    http_client = InferenceHTTPClient(api_key="key", api_url="http://localhost:9001")
    first, second = {"predictions": [1]}, {"predictions": [2]}
    images = [
        np.zeros((8, 8, 3), dtype=np.uint8),
        np.full((8, 8, 3), 255, dtype=np.uint8),
    ]
    execute = AsyncMock(return_value=[first, second])
    with mock.patch.object(client, "execute_requests_packages_async", execute):
        result = await http_client.infer_from_owlv2_async(
            images, "workspace/model", ["dog"], 0.2
        )
    assert result == [first, second]
    requests_data = execute.await_args.kwargs["requests_data"]
    assert len(requests_data) == 2
    for request in requests_data:
        assert request.url.split("?")[0] == "http://localhost:9001/owlv2/infer"
        assert request.payload["text"] == ["dog"]
        assert request.payload["model_id"] == "workspace/model"
        assert request.payload["confidence"] == 0.2
    assert requests_data[0].payload["image"] != requests_data[1].payload["image"]


@mock.patch.object(client, "load_static_inference_input")
def test_infer_from_owlv2_preserves_image_order_and_prompts(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [
        ("first_image", None),
        ("second_image", None),
    ]
    requests_mock.post(
        f"{api_url}/owlv2/infer",
        json=lambda request, _: {"predictions": [request.json()["image"]["value"]]},
    )

    result = http_client.infer_from_owlv2(
        ["/some/first.jpg", "/some/second.jpg"],
        model_id="workspace/model",
        text_prompts=["a city bus", "dog"],
        confidence=0.2,
    )

    assert result == [
        {"predictions": ["first_image"]},
        {"predictions": ["second_image"]},
    ], "Each image must get its own response, in input order"
    assert len(requests_mock.request_history) == 2
    for request in requests_mock.request_history:
        payload = request.json()
        assert payload["model_id"] == "workspace/model"
        assert payload["text"] == ["a city bus", "dog"]
        assert payload["confidence"] == 0.2
        assert payload["image"]["type"] == "base64"


@mock.patch.object(client, "load_static_inference_input")
def test_infer_from_owlv2_leaves_confidence_to_the_server_when_not_given(
    load_static_inference_input_mock: MagicMock,
    requests_mock: Mocker,
) -> None:
    api_url = "http://some.com"
    http_client = InferenceHTTPClient(api_key="my-api-key", api_url=api_url)
    load_static_inference_input_mock.return_value = [("base64_image", None)]
    requests_mock.post(f"{api_url}/owlv2/infer", json={"predictions": []})

    result = http_client.infer_from_owlv2(
        "/some/image.jpg", model_id="workspace/model", text_prompts=["dog"]
    )

    assert result == [{"predictions": []}]
    assert "confidence" not in requests_mock.request_history[0].json()
