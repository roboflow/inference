import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import numpy as np
import pytest
from aioresponses import aioresponses
from pydantic import BaseModel
from starlette.testclient import TestClient

import inference.core.interfaces.http.http_api as http_api
from inference.core import roboflow_api
from inference.core.constants import (
    PROCESSING_TIME_HEADER,
    TRACE_ID_HEADER,
    WORKSPACE_ID_HEADER,
)
from inference.core.env import CORRELATION_ID_HEADER
from inference.core.exceptions import (
    MalformedRoboflowAPIResponseError,
    PaymentRequiredError,
    RoboflowAPIConnectionError,
    RoboflowAPIForbiddenError,
    RoboflowAPINotAuthorizedError,
    RoboflowAPINotNotFoundError,
    RoboflowAPIRateLimitedError,
    RoboflowAPITimeoutError,
    RoboflowAPIUnsuccessfulRequestError,
    RoboflowAPIUsagePausedError,
    WorkspaceLoadError,
)
from inference.core.interfaces.http.error_handlers import with_route_exceptions_async
from inference.core.roboflow_api import ServerlessUsageCheckResponse
from inference.core.utils.depth_encoding import decode_png_normalized_depth


class _DummyInstrumentator:
    def __init__(self, app, model_manager, endpoint="/metrics"):
        self.app = app
        self.model_manager = model_manager
        self.endpoint = endpoint

    def set_stream_manager_client(self, stream_manager_client) -> None:
        self.stream_manager_client = stream_manager_client


class _DummyResponse(BaseModel):
    ok: bool = True


class _DummyImage:
    base64_image = "depth-image"


_DUMMY_DEPTH_MAP = np.array([[0.0, 0.25], [0.5, 1.0]], dtype=np.float32)


class _DummyDepthResponse:
    response = {
        "normalized_depth": _DUMMY_DEPTH_MAP,
        "image": _DummyImage(),
    }


def _make_inference_request() -> dict:
    return {
        "model_id": "florence-2-base",
        "image": {
            "type": "url",
            "value": "https://example.com/test.jpg",
        },
        "prompt": "caption",
    }


def _route_paths(interface):
    return {route.path for route in interface.app.routes}


def _build_serverless_interface(
    monkeypatch,
    usage_check_result,
    workspace_lookup_result="rf-inference-benchmark",
):
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    monkeypatch.setattr(http_api, "OFFLINE_MODE", False)
    monkeypatch.setattr(http_api, "LAMBDA", False)
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", True)
    usage_check_mock = AsyncMock(return_value=usage_check_result)
    monkeypatch.setattr(
        http_api,
        "get_serverless_usage_check_async",
        usage_check_mock,
    )
    workspace_lookup_mock = AsyncMock(return_value=workspace_lookup_result)
    monkeypatch.setattr(
        http_api,
        "get_roboflow_workspace_async",
        workspace_lookup_mock,
    )
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0
    model_manager.infer_from_request_sync.return_value = _DummyResponse()
    interface = http_api.HttpInterface(model_manager=model_manager)
    return interface, model_manager, usage_check_mock, workspace_lookup_mock


def test_offline_interface_never_starts_cache_eviction_watchdog(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    watchdog = MagicMock()
    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(http_api, "InferenceModelsCacheWatchdog", watchdog)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "OFFLINE_MODE", True)
    monkeypatch.setattr(http_api, "USE_INFERENCE_MODELS", True)
    monkeypatch.setattr(http_api, "MAX_INFERENCE_MODELS_CACHE_SIZE_MB", 1)
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", False)
    monkeypatch.setattr(http_api, "LAMBDA", False)
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    monkeypatch.setattr(
        http_api,
        "WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT",
        None,
    )

    interface = http_api.HttpInterface(model_manager=MagicMock())

    assert interface.inference_models_cache_daemon is None
    watchdog.assert_not_called()


@pytest.mark.parametrize("serverless_flag", ["GCP_SERVERLESS", "LAMBDA"])
def test_http_interface_rejects_offline_serverless_deployment(
    monkeypatch,
    serverless_flag,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "OFFLINE_MODE", True)
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", False)
    monkeypatch.setattr(http_api, "LAMBDA", False)
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    monkeypatch.setattr(
        http_api,
        "WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT",
        None,
    )
    monkeypatch.setattr(http_api, serverless_flag, True)

    with pytest.raises(
        RuntimeError,
        match="OFFLINE_MODE is not supported together with LAMBDA / GCP_SERVERLESS",
    ):
        http_api.HttpInterface(model_manager=MagicMock())


@pytest.mark.parametrize(
    ("dedicated_workspace", "workspace_whitelist"),
    [
        ("dedicated-workspace", None),
        (None, ["allowed-workspace"]),
    ],
)
def test_http_interface_rejects_offline_workspace_authentication(
    monkeypatch,
    dedicated_workspace,
    workspace_whitelist,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "OFFLINE_MODE", True)
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", False)
    monkeypatch.setattr(http_api, "LAMBDA", False)
    monkeypatch.setattr(
        http_api,
        "DEDICATED_DEPLOYMENT_WORKSPACE_URL",
        dedicated_workspace,
    )
    monkeypatch.setattr(
        http_api,
        "WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT",
        workspace_whitelist,
    )

    with pytest.raises(
        RuntimeError,
        match="OFFLINE_MODE is not supported together with dedicated or "
        "workspace-whitelist authentication",
    ):
        http_api.HttpInterface(model_manager=MagicMock())


def _build_dedicated_deployment_interface(
    monkeypatch,
    workspace_lookup_result="dedicated-workspace",
    dedicated_workspace_url="dedicated-workspace",
    workspace_lookup_side_effect=None,
    local_whitelist=None,
):
    """Build an HttpInterface with the workspace-allowlist middleware enabled.

    `local_whitelist` patches `WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT`.
    Default `None` preserves the historical behaviour for existing callers
    (env var unset). Pass a list to simulate the env var being set; pass
    `[]` to assert the empty-list-doesn't-enable-middleware contract.
    """
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", False)
    monkeypatch.setattr(
        http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", dedicated_workspace_url
    )
    monkeypatch.setattr(
        http_api,
        "WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT",
        list(local_whitelist) if local_whitelist is not None else None,
    )
    if workspace_lookup_side_effect is not None:
        workspace_lookup_mock = AsyncMock(side_effect=workspace_lookup_side_effect)
    else:
        workspace_lookup_mock = AsyncMock(return_value=workspace_lookup_result)
    monkeypatch.setattr(
        http_api,
        "get_roboflow_workspace_async",
        workspace_lookup_mock,
    )
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0
    model_manager.infer_from_request_sync.return_value = _DummyResponse()
    interface = http_api.HttpInterface(model_manager=model_manager)
    return interface, model_manager, workspace_lookup_mock


@pytest.mark.parametrize(
    "params, headers, body",
    [
        ({"api_key": "ordinary"}, {}, {"api_key": "wfgr_scoped"}),
        ({"api_key": "ordinary"}, {"Authorization": "Bearer wfgr_scoped"}, {}),
        ({}, {"Authorization": "Bearer ordinary"}, {"api_key": "wfgr_scoped"}),
    ],
)
def test_dedicated_auth_rejects_mixed_workflow_keys(monkeypatch, params, headers, body):
    interface, _, lookup = _build_dedicated_deployment_interface(monkeypatch)
    with TestClient(interface.app) as client:
        response = client.post(
            "/workflows/run", params=params, headers=headers, json=body
        )
    assert response.status_code == 401
    lookup.assert_not_awaited()


def test_dedicated_auth_refuses_workflow_grants_before_lookup(monkeypatch):
    interface, _, lookup = _build_dedicated_deployment_interface(monkeypatch)
    with TestClient(interface.app) as client:
        response = client.get(
            "/model/registry", headers={"Authorization": "Bearer wfgr_scoped"}
        )
    assert response.status_code == 401
    lookup.assert_not_awaited()


def test_owlv2_text_request_loads_the_workspace_model(monkeypatch):
    from inference.models.owlv2.owlv2_inference_models import (
        InferenceModelsOwlV2Adapter,
    )

    monkeypatch.setattr(http_api, "CORE_MODELS_ENABLED", True)
    monkeypatch.setattr(http_api, "CORE_MODEL_OWLV2_ENABLED", True)
    monkeypatch.setattr(http_api, "USE_INFERENCE_MODELS", True)
    interface, manager, _, _ = _build_serverless_interface(
        monkeypatch,
        ServerlessUsageCheckResponse(
            status_code=200, workspace_id="workspace", under_cap=True
        ),
    )
    manager.__getitem__.return_value = MagicMock(spec=InferenceModelsOwlV2Adapter)
    manager.infer_from_request_sync.return_value = {
        "image": {"width": 3, "height": 2},
        "predictions": [],
    }
    model_id = "workspace/uploaded-detector"
    with TestClient(interface.app) as client:
        response = client.post(
            "/owlv2/infer?api_key=workspace-key",
            json={
                "model_id": model_id,
                "text": ["bus"],
                "image": {"type": "url", "value": "https://example.com/street.jpg"},
            },
        )

    assert response.status_code == 200, response.text
    assert manager.add_model.call_args.args == (model_id, "workspace-key")
    loaded_id, request = manager.infer_from_request_sync.call_args.args
    assert loaded_id == model_id
    assert request.text == ["bus"]


def test_serverless_registers_sam3_routes_when_model_flags_are_enabled(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "CORE_MODEL_SAM3_ENABLED", True)
    monkeypatch.setattr(http_api, "SAM3_3D_OBJECTS_ENABLED", True)
    interface, _, _, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )

    paths = _route_paths(interface)
    assert "/sam3/embed_image" in paths
    assert "/sam3_3d/infer" in paths


def _make_embedding_request() -> dict:
    return {
        "model_id": "resnet18",
        "image": {"type": "url", "value": "https://example.com/test.jpg"},
    }


def _build_serverless_embeddings_interface(monkeypatch, usage_check_result):
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "SERVERLESS_IMAGE_EMBEDDINGS_ENDPOINT_ENABLED", True)
    built = _build_serverless_interface(
        monkeypatch=monkeypatch, usage_check_result=usage_check_result
    )

    return built


def test_serverless_embeddings_flag_opens_no_other_gated_infer_route(
    monkeypatch,
) -> None:
    interface, _, _, _ = _build_serverless_embeddings_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )

    paths = _route_paths(interface)
    assert "/infer/embeddings" in paths
    assert (
        not {
            "/infer/object_detection",
            "/infer/instance_segmentation",
            "/infer/semantic_segmentation",
            "/infer/classification",
            "/infer/keypoints_detection",
        }
        & paths
    )


def test_lambda_does_not_register_the_embeddings_route(monkeypatch) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(http_api, "LAMBDA", True)
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", False)
    monkeypatch.setattr(http_api, "SERVERLESS_IMAGE_EMBEDDINGS_ENDPOINT_ENABLED", True)
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0

    interface = http_api.HttpInterface(model_manager=model_manager)

    assert "/infer/embeddings" not in _route_paths(interface)


def test_serverless_embeddings_route_beats_the_legacy_model_route(monkeypatch) -> None:
    interface, model_manager, usage_check_mock, _ = (
        _build_serverless_embeddings_interface(
            monkeypatch=monkeypatch,
            usage_check_result=ServerlessUsageCheckResponse(
                status_code=200,
                workspace_id="rf-inference-benchmark",
                under_cap=True,
            ),
        )
    )
    assert "/{dataset_id}/{version_id:str}" in _route_paths(interface)

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/embeddings",
            params={"api_key": "query-api-key"},
            json=_make_embedding_request(),
        )

    assert response.status_code == 200, response.text
    usage_check_mock.assert_awaited_once()
    model_manager.add_model.assert_called_once()
    assert model_manager.add_model.call_args.kwargs["required_capabilities"] == [
        "image_embeddings"
    ]
    assert (
        model_manager.infer_from_request_sync.call_args.args[0]
        == "resnet18:capabilities=image_embeddings"
    )


def test_serverless_embeddings_route_rejects_an_empty_image_list(monkeypatch) -> None:
    interface, model_manager, _, _ = _build_serverless_embeddings_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/embeddings",
            params={"api_key": "query-api-key"},
            json={"model_id": "resnet18", "image": []},
        )

    assert response.status_code == 422
    assert "At least one image is required" in response.text
    model_manager.add_model.assert_not_called()


def test_serverless_embeddings_route_refuses_a_list_above_the_limit(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    interface, model_manager, _, _ = _build_serverless_embeddings_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )
    monkeypatch.setattr(http_api, "SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE", 2)
    image = _make_embedding_request()["image"]

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/embeddings",
            params={"api_key": "query-api-key"},
            json={"model_id": "resnet18", "image": [image] * 3},
        )

    assert response.status_code == 413
    assert response.json() == {
        "message": "The maximum number of images that can be embedded at once is 2"
    }
    model_manager.add_model.assert_not_called()


@pytest.mark.parametrize(
    "gcp_serverless, max_batch_size, image_count",
    [(True, 2, 2), (False, 2, 3), (True, 0, 9)],
    ids=["at_the_limit", "above_the_limit_off_serverless", "no_limit_set"],
)
def test_embeddings_route_runs_a_list_no_limit_refuses(
    monkeypatch, gcp_serverless, max_batch_size, image_count
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    interface, model_manager, _, _ = _build_serverless_embeddings_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", gcp_serverless)
    monkeypatch.setattr(
        http_api, "SERVERLESS_IMAGE_EMBEDDINGS_MAX_BATCH_SIZE", max_batch_size
    )
    image = _make_embedding_request()["image"]

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/embeddings",
            params={"api_key": "query-api-key"},
            json={"model_id": "resnet18", "image": [image] * image_count},
        )

    assert response.status_code == 200, response.text
    model_manager.infer_from_request_sync.assert_called_once()


@pytest.mark.parametrize(
    "request_kwargs",
    [
        {},
        {"params": {"api_key": "query-api-key"}},
        {"headers": {"Authorization": "Bearer header-api-key"}},
    ],
    ids=["no_key", "query_key", "header_key"],
)
def test_serverless_embeddings_route_refuses_a_key_without_serverless_access(
    monkeypatch, request_kwargs
) -> None:
    interface, model_manager, _, _ = _build_serverless_embeddings_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(status_code=401),
    )

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/embeddings", json=_make_embedding_request(), **request_kwargs
        )

    assert response.status_code == 401
    model_manager.add_model.assert_not_called()
    model_manager.infer_from_request_sync.assert_not_called()


def test_serverless_sam3_3d_route_only_depends_on_sam3_3d_flag(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "CORE_MODEL_SAM3_ENABLED", False)
    monkeypatch.setattr(http_api, "SAM3_3D_OBJECTS_ENABLED", True)
    interface, _, _, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )

    paths = _route_paths(interface)
    assert "/sam3/embed_image" not in paths
    assert "/sam3_3d/infer" in paths


def test_serverless_does_not_register_sam3_3d_route_when_sam3_3d_flag_is_disabled(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "CORE_MODEL_SAM3_ENABLED", True)
    monkeypatch.setattr(http_api, "SAM3_3D_OBJECTS_ENABLED", False)
    interface, _, _, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )

    paths = _route_paths(interface)
    assert "/sam3/embed_image" in paths
    assert "/sam3_3d/infer" not in paths


def test_serverless_registers_pp_ocr_route_when_model_flag_is_enabled(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "CORE_MODEL_PPOCR_ENABLED", True)
    monkeypatch.setattr(http_api, "USE_INFERENCE_MODELS", True)
    interface, _, _, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )

    paths = _route_paths(interface)
    assert "/ocr/pp-ocr" in paths


def test_serverless_does_not_register_pp_ocr_route_when_model_flag_is_disabled(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "CORE_MODEL_PPOCR_ENABLED", False)
    monkeypatch.setattr(http_api, "USE_INFERENCE_MODELS", True)
    interface, _, _, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )

    paths = _route_paths(interface)
    assert "/ocr/pp-ocr" not in paths


def test_serverless_pp_ocr_route_returns_404_without_inference_models(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "CORE_MODEL_PPOCR_ENABLED", True)
    monkeypatch.setattr(http_api, "USE_INFERENCE_MODELS", False)
    interface, model_manager, _, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )

    paths = _route_paths(interface)
    assert "/ocr/pp-ocr" in paths
    with TestClient(interface.app) as client:
        response = client.post(
            "/ocr/pp-ocr",
            params={"api_key": "test-api-key"},
            json={
                "image": {
                    "type": "url",
                    "value": "https://example.com/test.jpg",
                }
            },
        )
    assert response.status_code == 404
    model_manager.add_model.assert_not_called()


def test_infer_lmm_with_model_id_uses_alias_registry_key(monkeypatch) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0
    model_manager.infer_from_request_sync.return_value = _DummyResponse()

    interface = http_api.HttpInterface(model_manager=model_manager)

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json={
                "model_id": "florence-2-base",
                "image": {
                    "type": "url",
                    "value": "https://example.com/test.jpg",
                },
                "prompt": "caption",
            },
        )

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    model_manager.add_model.assert_called_once_with(
        "florence-pretrains/3",
        "query-api-key",
        model_id_alias="florence-2-base",
        countinference=None,
        service_secret=None,
    )
    model_manager.infer_from_request_sync.assert_called_once()
    assert model_manager.infer_from_request_sync.call_args.args[0] == "florence-2-base"
    inference_request = model_manager.infer_from_request_sync.call_args.args[1]
    assert inference_request.model_id == "florence-2-base"
    assert inference_request.api_key == "query-api-key"


@pytest.mark.parametrize(
    "body_fields, expected_model_id",
    [
        ({"model_id": "depth-anything-v3/small"}, "depth-anything-v3/small"),
        ({"depth_version_id": "base"}, "depth-anything-v2/base"),
        ({}, "depth-anything-v2/small"),
        ({"model_id": None}, "depth-anything-v2/small"),
    ],
)
def test_depth_estimation_uses_query_api_key_for_model_loading(
    monkeypatch, body_fields, expected_model_id
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "DEPTH_ESTIMATION_ENABLED", True)
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0
    model_manager.infer_from_request_sync.return_value = _DummyDepthResponse()

    interface = http_api.HttpInterface(model_manager=model_manager)

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/depth-estimation",
            params={"api_key": "query-api-key"},
            json={
                **body_fields,
                "image": {
                    "type": "url",
                    "value": "https://example.com/test.jpg",
                },
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["image"] == "depth-image"
    # default stays wire-compatible with clients that predate depth_map_format
    assert payload["depth_map_format"] == "json"
    assert payload["normalized_depth"] == _DUMMY_DEPTH_MAP.tolist()
    model_manager.add_model.assert_called_once_with(
        expected_model_id,
        "query-api-key",
        countinference=None,
        service_secret=None,
    )
    model_manager.infer_from_request_sync.assert_called_once()
    inference_request = model_manager.infer_from_request_sync.call_args.args[1]
    assert inference_request.model_id == expected_model_id
    assert inference_request.api_key == "query-api-key"


def test_depth_estimation_png16_format_returns_decodable_payload(monkeypatch) -> None:
    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "DEPTH_ESTIMATION_ENABLED", True)
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0
    model_manager.infer_from_request_sync.return_value = _DummyDepthResponse()

    interface = http_api.HttpInterface(model_manager=model_manager)

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/depth-estimation",
            params={"api_key": "query-api-key"},
            json={
                "model_id": "depth-anything-v3/small",
                "depth_map_format": "png16",
                "image": {
                    "type": "url",
                    "value": "https://example.com/test.jpg",
                },
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["depth_map_format"] == "png16"
    decoded = decode_png_normalized_depth(payload["normalized_depth"])
    assert np.allclose(decoded, _DUMMY_DEPTH_MAP, atol=1.0 / 65535)


def test_depth_estimation_json_format_returns_legacy_shape(monkeypatch) -> None:
    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "DEPTH_ESTIMATION_ENABLED", True)
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0
    model_manager.infer_from_request_sync.return_value = _DummyDepthResponse()

    interface = http_api.HttpInterface(model_manager=model_manager)

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/depth-estimation",
            params={"api_key": "query-api-key"},
            json={
                "model_id": "depth-anything-v3/small",
                "depth_map_format": "json",
                "image": {
                    "type": "url",
                    "value": "https://example.com/test.jpg",
                },
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["depth_map_format"] == "json"
    assert payload["normalized_depth"] == _DUMMY_DEPTH_MAP.tolist()
    assert payload["image"] == "depth-image"


@pytest.mark.parametrize(
    "body_fields",
    [
        {},
        {"model_id": None},
        {"depth_version_id": "base"},
        {"model_id": None, "depth_version_id": "base"},
    ],
)
def test_depth_estimation_with_model_id_path_sets_request_model_id(
    monkeypatch, body_fields
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "DEPTH_ESTIMATION_ENABLED", True)
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0
    model_manager.infer_from_request_sync.return_value = _DummyDepthResponse()

    interface = http_api.HttpInterface(model_manager=model_manager)

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/depth-estimation/depth-anything-v3/small",
            params={"api_key": "query-api-key"},
            json={
                **body_fields,
                "image": {
                    "type": "url",
                    "value": "https://example.com/test.jpg",
                },
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["image"] == "depth-image"
    assert payload["depth_map_format"] == "json"
    assert payload["normalized_depth"] == _DUMMY_DEPTH_MAP.tolist()
    model_manager.add_model.assert_called_once_with(
        "depth-anything-v3/small",
        "query-api-key",
        countinference=None,
        service_secret=None,
    )
    model_manager.infer_from_request_sync.assert_called_once()
    inference_request = model_manager.infer_from_request_sync.call_args.args[1]
    assert inference_request.model_id == "depth-anything-v3/small"
    assert inference_request.api_key == "query-api-key"


def test_depth_estimation_with_model_id_path_rejects_body_mismatch(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "DEPTH_ESTIMATION_ENABLED", True)
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0

    interface = http_api.HttpInterface(model_manager=model_manager)

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/depth-estimation/depth-anything-v3/small",
            params={"api_key": "query-api-key"},
            json={
                "model_id": "depth-anything-v3/base",
                "image": {
                    "type": "url",
                    "value": "https://example.com/test.jpg",
                },
            },
        )

    assert response.status_code == 400
    assert response.json()["message"] == (
        "Model ID mismatch: path specifies 'depth-anything-v3/small' "
        "but request body specifies 'depth-anything-v3/base'"
    )
    model_manager.add_model.assert_not_called()
    model_manager.infer_from_request_sync.assert_not_called()


def test_serverless_auth_middleware_logs_request_received_with_execution_id(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "API_LOGGING_ENABLED", True)
    monkeypatch.setattr(http_api, "EXECUTION_ID_HEADER", "X-Execution-Id")
    log_mock = MagicMock()
    # Request-received logs at DEBUG since #2877 (per-request INFO doubled
    # serverless log volume); the denial log below stays at INFO.
    monkeypatch.setattr(http_api.logger, "debug", log_mock)
    interface, _, _, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            headers={
                CORRELATION_ID_HEADER: "request-123",
                "X-Execution-Id": "execution-123",
            },
            json=_make_inference_request(),
        )

    assert response.status_code == 200
    log_mock.assert_any_call(
        http_api.REQUEST_RECEIVED_LOG_MESSAGE,
        method="POST",
        path="/infer/lmm/florence-2-base",
        request_id="request-123",
        execution_id="execution-123",
    )


def test_serverless_auth_middleware_skips_request_received_log_when_api_logging_disabled(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "API_LOGGING_ENABLED", False)
    log_mock = MagicMock()
    # Watch DEBUG (where request-received logs since #2877) so this test
    # actually guards the API_LOGGING_ENABLED gate instead of passing
    # vacuously against a level the message never uses.
    monkeypatch.setattr(http_api.logger, "debug", log_mock)
    interface, _, _, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )

    assert response.status_code == 200
    request_received_calls = (
        call
        for call in log_mock.call_args_list
        if call.args and call.args[0] == http_api.REQUEST_RECEIVED_LOG_MESSAGE
    )
    assert list(request_received_calls) == []


def test_startup_preload_uses_same_alias_registry_key_as_live_requests(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", False)
    monkeypatch.setattr(http_api, "PRELOAD_MODELS", ["florence-2-base"])
    monkeypatch.setattr(http_api, "PINNED_MODELS", ["florence-2-base"])
    monkeypatch.setattr(http_api, "PRELOAD_API_KEY", "preload-key")
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0

    interface = http_api.HttpInterface(model_manager=model_manager)

    with TestClient(interface.app) as client:
        deadline = time.monotonic() + 1
        response = client.get("/readiness")
        while response.status_code != 200 and time.monotonic() < deadline:
            time.sleep(0.01)
            response = client.get("/readiness")

    assert response.status_code == 200
    model_manager.add_model.assert_called_once_with(
        "florence-pretrains/3",
        "preload-key",
        model_id_alias="florence-2-base",
    )
    model_manager.pin_model.assert_called_once_with("florence-2-base")


def test_startup_preload_pins_before_loading(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", False)
    monkeypatch.setattr(http_api, "PRELOAD_MODELS", ["florence-2-base"])
    monkeypatch.setattr(http_api, "PINNED_MODELS", ["florence-2-base"])
    monkeypatch.setattr(http_api, "PRELOAD_API_KEY", "preload-key")
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0

    interface = http_api.HttpInterface(model_manager=model_manager)

    with TestClient(interface.app) as client:
        deadline = time.monotonic() + 1
        response = client.get("/readiness")
        while response.status_code != 200 and time.monotonic() < deadline:
            time.sleep(0.01)
            response = client.get("/readiness")

    assert response.status_code == 200
    call_names = [mock_call[0] for mock_call in model_manager.mock_calls]
    assert call_names.index("pin_model") < call_names.index("add_model")


def test_startup_preload_pins_model_that_failed_to_load(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", False)
    monkeypatch.setattr(http_api, "PRELOAD_MODELS", ["florence-2-base"])
    monkeypatch.setattr(http_api, "PINNED_MODELS", ["florence-2-base"])
    monkeypatch.setattr(http_api, "PRELOAD_API_KEY", "preload-key")
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0
    model_manager.add_model.side_effect = RuntimeError("boom")

    interface = http_api.HttpInterface(model_manager=model_manager)

    with TestClient(interface.app) as client:
        deadline = time.monotonic() + 1
        response = client.get("/readiness")
        while response.status_code != 200 and time.monotonic() < deadline:
            time.sleep(0.01)
            response = client.get("/readiness")

    assert response.status_code == 200
    model_manager.pin_model.assert_called_once_with("florence-2-base")


def test_startup_preload_does_not_pin_unpinned_model(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", False)
    monkeypatch.setattr(http_api, "PRELOAD_MODELS", ["florence-2-base"])
    monkeypatch.setattr(http_api, "PINNED_MODELS", None)
    monkeypatch.setattr(http_api, "PRELOAD_API_KEY", "preload-key")
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0

    interface = http_api.HttpInterface(model_manager=model_manager)

    with TestClient(interface.app) as client:
        deadline = time.monotonic() + 1
        response = client.get("/readiness")
        while response.status_code != 200 and time.monotonic() < deadline:
            time.sleep(0.01)
            response = client.get("/readiness")

    assert response.status_code == 200
    model_manager.add_model.assert_called_once()
    model_manager.pin_model.assert_not_called()


def test_serverless_auth_middleware_allows_authorized_key_and_caches(
    monkeypatch,
) -> None:
    interface, _, usage_check_mock, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )

    with TestClient(interface.app) as client:
        first_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )
        second_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert first_response.headers[WORKSPACE_ID_HEADER] == "rf-inference-benchmark"
    assert second_response.headers[WORKSPACE_ID_HEADER] == "rf-inference-benchmark"
    assert usage_check_mock.await_count == 1


@pytest.mark.parametrize(
    "usage_check_result",
    [
        ServerlessUsageCheckResponse(status_code=200),
        ServerlessUsageCheckResponse(status_code=200, workspace_id=""),
        ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
        ),
        ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=False,
        ),
        ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="workspace\r\nx",
            under_cap=True,
        ),
        ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            workspace_db_id="workspace\r\nx",
            under_cap=True,
        ),
    ],
)
def test_serverless_auth_middleware_rejects_and_does_not_cache_incomplete_success(
    monkeypatch,
    usage_check_result,
) -> None:
    interface, model_manager, usage_check_mock, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=usage_check_result,
    )

    with TestClient(interface.app) as client:
        first_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )
        second_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )

    assert first_response.status_code == 500
    assert second_response.status_code == 500
    assert first_response.json() == {
        "status": 500,
        "message": (
            "Serverless authorization failed because the usage check returned "
            "incomplete data."
        ),
    }
    assert second_response.json() == first_response.json()
    assert usage_check_mock.await_count == 2
    model_manager.add_model.assert_not_called()
    model_manager.infer_from_request_sync.assert_not_called()


def test_serverless_auth_middleware_rejects_unexpected_usage_check_status(
    monkeypatch,
) -> None:
    interface, model_manager, usage_check_mock, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(status_code=503),
    )

    with TestClient(interface.app) as client:
        first_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )
        second_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )

    assert first_response.status_code == 500
    assert second_response.status_code == 500
    assert first_response.json() == {
        "status": 500,
        "message": (
            "Serverless authorization failed because the usage check returned "
            "an unexpected status (503)."
        ),
    }
    assert second_response.json() == first_response.json()
    assert usage_check_mock.await_count == 2
    model_manager.add_model.assert_not_called()
    model_manager.infer_from_request_sync.assert_not_called()


def test_serverless_auth_middleware_sets_assume_identity_workspace_db_id_context(
    monkeypatch,
) -> None:
    import inference.core.roboflow_api as roboflow_api

    context_values = []
    interface, model_manager, _, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            workspace_db_id="workspace-db-id",
            under_cap=True,
        ),
    )

    def _capture_context(*args, **kwargs):
        context_values.append(
            roboflow_api.assume_identity_authorised_workspace_db_id.get()
        )
        return _DummyResponse()

    model_manager.infer_from_request_sync.side_effect = _capture_context

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )

    assert response.status_code == 200
    assert context_values == ["workspace-db-id"]
    assert response.headers[WORKSPACE_ID_HEADER] == "rf-inference-benchmark"
    assert roboflow_api.assume_identity_authorised_workspace_db_id.get() is None


def test_serverless_auth_middleware_refreshes_cached_entry_missing_workspace_db_id(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api
    import inference.core.roboflow_api as roboflow_api

    context_values = []
    interface, model_manager, usage_check_mock, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )
    monkeypatch.setattr(
        http_api, "ROBOFLOW_ASSUME_IDENTITY_SERVICE_ACCESS_TOKEN", "assume-token"
    )
    usage_check_mock.side_effect = [
        ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
        ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            workspace_db_id="workspace-db-id",
            under_cap=True,
        ),
    ]

    def _capture_context(*args, **kwargs):
        context_values.append(
            roboflow_api.assume_identity_authorised_workspace_db_id.get()
        )
        return _DummyResponse()

    model_manager.infer_from_request_sync.side_effect = _capture_context

    with TestClient(interface.app) as client:
        first_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )
        second_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )

    assert first_response.status_code == 500
    assert second_response.status_code == 200
    assert WORKSPACE_ID_HEADER not in first_response.headers
    assert second_response.headers[WORKSPACE_ID_HEADER] == "rf-inference-benchmark"
    assert context_values == ["workspace-db-id"]
    assert usage_check_mock.await_count == 2
    assert roboflow_api.assume_identity_authorised_workspace_db_id.get() is None


def test_serverless_auth_middleware_caches_unauthorized_response(monkeypatch) -> None:
    interface, model_manager, usage_check_mock, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(status_code=401),
    )

    with TestClient(interface.app) as client:
        first_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )
        second_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )

    assert first_response.status_code == 401
    assert second_response.status_code == 401
    assert (
        first_response.json()["message"]
        == "Unauthorized api_key. This key is not authorized for serverless inference."
    )
    assert second_response.json() == first_response.json()
    assert usage_check_mock.await_count == 1
    model_manager.add_model.assert_not_called()
    model_manager.infer_from_request_sync.assert_not_called()


def test_serverless_auth_middleware_caches_payment_required_response(
    monkeypatch,
) -> None:
    interface, model_manager, usage_check_mock, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=402,
            workspace_id="rf-inference-benchmark",
            under_cap=False,
            error="Workspace is billing-restricted.",
        ),
    )

    with TestClient(interface.app) as client:
        first_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )
        second_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )

    assert first_response.status_code == 402
    assert second_response.status_code == 402
    assert (
        "cannot currently spend credits for serverless inference"
        in first_response.json()["message"]
    )
    assert "Workspace is billing-restricted." in first_response.json()["message"]
    assert second_response.json() == first_response.json()
    assert first_response.headers[WORKSPACE_ID_HEADER] == "rf-inference-benchmark"
    assert second_response.headers[WORKSPACE_ID_HEADER] == "rf-inference-benchmark"
    assert usage_check_mock.await_count == 1
    model_manager.add_model.assert_not_called()
    model_manager.infer_from_request_sync.assert_not_called()


def test_serverless_auth_middleware_sanitizes_malformed_payment_required_identity(
    monkeypatch,
) -> None:
    interface, model_manager, usage_check_mock, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=402,
            workspace_id="workspace\r\nx",
            workspace_db_id="\x00workspace",
            under_cap=False,
        ),
    )

    with TestClient(interface.app) as client:
        first_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )
        second_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )

    assert first_response.status_code == 402
    assert second_response.status_code == 402
    assert WORKSPACE_ID_HEADER not in first_response.headers
    assert WORKSPACE_ID_HEADER not in second_response.headers
    assert usage_check_mock.await_count == 1
    model_manager.add_model.assert_not_called()
    model_manager.infer_from_request_sync.assert_not_called()


def test_serverless_auth_middleware_adds_observability_headers_and_logs_on_denial(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "EXECUTION_ID_HEADER", "X-Execution-Id")
    monkeypatch.setattr(http_api, "get_trace_id", lambda: "trace-123")
    monkeypatch.setattr(http_api, "API_LOGGING_ENABLED", True)
    denied_log_mock = MagicMock()
    monkeypatch.setattr(http_api.logger, "info", denied_log_mock)
    interface, _, _, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=402,
            workspace_id="rf-inference-benchmark",
            under_cap=False,
            error="Workspace is billing-restricted.",
        ),
    )

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            headers={
                CORRELATION_ID_HEADER: "request-123",
                "X-Execution-Id": "execution-123",
            },
            json=_make_inference_request(),
        )

    assert response.status_code == 402
    assert response.headers[WORKSPACE_ID_HEADER] == "rf-inference-benchmark"
    assert response.headers[CORRELATION_ID_HEADER] == "request-123"
    assert response.headers["X-Execution-Id"] == "execution-123"
    assert response.headers[TRACE_ID_HEADER] == "trace-123"
    assert PROCESSING_TIME_HEADER in response.headers
    denied_log_mock.assert_any_call(
        "Serverless authorization denied",
        method="POST",
        path="/infer/lmm/florence-2-base",
        status_code=402,
        denial_message=(
            "This workspace cannot currently spend credits for serverless inference. "
            "Verify billing or credit cap settings. Workspace is billing-restricted."
        ),
        request_id="request-123",
        execution_id="execution-123",
        workspace_id="rf-inference-benchmark",
        cache_hit=False,
    )


def test_serverless_auth_middleware_uses_auth_only_path_for_internal_non_billable_requests(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(roboflow_api, "ROBOFLOW_SERVICE_SECRET", "shared-secret")
    interface, _, usage_check_mock, workspace_lookup_mock = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=402,
            workspace_id="rf-inference-benchmark",
            under_cap=False,
            error="Workspace is billing-restricted.",
        ),
    )

    with TestClient(interface.app) as client:
        first_response = client.post(
            "/infer/lmm/florence-2-base",
            params={
                "api_key": "query-api-key",
                "countinference": "false",
                "service_secret": "shared-secret",
            },
            json=_make_inference_request(),
        )
        second_response = client.post(
            "/infer/lmm/florence-2-base",
            params={
                "api_key": "query-api-key",
                "countinference": "false",
                "service_secret": "shared-secret",
            },
            json=_make_inference_request(),
        )

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert first_response.headers[WORKSPACE_ID_HEADER] == "rf-inference-benchmark"
    assert second_response.headers[WORKSPACE_ID_HEADER] == "rf-inference-benchmark"
    assert usage_check_mock.await_count == 0
    assert workspace_lookup_mock.await_count == 1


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
def test_serverless_auth_middleware_rejects_and_does_not_cache_invalid_auth_only_workspace(
    monkeypatch,
    invalid_workspace_id,
) -> None:
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_SERVICE_SECRET", "shared-secret")
    interface, model_manager, usage_check_mock, workspace_lookup_mock = (
        _build_serverless_interface(
            monkeypatch=monkeypatch,
            usage_check_result=ServerlessUsageCheckResponse(
                status_code=402,
                workspace_id="rf-inference-benchmark",
                under_cap=False,
            ),
            workspace_lookup_result=invalid_workspace_id,
        )
    )

    with TestClient(interface.app) as client:
        responses = [
            client.post(
                "/infer/lmm/florence-2-base",
                params={
                    "api_key": "query-api-key",
                    "countinference": "false",
                    "service_secret": "shared-secret",
                },
                json=_make_inference_request(),
            )
            for _ in range(2)
        ]

    assert [response.status_code for response in responses] == [500, 500]
    assert responses[0].json() == {
        "status": 500,
        "message": (
            "Serverless authorization failed because workspace lookup returned "
            "an invalid identity."
        ),
    }
    assert responses[1].json() == responses[0].json()
    assert usage_check_mock.await_count == 0
    assert workspace_lookup_mock.await_count == 2
    model_manager.add_model.assert_not_called()
    model_manager.infer_from_request_sync.assert_not_called()


def test_serverless_auth_middleware_keeps_non_billable_and_billable_cache_entries_separate(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(roboflow_api, "ROBOFLOW_SERVICE_SECRET", "shared-secret")
    interface, model_manager, usage_check_mock, workspace_lookup_mock = (
        _build_serverless_interface(
            monkeypatch=monkeypatch,
            usage_check_result=ServerlessUsageCheckResponse(
                status_code=402,
                workspace_id="rf-inference-benchmark",
                under_cap=False,
                error="Workspace is billing-restricted.",
            ),
        )
    )

    with TestClient(interface.app) as client:
        non_billable_response = client.post(
            "/infer/lmm/florence-2-base",
            params={
                "api_key": "query-api-key",
                "countinference": "false",
                "service_secret": "shared-secret",
            },
            json=_make_inference_request(),
        )
        billable_response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-api-key"},
            json=_make_inference_request(),
        )

    assert non_billable_response.status_code == 200
    assert billable_response.status_code == 402
    assert usage_check_mock.await_count == 1
    assert workspace_lookup_mock.await_count == 1
    assert model_manager.infer_from_request_sync.call_count == 1


def test_serverless_auth_middleware_does_not_accept_empty_service_secret(
    monkeypatch,
) -> None:
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_SERVICE_SECRET", "")
    interface, model_manager, usage_check_mock, workspace_lookup_mock = (
        _build_serverless_interface(
            monkeypatch=monkeypatch,
            usage_check_result=ServerlessUsageCheckResponse(
                status_code=402,
                workspace_id="rf-inference-benchmark",
                under_cap=False,
                error="Workspace is billing-restricted.",
            ),
        )
    )

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            params={
                "api_key": "query-api-key",
                "countinference": "false",
                "service_secret": "",
            },
            json=_make_inference_request(),
        )

    assert response.status_code == 402
    assert usage_check_mock.await_count == 1
    assert workspace_lookup_mock.await_count == 0
    assert model_manager.infer_from_request_sync.call_count == 0


def test_serverless_auth_middleware_rejects_host_header_path_injection(
    monkeypatch,
) -> None:
    # CVE-2026-48710 (BadHost): vulnerable Starlette derived request.url.path
    # from the Host header. A Host value containing `/`, `?`, or `#` could make
    # request.url.path appear to be an allowlisted route (e.g. "/docs") while
    # ASGI routed the request to an authenticated handler. Guard against both
    # the dependency regressing and the middleware drifting back to
    # request.url.path by asserting auth is still enforced when malicious Host
    # headers are sent at a protected endpoint.
    interface, model_manager, _, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )

    injection_hosts = [
        "testserver/docs?",
        "testserver?/docs",
        "testserver/healthz?",
        "testserver/_next/x",
        "testserver/static/x",
        "testserver#/docs",
    ]

    with TestClient(interface.app) as client:
        for host in injection_hosts:
            response = client.post(
                "/infer/lmm/florence-2-base",
                headers={"Host": host},
                json=_make_inference_request(),
            )
            assert response.status_code == 401, (
                f"Host-injection bypass for header {host!r}: expected 401, "
                f"got {response.status_code}"
            )

    model_manager.infer_from_request_sync.assert_not_called()


def test_dedicated_deployment_auth_middleware_rejects_host_header_path_injection(
    monkeypatch,
) -> None:
    # CVE-2026-48710 (BadHost) — sibling coverage for the dedicated-deployment
    # auth middleware (check_authorization). Same shape as the serverless test
    # so a future refactor that drops scope_path in one middleware but not the
    # other still trips a regression.
    interface, model_manager, workspace_lookup_mock = (
        _build_dedicated_deployment_interface(monkeypatch=monkeypatch)
    )

    injection_hosts = [
        "testserver/docs?",
        "testserver?/docs",
        "testserver/healthz?",
        "testserver/redoc?",
        "testserver/_next/x",
        "testserver/static/x",
        "testserver#/docs",
    ]

    with TestClient(interface.app) as client:
        for host in injection_hosts:
            response = client.post(
                "/infer/lmm/florence-2-base",
                headers={"Host": host},
                json=_make_inference_request(),
            )
            assert response.status_code == 401, (
                f"Host-injection bypass for header {host!r}: expected 401, "
                f"got {response.status_code}"
            )

    model_manager.infer_from_request_sync.assert_not_called()
    workspace_lookup_mock.assert_not_called()


# A representative spread of paths the workspace-allowlist middleware must
# guard. Mix of: real POST inference handlers, a non-exempt GET, a registered
# admin POST, and an unregistered route (the middleware runs before FastAPI's
# 404, so even unregistered paths must produce a 401 instead of leaking 404).
# Used to parametrise the rejection tests below so a future refactor that
# skips the middleware on any path family trips a regression.
_SECURED_GATE_TARGETS = [
    ("POST", "/infer/lmm/florence-2-base"),
    ("POST", "/infer/object_detection"),
    ("POST", "/infer/instance_segmentation"),
    ("POST", "/infer/classification"),
    ("POST", "/model/add"),
    ("GET", "/device/stats"),
    ("POST", "/some/unregistered/secured/path"),
]


def _send_secured_request(client, method, path, *, api_key=None, location="query"):
    """Drive a request through the middleware for parametrised tests.

    The body is irrelevant for the middleware (it runs before route
    validation), so we send a generic JSON payload on POST and nothing on
    GET. `api_key`, when provided, is placed in the channel selected by
    `location`: "query" (default - where the middleware looks first),
    "body" (JSON field, POST only), or "bearer"
    (`Authorization: Bearer <api_key>` header - checked after query, before body).
    """
    kwargs = {}
    payload = _make_inference_request()
    if api_key is not None:
        if location == "query":
            kwargs["params"] = {"api_key": api_key}
        elif location == "body":
            assert method == "POST", "body location requires a POST request"
            payload["api_key"] = api_key
        elif location == "bearer":
            kwargs["headers"] = {"Authorization": f"Bearer {api_key}"}
        else:
            raise ValueError(f"Unknown api_key location: {location}")
    if method == "POST":
        kwargs["json"] = payload
    return client.request(method, path, **kwargs)


def test_local_whitelist_alone_enables_middleware_and_allows_matching_workspace(
    monkeypatch,
) -> None:
    interface, _, workspace_lookup_mock = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        workspace_lookup_result="local-allowed-ws",
        dedicated_workspace_url=None,
        local_whitelist=["local-allowed-ws"],
    )

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "key-for-allowed-ws"},
            json=_make_inference_request(),
        )

    assert response.status_code == 200
    workspace_lookup_mock.assert_awaited_once_with(api_key="key-for-allowed-ws")


@pytest.mark.parametrize("method,path", _SECURED_GATE_TARGETS)
def test_local_whitelist_alone_rejects_non_matching_workspace(
    monkeypatch, method, path
) -> None:
    interface, _, _ = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        workspace_lookup_result="some-other-ws",
        dedicated_workspace_url=None,
        local_whitelist=["local-allowed-ws"],
    )

    with TestClient(interface.app) as client:
        response = _send_secured_request(
            client, method, path, api_key="key-for-other-ws"
        )

    assert (
        response.status_code == 401
    ), f"{method} {path}: expected 401, got {response.status_code}"
    assert response.json() == {"status": 401, "message": "Unauthorized api_key"}


def test_dedicated_workspace_remains_accepted_when_local_whitelist_is_also_set(
    monkeypatch,
) -> None:
    """Union semantics — the dedicated path must keep working after the local
    whitelist is added alongside it."""
    interface, _, _ = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        workspace_lookup_result="dedicated-workspace",
        dedicated_workspace_url="dedicated-workspace",
        local_whitelist=["local-allowed-ws"],
    )

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "key-for-dedicated"},
            json=_make_inference_request(),
        )

    assert response.status_code == 200


def test_locally_whitelisted_workspace_is_accepted_in_union_with_dedicated(
    monkeypatch,
) -> None:
    """A workspace that is in the local whitelist but does NOT match the
    dedicated URL must still be accepted when both env vars are set."""
    interface, _, _ = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        workspace_lookup_result="local-allowed-ws",
        dedicated_workspace_url="dedicated-workspace",
        local_whitelist=["local-allowed-ws"],
    )

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "key-for-local"},
            json=_make_inference_request(),
        )

    assert response.status_code == 200


@pytest.mark.parametrize("method,path", _SECURED_GATE_TARGETS)
def test_workspace_outside_both_allowlists_is_rejected(
    monkeypatch, method, path
) -> None:
    interface, _, _ = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        workspace_lookup_result="some-other-ws",
        dedicated_workspace_url="dedicated-workspace",
        local_whitelist=["local-allowed-ws"],
    )

    with TestClient(interface.app) as client:
        response = _send_secured_request(client, method, path, api_key="key-for-other")

    assert (
        response.status_code == 401
    ), f"{method} {path}: expected 401, got {response.status_code}"


def test_local_whitelist_with_multiple_entries_accepts_each_member(monkeypatch) -> None:
    import inference.core.interfaces.http.http_api as http_api

    workspace_for_key = {
        "key-a": "ws-a",
        "key-b": "ws-b",
        "key-c": "ws-c",
    }

    async def lookup(api_key: str) -> str:
        return workspace_for_key[api_key]

    interface, _, workspace_lookup_mock = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        dedicated_workspace_url=None,
        local_whitelist=["ws-a", "ws-b", "ws-c"],
    )
    # Override the lookup with a per-key one (the helper installs a single
    # AsyncMock(return_value=...) which is fine for most tests but not for
    # this one).
    monkeypatch.setattr(
        http_api, "get_roboflow_workspace_async", AsyncMock(side_effect=lookup)
    )

    with TestClient(interface.app) as client:
        for api_key in ("key-a", "key-b", "key-c"):
            response = client.post(
                "/infer/lmm/florence-2-base",
                params={"api_key": api_key},
                json=_make_inference_request(),
            )
            assert (
                response.status_code == 200
            ), f"{api_key} should map to a whitelisted workspace"


@pytest.mark.parametrize("method,path", _SECURED_GATE_TARGETS)
def test_local_whitelist_middleware_rejects_request_without_api_key(
    monkeypatch, method, path
) -> None:
    interface, _, workspace_lookup_mock = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        dedicated_workspace_url=None,
        local_whitelist=["local-allowed-ws"],
    )

    with TestClient(interface.app) as client:
        response = _send_secured_request(client, method, path)

    assert (
        response.status_code == 401
    ), f"{method} {path}: expected 401, got {response.status_code}"
    assert response.json() == {"status": 401, "message": "Unauthorized api_key"}
    workspace_lookup_mock.assert_not_awaited()


@pytest.mark.parametrize("method,path", _SECURED_GATE_TARGETS)
def test_local_whitelist_middleware_returns_401_when_roboflow_api_rejects_key(
    monkeypatch, method, path
) -> None:
    interface, _, _ = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        dedicated_workspace_url=None,
        local_whitelist=["local-allowed-ws"],
        workspace_lookup_side_effect=RoboflowAPINotAuthorizedError("key revoked"),
    )

    with TestClient(interface.app) as client:
        response = _send_secured_request(client, method, path, api_key="revoked-key")

    assert (
        response.status_code == 401
    ), f"{method} {path}: expected 401, got {response.status_code}"


def test_local_whitelist_middleware_caches_successful_workspace_lookup(
    monkeypatch,
) -> None:
    interface, _, workspace_lookup_mock = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        workspace_lookup_result="local-allowed-ws",
        dedicated_workspace_url=None,
        local_whitelist=["local-allowed-ws"],
    )

    with TestClient(interface.app) as client:
        for _ in range(3):
            response = client.post(
                "/infer/lmm/florence-2-base",
                params={"api_key": "same-key"},
                json=_make_inference_request(),
            )
            assert response.status_code == 200

    assert workspace_lookup_mock.await_count == 1, (
        "After the first lookup, the api_key/workspace_id pair is cached "
        "and the upstream Roboflow API must not be hit again"
    )


@pytest.mark.parametrize(
    "exempt_path",
    [
        "/healthz",
        "/readiness",
        "/info",
        "/openapi.json",
    ],
)
def test_local_whitelist_middleware_skips_check_for_exempt_paths(
    monkeypatch, exempt_path
) -> None:
    """Liveness and metadata endpoints must remain reachable without an
    api_key even when the local-deployment allowlist is enforcing auth."""
    interface, _, workspace_lookup_mock = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        dedicated_workspace_url=None,
        local_whitelist=["local-allowed-ws"],
    )

    with TestClient(interface.app) as client:
        response = client.get(exempt_path)

    assert response.status_code == 200, f"{exempt_path} must bypass the auth middleware"
    workspace_lookup_mock.assert_not_awaited()


def test_middleware_is_not_installed_when_neither_env_var_is_set(monkeypatch) -> None:
    """Pins the gate at http_api.py:985 — when neither
    `DEDICATED_DEPLOYMENT_WORKSPACE_URL` nor
    `WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT` is set, the middleware is
    never installed and unauthenticated requests proceed (community default).
    """
    interface, _, workspace_lookup_mock = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        dedicated_workspace_url=None,
        local_whitelist=None,
    )

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "anything"},
            json=_make_inference_request(),
        )

    assert response.status_code == 200
    workspace_lookup_mock.assert_not_awaited()


def test_empty_local_whitelist_alone_does_not_enable_middleware(monkeypatch) -> None:
    """An empty list is falsy, so the gate `if DEDICATED_... or WORKSPACES_...`
    must NOT install the middleware when only an empty list is provided.
    Otherwise an operator who clears the env var to `""` (which `safe_split_value`
    can collapse to an empty list depending on implementation) would silently
    enable an allowlist that rejects every api_key."""
    interface, _, workspace_lookup_mock = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        dedicated_workspace_url=None,
        local_whitelist=[],
    )

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "anything"},
            json=_make_inference_request(),
        )

    assert response.status_code == 200
    workspace_lookup_mock.assert_not_awaited()


def test_depth_estimation_png8_format_returns_decodable_payload(monkeypatch) -> None:
    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "DEPTH_ESTIMATION_ENABLED", True)
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0
    model_manager.infer_from_request_sync.return_value = _DummyDepthResponse()

    interface = http_api.HttpInterface(model_manager=model_manager)

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/depth-estimation",
            params={"api_key": "query-api-key"},
            json={
                "model_id": "depth-anything-v3/small",
                "depth_map_format": "png8",
                "image": {
                    "type": "url",
                    "value": "https://example.com/test.jpg",
                },
            },
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["depth_map_format"] == "png8"
    decoded = decode_png_normalized_depth(payload["normalized_depth"])
    assert np.allclose(decoded, _DUMMY_DEPTH_MAP, atol=1.0 / 255)


# --- Header-based auth (Authorization: Bearer <api_key>) --------------------
#
# Precedence: query param > Authorization header > body field. The middleware
# tests below cover the auth gates; the route-level tests cover the chokepoint
# resolution that materialises the effective key onto request models (which is
# also what usage/billing attribution reads).


def _build_plain_interface(monkeypatch):
    """HttpInterface with NO auth middleware - self-hosted default."""
    import inference.core.interfaces.http.http_api as http_api

    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", False)
    monkeypatch.setattr(http_api, "LAMBDA", False)
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    monkeypatch.setattr(http_api, "WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT", None)
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0
    model_manager.infer_from_request_sync.return_value = _DummyResponse()
    interface = http_api.HttpInterface(model_manager=model_manager)
    return interface, model_manager


@pytest.mark.parametrize("location", ["query", "body", "bearer"])
def test_dedicated_middleware_accepts_key_from_each_location(
    monkeypatch, location
) -> None:
    interface, _, workspace_lookup_mock = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        workspace_lookup_result="local-allowed-ws",
        dedicated_workspace_url=None,
        local_whitelist=["local-allowed-ws"],
    )

    with TestClient(interface.app) as client:
        response = _send_secured_request(
            client,
            "POST",
            "/infer/lmm/florence-2-base",
            api_key="key-for-allowed-ws",
            location=location,
        )

    assert response.status_code == 200, f"location={location}"
    workspace_lookup_mock.assert_awaited_once_with(api_key="key-for-allowed-ws")


def test_dedicated_middleware_query_key_wins_over_bearer_header(
    monkeypatch,
) -> None:
    interface, _, workspace_lookup_mock = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        workspace_lookup_result="local-allowed-ws",
        dedicated_workspace_url=None,
        local_whitelist=["local-allowed-ws"],
    )

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-key"},
            headers={"Authorization": "Bearer header-key"},
            json=_make_inference_request(),
        )

    assert response.status_code == 200
    workspace_lookup_mock.assert_awaited_once_with(api_key="query-key")


def test_dedicated_middleware_bearer_header_wins_over_body_key(
    monkeypatch,
) -> None:
    interface, _, workspace_lookup_mock = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        workspace_lookup_result="local-allowed-ws",
        dedicated_workspace_url=None,
        local_whitelist=["local-allowed-ws"],
    )
    payload = _make_inference_request()
    payload["api_key"] = "body-key"

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            headers={"Authorization": "Bearer header-key"},
            json=payload,
        )

    assert response.status_code == 200
    workspace_lookup_mock.assert_awaited_once_with(api_key="header-key")


def test_dedicated_middleware_ignores_non_bearer_authorization_scheme(
    monkeypatch,
) -> None:
    interface, model_manager, workspace_lookup_mock = (
        _build_dedicated_deployment_interface(
            monkeypatch=monkeypatch,
            dedicated_workspace_url=None,
            local_whitelist=["local-allowed-ws"],
        )
    )

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            # only the auth scheme matters to the middleware - the value is a
            # plainly fake placeholder, not real base64 credentials
            headers={"Authorization": "Basic fake-basic-credentials"},
            json=_make_inference_request(),
        )

    assert response.status_code == 401
    workspace_lookup_mock.assert_not_called()
    model_manager.infer_from_request_sync.assert_not_called()


def test_dedicated_middleware_ignores_bearer_header_when_flag_disabled(
    monkeypatch,
) -> None:
    from inference.core.interfaces.http import api_key_resolution

    monkeypatch.setattr(api_key_resolution, "ALLOW_API_KEY_FROM_HEADERS", False)
    interface, model_manager, workspace_lookup_mock = (
        _build_dedicated_deployment_interface(
            monkeypatch=monkeypatch,
            dedicated_workspace_url=None,
            local_whitelist=["local-allowed-ws"],
        )
    )

    with TestClient(interface.app) as client:
        response = _send_secured_request(
            client,
            "POST",
            "/infer/lmm/florence-2-base",
            api_key="key-for-allowed-ws",
            location="bearer",
        )

    assert response.status_code == 401
    workspace_lookup_mock.assert_not_called()
    model_manager.infer_from_request_sync.assert_not_called()


@pytest.mark.parametrize("location", ["query", "body", "bearer"])
def test_serverless_auth_middleware_accepts_key_from_each_location(
    monkeypatch, location
) -> None:
    interface, _, usage_check_mock, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )

    with TestClient(interface.app) as client:
        response = _send_secured_request(
            client,
            "POST",
            "/infer/lmm/florence-2-base",
            api_key="my-api-key",
            location=location,
        )

    assert response.status_code == 200, f"location={location}"
    assert response.headers[WORKSPACE_ID_HEADER] == "rf-inference-benchmark"
    usage_check_mock.assert_awaited_once_with(api_key="my-api-key")


def test_serverless_auth_middleware_query_key_wins_over_bearer_header(
    monkeypatch,
) -> None:
    interface, _, usage_check_mock, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-key"},
            headers={"Authorization": "Bearer header-key"},
            json=_make_inference_request(),
        )

    assert response.status_code == 200
    usage_check_mock.assert_awaited_once_with(api_key="query-key")


@pytest.mark.parametrize(
    "location,expected_api_key",
    [
        ("query", "my-api-key"),
        ("body", "my-api-key"),
        ("bearer", "my-api-key"),
        (None, None),
    ],
)
def test_route_level_api_key_reaches_model_manager(
    monkeypatch, location, expected_api_key
) -> None:
    # The api_key handed to model_manager.add_model is the same value the
    # usage collector attributes billing to - this matrix is the guard for
    # the chokepoint fallbacks.
    interface, model_manager = _build_plain_interface(monkeypatch)

    with TestClient(interface.app) as client:
        response = _send_secured_request(
            client,
            "POST",
            "/infer/lmm/florence-2-base",
            api_key="my-api-key" if location else None,
            location=location or "query",
        )

    assert response.status_code == 200, f"location={location}"
    assert model_manager.add_model.call_count == 1
    assert model_manager.add_model.call_args.args[1] == expected_api_key


def test_route_level_query_key_wins_over_bearer_header(monkeypatch) -> None:
    interface, model_manager = _build_plain_interface(monkeypatch)

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            params={"api_key": "query-key"},
            headers={"Authorization": "Bearer header-key"},
            json=_make_inference_request(),
        )

    assert response.status_code == 200
    assert model_manager.add_model.call_args.args[1] == "query-key"


def test_route_level_bearer_header_wins_over_body_key(monkeypatch) -> None:
    interface, model_manager = _build_plain_interface(monkeypatch)
    payload = _make_inference_request()
    payload["api_key"] = "body-key"

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            headers={"Authorization": "Bearer header-key"},
            json=payload,
        )

    assert response.status_code == 200
    assert model_manager.add_model.call_args.args[1] == "header-key"


def test_serverless_middleware_bearer_header_wins_over_body_key(
    monkeypatch,
) -> None:
    interface, _, usage_check_mock, _ = _build_serverless_interface(
        monkeypatch=monkeypatch,
        usage_check_result=ServerlessUsageCheckResponse(
            status_code=200,
            workspace_id="rf-inference-benchmark",
            under_cap=True,
        ),
    )
    payload = _make_inference_request()
    payload["api_key"] = "body-key"

    with TestClient(interface.app) as client:
        response = client.post(
            "/infer/lmm/florence-2-base",
            headers={"Authorization": "Bearer header-key"},
            json=payload,
        )

    assert response.status_code == 200
    usage_check_mock.assert_awaited_once_with(api_key="header-key")


def test_workflows_run_receives_bearer_header_key(monkeypatch) -> None:
    import inference.core.interfaces.http.http_api as http_api

    interface, _ = _build_plain_interface(monkeypatch)
    engine = MagicMock()
    engine.run.return_value = []
    execution_engine_mock = MagicMock()
    execution_engine_mock.init.return_value = engine
    monkeypatch.setattr(http_api, "ExecutionEngine", execution_engine_mock)

    with TestClient(interface.app) as client:
        response = client.post(
            "/workflows/run",
            headers={"Authorization": "Bearer header-key"},
            json={
                "specification": {"version": "1.0", "inputs": [], "steps": []},
                "inputs": {},
            },
        )

    assert response.status_code == 200
    init_parameters = execution_engine_mock.init.call_args.kwargs["init_parameters"]
    assert init_parameters["workflows_core.api_key"] == "header-key"


def test_describe_workflow_interface_accepts_bearer_header_key(
    monkeypatch,
) -> None:
    import inference.core.interfaces.http.http_api as http_api
    from inference.core.entities.responses.workflows import DescribeInterfaceResponse

    interface, _ = _build_plain_interface(monkeypatch)
    handler_mock = MagicMock(
        return_value=DescribeInterfaceResponse(
            inputs={}, outputs={}, typing_hints={}, kinds_schemas={}
        )
    )
    monkeypatch.setattr(http_api, "handle_describe_workflows_interface", handler_mock)

    with TestClient(interface.app) as client:
        response = client.post(
            "/workflows/describe_interface",
            headers={"Authorization": "Bearer header-key"},
            json={"specification": {"version": "1.0", "inputs": [], "steps": []}},
        )

    assert response.status_code == 200
    handler_mock.assert_called_once()


def test_describe_workflow_interface_still_requires_api_key(monkeypatch) -> None:
    # The api_key body field became Optional (header-based auth), but the
    # "key required" contract is preserved: no channel -> MissingApiKeyError,
    # mapped to HTTP 400 (previously a pydantic 422).
    interface, _ = _build_plain_interface(monkeypatch)

    with TestClient(interface.app) as client:
        response = client.post(
            "/workflows/describe_interface",
            json={"specification": {"version": "1.0", "inputs": [], "steps": []}},
        )

    assert response.status_code == 400
    assert "API key is missing" in response.json()["message"]


# --- GET /secure-gateway/health -------------------------------------------
# Opt-in route (SECURE_GATEWAY_HEALTH_ENDPOINT_ENABLED, default False) that
# probes the configured proxy. The probe itself is unit-tested in
# handlers/test_secure_gateway.py; here we pin registration, gating, the
# relay of (status_code, payload) and the auth exemption.

SECURE_GATEWAY_HEALTH_PATH = "/secure-gateway/health"


def _build_interface_for_secure_gateway_health(
    monkeypatch,
    *,
    endpoint_enabled: bool,
    lambda_flag: bool = False,
    gcp_serverless: bool = False,
):
    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector,
        "async_push_usage_payloads",
        AsyncMock(),
    )
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", gcp_serverless)
    monkeypatch.setattr(http_api, "LAMBDA", lambda_flag)
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    monkeypatch.setattr(http_api, "WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT", None)
    monkeypatch.setattr(
        http_api, "SECURE_GATEWAY_HEALTH_ENDPOINT_ENABLED", endpoint_enabled
    )
    model_manager = MagicMock()
    model_manager.pingback = None
    model_manager.num_errors = 0
    return http_api.HttpInterface(model_manager=model_manager)


def _secure_gateway_payload(**kwargs):
    from inference.core.entities.responses.secure_gateway import (
        SecureGatewayHealthResponse,
    )

    return SecureGatewayHealthResponse(**kwargs)


def test_secure_gateway_health_route_is_absent_when_not_opted_in(monkeypatch) -> None:
    interface = _build_interface_for_secure_gateway_health(
        monkeypatch, endpoint_enabled=False
    )

    assert SECURE_GATEWAY_HEALTH_PATH not in _route_paths(interface)


def test_secure_gateway_health_route_is_registered_when_opted_in(monkeypatch) -> None:
    interface = _build_interface_for_secure_gateway_health(
        monkeypatch, endpoint_enabled=True
    )

    assert SECURE_GATEWAY_HEALTH_PATH in _route_paths(interface)


@pytest.mark.parametrize(
    "serverless_flags", [{"lambda_flag": True}, {"gcp_serverless": True}]
)
def test_secure_gateway_health_route_is_absent_on_serverless(
    monkeypatch, serverless_flags
) -> None:
    """Serverless has no SECURE_GATEWAY and the Lambda authorizer cannot carry
    the route - it must not exist there even when the flag is on."""
    interface = _build_interface_for_secure_gateway_health(
        monkeypatch, endpoint_enabled=True, **serverless_flags
    )

    assert SECURE_GATEWAY_HEALTH_PATH not in _route_paths(interface)


@pytest.mark.parametrize(
    "probe_status_code, probe_payload_kwargs",
    [
        (200, {"status": "healthy", "gateway_status_code": 200, "latency_ms": 3.2}),
        (404, {"status": "not_configured"}),
        (
            502,
            {
                "status": "unhealthy",
                "reason": "gateway_error",
                "gateway_status_code": 503,
            },
        ),
        (503, {"status": "unhealthy", "reason": "connection_error"}),
        (504, {"status": "unhealthy", "reason": "timeout"}),
    ],
)
def test_secure_gateway_health_route_relays_probe_outcome(
    monkeypatch, probe_status_code, probe_payload_kwargs
) -> None:
    probe_mock = MagicMock(
        return_value=(
            probe_status_code,
            _secure_gateway_payload(**probe_payload_kwargs),
        )
    )
    monkeypatch.setattr(http_api, "probe_secure_gateway_health", probe_mock)
    interface = _build_interface_for_secure_gateway_health(
        monkeypatch, endpoint_enabled=True
    )

    with TestClient(interface.app) as client:
        response = client.get(SECURE_GATEWAY_HEALTH_PATH)

    assert response.status_code == probe_status_code
    body = response.json()
    assert body["status"] == probe_payload_kwargs["status"]
    assert body["reason"] == probe_payload_kwargs.get("reason")
    # every key is present so clients can rely on the shape; nothing that
    # identifies the gateway is part of it
    assert set(body.keys()) == {"status", "reason", "gateway_status_code", "latency_ms"}
    probe_mock.assert_called_once()


def test_secure_gateway_health_route_passes_configuration_to_probe(monkeypatch) -> None:
    from inference.core.utils import url_utils

    monkeypatch.setattr(url_utils, "SECURE_GATEWAY", "gateway.local:8080")
    monkeypatch.setattr(http_api, "SECURE_GATEWAY_HEALTH_CHECK_TIMEOUT", 7.5)
    monkeypatch.setattr(http_api, "ROBOFLOW_API_VERIFY_SSL", False)
    probe_mock = MagicMock(
        return_value=(200, _secure_gateway_payload(status="healthy"))
    )
    monkeypatch.setattr(http_api, "probe_secure_gateway_health", probe_mock)
    interface = _build_interface_for_secure_gateway_health(
        monkeypatch, endpoint_enabled=True
    )

    with TestClient(interface.app) as client:
        response = client.get(SECURE_GATEWAY_HEALTH_PATH)

    assert response.status_code == 200
    probe_mock.assert_called_once_with(
        gateway_base_url="https://gateway.local:8080",
        timeout=7.5,
        verify_ssl=False,
    )


def test_local_whitelist_middleware_skips_check_for_secure_gateway_health(
    monkeypatch,
) -> None:
    """The proxy probe is liveness-class: reachable without an api_key even
    when the local-deployment allowlist is enforcing auth (decision D2)."""
    monkeypatch.setattr(http_api, "SECURE_GATEWAY_HEALTH_ENDPOINT_ENABLED", True)
    monkeypatch.setattr(
        http_api,
        "probe_secure_gateway_health",
        MagicMock(return_value=(200, _secure_gateway_payload(status="healthy"))),
    )
    interface, _, workspace_lookup_mock = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch,
        dedicated_workspace_url=None,
        local_whitelist=["local-allowed-ws"],
    )

    with TestClient(interface.app) as client:
        response = client.get(SECURE_GATEWAY_HEALTH_PATH)

    assert response.status_code == 200
    workspace_lookup_mock.assert_not_awaited()


def test_secure_gateway_health_is_a_health_check_log_path() -> None:
    assert SECURE_GATEWAY_HEALTH_PATH in http_api.HEALTH_CHECK_LOG_PATHS


@pytest.mark.parametrize("path", ["/workflows/run", "/workspace/workflows/child"])
def test_workflow_http_routes_propagate_dispatch_depth(monkeypatch, path) -> None:
    interface, _ = _build_plain_interface(monkeypatch)
    specification = {"version": "1.0", "inputs": [], "steps": [], "outputs": []}
    monkeypatch.setattr(
        http_api, "get_workflow_specification", MagicMock(return_value=specification)
    )
    engine = MagicMock()
    engine.run.return_value = []
    execution_engine = MagicMock()
    execution_engine.init.return_value = engine
    monkeypatch.setattr(http_api, "ExecutionEngine", execution_engine)

    with TestClient(interface.app) as client:
        response = client.post(
            path,
            json={
                "inputs": {},
                "specification": specification,
                "inner_workflow_dispatch_depth": 2,
            },
        )

    assert response.status_code == 200
    parameters = execution_engine.init.call_args.kwargs["init_parameters"]
    assert parameters["workflows_core.inner_workflow_dispatch_depth"] == 2


@pytest.mark.parametrize("route", ["v0", "v1"])
@pytest.mark.parametrize("opt_in", [None, False, True])
def test_instance_segmentation_routes_forward_mask_resolution_opt_in(
    monkeypatch, route, opt_in
) -> None:
    interface, manager = _build_plain_interface(monkeypatch)
    manager.get_task_type.return_value = "instance-segmentation"
    parameters = {"mask_decode_mode": "tradeoff", "tradeoff_factor": 0.25}
    if opt_in is not None:
        parameters["allow_reduced_mask_resolution"] = opt_in

    with TestClient(interface.app) as client:
        if route == "v0":
            response = client.post(
                "/model/1",
                params={**parameters, "image": "https://example.com/image.jpg"},
            )
        else:
            response = client.post(
                "/infer/instance_segmentation",
                json={
                    **parameters,
                    "model_id": "model/1",
                    "image": {"type": "url", "value": "https://example.com/image.jpg"},
                },
            )

    assert response.status_code == 200, response.text
    request = manager.infer_from_request_sync.call_args.args[1]
    assert request.allow_reduced_mask_resolution is (opt_in is True)
    assert request.mask_decode_mode == "tradeoff"
    assert request.tradeoff_factor == 0.25


@pytest.mark.parametrize("failure_site", ["add_model", "pin_model"])
@pytest.mark.parametrize(
    "reason_template",
    [
        "API key {key} does not have access to model florence-2-base",
        'weights request failed: {{"Authorization": "Bearer {key}"}}',
    ],
)
def test_preload_errors_redact_credentials_from_logs_and_state(
    monkeypatch, failure_site, reason_template
) -> None:
    key = "sentinel-private-preload-key"
    monkeypatch.setattr(http_api, "InferenceInstrumentator", _DummyInstrumentator)
    monkeypatch.setattr(
        http_api.usage_collector, "async_push_usage_payloads", AsyncMock()
    )
    monkeypatch.setattr(http_api, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", None)
    monkeypatch.setattr(http_api, "GCP_SERVERLESS", False)
    monkeypatch.setattr(http_api, "PRELOAD_MODELS", ["florence-2-base"])
    monkeypatch.setattr(http_api, "PINNED_MODELS", ["florence-2-base"])
    monkeypatch.setattr(http_api, "PRELOAD_API_KEY", key)
    log = MagicMock()
    monkeypatch.setattr(http_api.logger, "error", log)
    states = []

    class ImmediateThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args
            states.append(args[0])

        def start(self):
            self.target(*self.args)

    monkeypatch.setattr(http_api, "Thread", ImmediateThread)
    manager = MagicMock()
    manager.pingback = None
    manager.num_errors = 0
    getattr(manager, failure_site).side_effect = RuntimeError(
        reason_template.format(key=key)
    )
    interface = http_api.HttpInterface(model_manager=manager)

    with TestClient(interface.app) as client:
        assert client.get("/readiness").status_code == 200

    assert log.call_count == 1
    assert key not in str(log.call_args_list)
    assert "[REDACTED]" in str(log.call_args_list)
    assert "florence-2-base" in str(log.call_args_list)
    assert states[0].initialization_errors == [
        ("florence-2-base", reason_template.format(key="[REDACTED]"))
    ]


def _caused_by_status(error: Exception, status: int) -> Exception:
    error.__cause__ = aiohttp.ClientResponseError(
        request_info=MagicMock(), history=(), status=status
    )
    return error


_KEY_CHECK_FAILURES = {
    "connect_error": RoboflowAPIConnectionError("Could not connect to Roboflow API."),
    "timeout": RoboflowAPITimeoutError("Timeout when attempting to connect."),
    "upstream_503": _caused_by_status(
        RoboflowAPIUnsuccessfulRequestError("response code: 503"), 503
    ),
    "upstream_429": _caused_by_status(RoboflowAPIRateLimitedError("Rate limit."), 429),
    "malformed_answer": MalformedRoboflowAPIResponseError("Could not decode JSON."),
}


@pytest.mark.parametrize(
    "error", _KEY_CHECK_FAILURES.values(), ids=_KEY_CHECK_FAILURES.keys()
)
def test_dedicated_middleware_answers_a_failed_key_check_as_a_route_does(
    monkeypatch, error
) -> None:
    interface, model_manager, workspace_lookup_mock = (
        _build_dedicated_deployment_interface(
            monkeypatch=monkeypatch, workspace_lookup_side_effect=error
        )
    )

    async def failing_route():
        raise error

    route_response = asyncio.run(with_route_exceptions_async(failing_route)())

    with TestClient(interface.app) as client:
        responses = [
            client.post(
                "/infer/object_detection",
                params={"api_key": "my-key"},
                json=_make_inference_request(),
            )
            for _ in range(2)
        ]

    for response in responses:
        assert response.status_code == route_response.status_code
        assert response.json() == json.loads(route_response.body)
        assert response.headers["Retry-After"] == "5"
    model_manager.infer_from_request_sync.assert_not_called()
    # Nothing is cached: the second request checks the key again.
    assert workspace_lookup_mock.await_count == 2


@pytest.mark.parametrize(
    "error",
    [RoboflowAPINotAuthorizedError("Unauthorized."), WorkspaceLoadError("Empty.")],
)
def test_dedicated_middleware_still_refuses_a_bad_key_with_401(
    monkeypatch, error
) -> None:
    interface, _, _ = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch, workspace_lookup_side_effect=error
    )

    with TestClient(interface.app) as client:
        response = client.get("/device/stats", params={"api_key": "my-key"})

    assert response.status_code == 401
    assert response.content == b'{"status":401,"message":"Unauthorized api_key"}'
    assert "Retry-After" not in response.headers


@pytest.mark.parametrize(
    "error",
    [
        PaymentRequiredError("402"),
        RoboflowAPIForbiddenError("403"),
        RoboflowAPINotNotFoundError("404"),
        RoboflowAPIUsagePausedError("423"),
    ],
)
def test_dedicated_middleware_leaves_other_key_refusals_unchanged(
    monkeypatch, error
) -> None:
    interface, model_manager, _ = _build_dedicated_deployment_interface(
        monkeypatch=monkeypatch, workspace_lookup_side_effect=error
    )

    with TestClient(interface.app) as client:
        with pytest.raises(type(error)):
            client.get("/device/stats", params={"api_key": "my-key"})

    model_manager.infer_from_request_sync.assert_not_called()


def test_failed_key_check_log_names_the_error_and_status_only(monkeypatch) -> None:
    import inference.core.interfaces.http.error_handlers as error_handlers

    log = MagicMock()
    monkeypatch.setattr(error_handlers.logger, "warning", log)
    error = _caused_by_status(
        RoboflowAPIUnsuccessfulRequestError("GET /?api_key=my-key: 503 upstream body"),
        503,
    )

    response = error_handlers.api_key_check_failed_response(error)

    assert response.status_code == 502
    assert log.call_count == 1
    assert log.call_args.args[1:] == ("RoboflowAPIUnsuccessfulRequestError", 503)
    assert "my-key" not in str(log.call_args_list)
    assert "upstream body" not in str(log.call_args_list)


@pytest.fixture
def direct_workflow_usage(monkeypatch):
    from inference.usage_tracking import collector

    monkeypatch.setattr(collector, "API_BASE_URL", "https://api.example")
    monkeypatch.setattr(collector, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "issuer")
    settings = http_api.usage_collector._settings
    monkeypatch.setattr(
        settings, "api_usage_endpoint_url", "https://api.example/usage/inference"
    )
    monkeypatch.setattr(
        settings, "api_plan_endpoint_url", "https://api.example/usage/plan"
    )


@pytest.fixture
def serverless_dispatch(monkeypatch, direct_workflow_usage):
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_SERVICE_SECRET", "dispatcher")
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "issuer")
    monkeypatch.setattr(roboflow_api, "API_BASE_URL", "https://api.example")
    interface, _, usage, lookup = _build_serverless_interface(monkeypatch, None)
    execution = MagicMock()
    execution.init.return_value.run.return_value = []
    monkeypatch.setattr(http_api, "ExecutionEngine", execution)
    with TestClient(interface.app) as client, aioresponses() as issuer:
        yield client, issuer, execution
    usage.assert_not_awaited()
    lookup.assert_not_awaited()


def _dispatch_request():
    return {
        "headers": {
            "X-Roboflow-Workflow-Dispatch": "dispatcher",
            "X-Roboflow-Workflow-Id": "a",
        },
        "json": {
            "api_key": "wfgr_example",
            "workflow_id": "a",
            "specification": {"version": "1.0", "inputs": [], "steps": []},
            "inputs": {},
        },
    }


def _dispatch_approval(**changes):
    return {
        "workspace": "ws-1",
        "workspaceId": "db-1",
        "underCap": True,
        "workflowGrant": {
            "workflowId": "a",
            "operation": "run",
            "expiresAt": int(time.time()) + 60,
            **changes,
        },
    }


@pytest.mark.parametrize("proof", [None, "  ", "invalid\nheader", " padded "])
def test_delegated_worker_needs_reporting_proof(
    monkeypatch, direct_workflow_usage, proof
):
    from inference.usage_tracking import collector

    assert http_api.usage_collector.can_report_workflow_usage()
    monkeypatch.setattr(collector, "ROBOFLOW_INTERNAL_SERVICE_SECRET", proof)
    assert not http_api.usage_collector.can_report_workflow_usage()


def test_serverless_dispatch_rechecks_each_workflow_execution(serverless_dispatch):
    client, issuer, execution = serverless_dispatch
    url = "https://api.example/serverless/usage-check?nocache=true"
    issuer.get(url, payload=_dispatch_approval())
    issuer.get(url, status=401)
    issuer.get(url, payload=_dispatch_approval(expiresAt=int(time.time())))
    issuer.get(url, status=402)
    issuer.get(url, payload=_dispatch_approval())
    results = [client.post("/workflows/run", **_dispatch_request()) for _ in range(5)]

    assert [r.status_code for r in results] == [200, 401, 401, 402, 200]
    assert results[0].headers[WORKSPACE_ID_HEADER] == "ws-1"
    assert execution.init.call_count == 2
    for call in execution.init.call_args_list:
        assert (
            call.kwargs["init_parameters"]["workflows_core.api_key"] == "wfgr_example"
        )
    calls = next(iter(issuer.requests.values()))
    assert len(calls) == 5
    for call in calls:
        assert call.kwargs["allow_redirects"] is False
        headers = call.kwargs["headers"]
        assert headers["Authorization"] == "Bearer wfgr_example"
        assert headers["X-Roboflow-Internal-Service-Secret"] == "issuer"
        assert headers["X-Roboflow-Workflow-Id"] == "a"
        assert headers["X-Roboflow-Workflow-Operation"] == "run"
        assert "dispatcher" not in headers.values()


@pytest.mark.parametrize(
    "field",
    [
        "proof",
        "wrong",
        "id",
        "query",
        "bearer",
        "billing",
        "route",
        "method",
        "empty_describe",
    ],
)
def test_serverless_dispatch_rejects_ambiguous_requests(
    serverless_dispatch, monkeypatch, field
):
    client, issuer, execution = serverless_dispatch
    request = _dispatch_request()
    path = "/workflows/run"
    if field == "proof":
        request["headers"].pop("X-Roboflow-Workflow-Dispatch")
    elif field == "wrong":
        request["headers"]["X-Roboflow-Workflow-Dispatch"] = "other"
    elif field == "id":
        request["json"]["workflow_id"] = "b"
    elif field == "query":
        request["params"] = {"api_key": "other"}
    elif field == "bearer":
        request["headers"]["Authorization"] = "Bearer other"
    elif field == "billing":
        request["params"] = {"countinference": "false", "service_secret": "dispatcher"}
    elif field == "route":
        path = "/infer/x"
    elif field == "empty_describe":
        path = "/workflows/blocks/describe"
        request["headers"] = {}
        request["json"] = {"api_key": "wfgr_example", "dynamic_blocks_definitions": []}
    response = client.request("GET" if field == "method" else "POST", path, **request)
    assert response.status_code == 401
    assert not issuer.requests
    execution.init.assert_not_called()


@pytest.mark.parametrize(
    "status,payload,expected",
    [
        (200, {"workspace": "ws-1", "workspaceId": "db-1", "underCap": True}, 401),
        (200, _dispatch_approval(operation="stream"), 401),
        (200, _dispatch_approval(workflowId="b"), 401),
        (200, {**_dispatch_approval(), "workspaceId": None}, 401),
        (200, {**_dispatch_approval(), "underCap": False}, 401),
        (200, [], 401),
        (302, {}, 503),
        (503, {}, 503),
    ],
)
def test_serverless_dispatch_requires_approval(
    serverless_dispatch, status, payload, expected
):
    client, issuer, execution = serverless_dispatch
    issuer.get(
        "https://api.example/serverless/usage-check?nocache=true",
        status=status,
        payload=payload,
    )
    response = client.post("/workflows/run", **_dispatch_request())
    assert response.status_code == expected
    execution.init.assert_not_called()


@pytest.mark.parametrize("invalid", ["gateway", "secret", "http", "tls", "usage"])
def test_serverless_dispatch_requires_direct_authenticated_issuer(
    serverless_dispatch, monkeypatch, invalid
):
    client, issuer, execution = serverless_dispatch
    if invalid == "usage":
        monkeypatch.setattr(
            http_api.usage_collector._settings,
            "api_usage_endpoint_url",
            "https://telemetry.example",
        )
    elif invalid == "http":
        monkeypatch.setattr(roboflow_api, "API_BASE_URL", "http://api.example.com")
    elif invalid == "tls":
        monkeypatch.setattr(roboflow_api, "ROBOFLOW_API_VERIFY_SSL", False)
    elif invalid == "gateway":
        monkeypatch.setattr(
            roboflow_api, "wrap_url", lambda _: "https://gateway.example"
        )
    else:
        monkeypatch.setattr(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", None)
    assert client.post("/workflows/run", **_dispatch_request()).status_code == 503
    assert not issuer.requests
    execution.init.assert_not_called()


def test_serverless_dispatch_does_not_upgrade_to_a_regular_key(serverless_dispatch):
    client, issuer, execution = serverless_dispatch
    request = _dispatch_request()
    request["headers"] = {"Authorization": "Bearer ordinary"}
    assert client.post("/workflows/run", **request).status_code == 401
    execution.init.assert_not_called()
    assert not issuer.requests


def test_serverless_dispatch_authorizes_metadata_before_skip(serverless_dispatch):
    client, issuer, execution = serverless_dispatch
    url = "https://api.example/serverless/usage-check?nocache=true"
    issuer.get(url, status=401)
    request = _dispatch_request()
    request["json"] = {"api_key": "wfgr_example", "dynamic_blocks_definitions": []}
    request["params"] = {"countinference": "false", "service_secret": "dispatcher"}
    assert client.post("/workflows/blocks/describe", **request).status_code == 401
    calls = next(iter(issuer.requests.values()))
    assert calls[0].kwargs["headers"]["X-Roboflow-Workflow-Operation"] == "describe"
    execution.init.assert_not_called()


@pytest.mark.parametrize(
    "media_type",
    [
        "application/json",
        "Application/JSON",
        "application/vnd.test+json; charset=utf-8",
        None,
    ],
)
def test_serverless_dispatch_inspects_every_json_credential(
    serverless_dispatch, media_type
):
    client, issuer, execution = serverless_dispatch
    response = client.post(
        "/workflows/run?api_key=ordinary",
        content=json.dumps(_dispatch_request()["json"]),
        headers={"Content-Type": media_type} if media_type else {},
    )
    assert response.status_code == 401
    assert not issuer.requests
    execution.init.assert_not_called()


def test_serverless_dispatch_invalid_issuer_json(serverless_dispatch):
    client, issuer, execution = serverless_dispatch
    issuer.get(
        "https://api.example/serverless/usage-check?nocache=true", body="invalid"
    )
    assert client.post("/workflows/run", **_dispatch_request()).status_code == 503
    execution.init.assert_not_called()


@pytest.mark.parametrize("expires_during_startup", [False, True])
def test_delegated_stream_passes_issuer_deadline_to_worker(
    serverless_dispatch, monkeypatch, expires_during_startup
):
    client, issuer, _ = serverless_dispatch
    probe = MagicMock(return_value=False)
    monkeypatch.setattr(http_api.usage_collector, "can_report_workflow_usage", probe)
    expiry = int(time.time()) + 60

    async def start_worker(*, webrtc_request):
        if expires_during_startup:
            monkeypatch.setattr(
                http_api, "time", MagicMock(wraps=time, time=lambda: expiry)
            )

        return http_api.WebRTCWorkerResult(answer={"type": "answer", "sdp": "answer"})

    worker = AsyncMock(side_effect=start_worker)
    monkeypatch.setattr(http_api, "start_worker", worker)
    issuer.get(
        "https://api.example/serverless/usage-check?nocache=true",
        payload=_dispatch_approval(operation="stream", expiresAt=expiry),
    )
    request = _dispatch_request()
    request["json"] = {
        "api_key": "wfgr_example",
        "workflow_configuration": {
            "type": "WorkflowConfiguration",
            "workflow_specification": {"steps": []},
        },
        "webrtc_offer": {"type": "offer", "sdp": "offer"},
        "processing_session_started": "2099-01-01T00:00:00",
        "processing_timeout": 7200,
        "_workflow_grant_expires_at": expiry + 3600,
    }

    response = client.post("/initialise_webrtc_worker", **request)

    if expires_during_startup:
        assert response.status_code == 401
        assert "sdp" not in response.json()
    else:
        assert response.status_code == 200
        assert response.json()["sdp"] == "answer"
    probe.assert_not_called()
    payload = worker.await_args.kwargs["webrtc_request"]
    assert payload._workflow_grant_expires_at == expiry
    assert payload.processing_timeout == 3600
    assert payload.processing_session_started is None


def test_serverless_dispatch_modal_quota_requires_session_callbacks(monkeypatch):
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_SERVICE_SECRET", "dispatcher")
    monkeypatch.setattr(http_api, "WEBRTC_WORKER_ENABLED", False)
    monkeypatch.setattr(http_api, "WEBRTC_WORKSPACE_STREAM_QUOTA_ENABLED", True)
    monkeypatch.setattr(http_api, "WEBRTC_MODAL_TOKEN_ID", "test-id")
    monkeypatch.setattr(http_api, "WEBRTC_MODAL_TOKEN_SECRET", "test-secret")
    accepted = ServerlessUsageCheckResponse(
        status_code=200, workspace_id="ws", under_cap=True
    )
    check = AsyncMock(return_value=accepted)
    monkeypatch.setattr(http_api, "get_workflow_dispatch_authorization", check)
    interface, _, usage, _ = _build_serverless_interface(monkeypatch, accepted)
    path = "/initialise_webrtc_worker"
    calls = []

    @interface.app.post(path)
    def run():
        calls.append(True)
        return {"status": "ok"}

    # Exercise admission ahead of the application's catch-all static mount.
    routes = interface.app.router.routes
    routes.insert(0, routes.pop())

    dispatch = _dispatch_request()
    dispatch["json"] = {
        "api_key": "wfgr_example",
        "workflow_configuration": {"workflow_specification": {"steps": []}},
    }
    with TestClient(interface.app) as client:
        assert client.post(path, **dispatch).status_code == 503
        check.assert_not_awaited()
        assert not calls
        assert client.post(path, json={"api_key": "ordinary"}).status_code == 200
        usage.assert_awaited_once_with(api_key="ordinary")
        monkeypatch.setattr(http_api, "WEBRTC_WORKSPACE_STREAM_QUOTA_ENABLED", False)
        assert client.post(path, **dispatch).status_code == 200
        # A CPU worker without Modal credentials has no Modal session callbacks.
        monkeypatch.setattr(http_api, "WEBRTC_WORKSPACE_STREAM_QUOTA_ENABLED", True)
        monkeypatch.setattr(http_api, "WEBRTC_MODAL_TOKEN_ID", None)
        monkeypatch.setattr(http_api, "WEBRTC_MODAL_TOKEN_SECRET", None)
        assert client.post(path, **dispatch).status_code == 200
    assert len(calls) == 3
    assert check.await_count == 2


def test_serverless_raw_image_does_not_decode_sdk_bytes(monkeypatch):
    accepted = ServerlessUsageCheckResponse(
        status_code=200, workspace_id="ws", under_cap=True
    )
    interface, _, usage, _ = _build_serverless_interface(monkeypatch, accepted)

    async def reject_json(*args, **kwargs):
        pytest.fail("The SDK image body must remain raw")

    monkeypatch.setattr(http_api.Request, "json", reject_json)
    with TestClient(interface.app) as client:
        for _ in range(2):
            response = client.post(
                "/dataset/1?api_key=ordinary",
                headers={"Content-Type": "application/json"},
                content=b"aW1hZ2U=",
            )
            assert response.status_code != 401
    assert usage.await_count == 1


def test_serverless_dispatch_with_redis_does_not_use_the_local_sender(
    serverless_dispatch, monkeypatch
):
    from inference.usage_tracking.redis_queue import RedisQueue

    client, issuer, execution = serverless_dispatch
    from inference.core.cache.redis import RedisCache

    backend = MagicMock(spec=RedisCache)
    backend.client = MagicMock()
    backend.client.ping.return_value = True
    monkeypatch.setattr(
        http_api.usage_collector, "_queue", RedisQueue(redis_cache=backend)
    )
    monkeypatch.setattr(
        http_api.usage_collector._settings,
        "api_usage_endpoint_url",
        "https://telemetry.example",
    )
    issuer.get(
        "https://api.example/serverless/usage-check?nocache=true",
        payload=_dispatch_approval(),
    )
    assert client.post("/workflows/run", **_dispatch_request()).status_code == 200
    execution.init.assert_called_once()

    backend.client.ping.side_effect = ConnectionError()
    assert client.post("/workflows/run", **_dispatch_request()).status_code == 503
    execution.init.assert_called_once()
    assert len(next(iter(issuer.requests.values()))) == 1


def test_serverless_dispatch_rejects_redis_after_startup_fallback(
    serverless_dispatch, monkeypatch
):
    from inference.core.cache.memory import MemoryCache
    from inference.usage_tracking.redis_queue import RedisQueue

    client, issuer, execution = serverless_dispatch
    monkeypatch.setattr(
        "inference.usage_tracking.redis_queue.cache", MagicMock(spec=MemoryCache)
    )
    monkeypatch.setattr(http_api.usage_collector, "_queue", RedisQueue())
    assert client.post("/workflows/run", **_dispatch_request()).status_code == 503
    execution.init.assert_not_called()
    assert not issuer.requests


def test_serverless_dispatch_does_not_require_optional_plan_metadata(
    serverless_dispatch, monkeypatch
):
    client, issuer, execution = serverless_dispatch
    monkeypatch.setattr(
        http_api.usage_collector._settings,
        "api_plan_endpoint_url",
        "https://telemetry.example",
    )
    issuer.get(
        "https://api.example/serverless/usage-check?nocache=true",
        payload=_dispatch_approval(),
    )
    assert client.post("/workflows/run", **_dispatch_request()).status_code == 200
    execution.init.assert_called_once()


def test_serverless_dispatch_termination_requires_issuer_but_not_usage_queue(
    monkeypatch,
):
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_SERVICE_SECRET", "dispatcher")
    monkeypatch.setattr(roboflow_api, "ROBOFLOW_INTERNAL_SERVICE_SECRET", "issuer")
    monkeypatch.setattr(roboflow_api, "API_BASE_URL", "https://api.example")
    monkeypatch.setattr(http_api, "ENABLE_STREAM_API", True)
    probe = MagicMock(return_value=False)
    monkeypatch.setattr(http_api.usage_collector, "can_report_workflow_usage", probe)
    interface, _, _, _ = _build_serverless_interface(monkeypatch, None)
    terminate = AsyncMock(return_value={"status": "success", "context": {}})
    monkeypatch.setattr(
        interface.stream_manager_client, "terminate_pipeline", terminate
    )
    path = "/inference_pipelines/pipe-1/terminate"
    headers = {**_dispatch_request()["headers"], "Authorization": "Bearer wfgr_example"}
    with TestClient(interface.app) as client, aioresponses() as issuer:
        url = "https://api.example/serverless/usage-check?nocache=true"
        issuer.get(url, payload=_dispatch_approval(operation="terminate"))
        issuer.get(url, payload=_dispatch_approval(operation="run"))
        assert client.post(path, headers=headers).status_code == 200
        assert client.post(path, headers=headers).status_code == 401
        assert len(next(iter(issuer.requests.values()))) == 2
    terminate.assert_awaited_once_with(pipeline_id="pipe-1")
    probe.assert_not_called()


def test_serverless_dispatch_worker_usage_refusal_is_sanitized(
    serverless_dispatch, monkeypatch
):
    client, issuer, _ = serverless_dispatch
    answer = http_api.WebRTCWorkerResult(
        exception_type="WorkflowUsageReportingUnavailable",
        error_message="private marker",
    )
    monkeypatch.setattr(http_api, "start_worker", AsyncMock(return_value=answer))
    issuer.get(
        "https://api.example/serverless/usage-check?nocache=true",
        payload=_dispatch_approval(operation="stream"),
    )
    request = _dispatch_request()
    request["json"] = {
        "api_key": "wfgr_example",
        "workflow_configuration": {
            "type": "WorkflowConfiguration",
            "workflow_specification": {"steps": []},
        },
        "webrtc_offer": {"type": "offer", "sdp": "offer"},
    }
    response = client.post("/initialise_webrtc_worker", **request)
    assert response.status_code == 503
    assert (
        "Workflow usage reporting unavailable" in response.text
        and "private marker" not in response.text
    )
