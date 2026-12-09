import base64
import io
import json
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pytest
import requests
from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from PIL import Image

from inference_server import configuration
from inference_server.framework import model_stat
from inference_server.legacy import router as legacy_router
from inference_server.legacy.errors import SERVICE_MISCONFIGURATION_MESSAGE
from inference_server.workflows import router as workflows_router
from tests.unit_tests.legacy.conftest import FakeGateway

SECRET = "S"
CREDITS_HEADER = "x-enforce-credits-verification"
CREDITS_ENFORCED = {CREDITS_HEADER: "true"}
OBJECT_DETECTION = ("object-detection", "infer", "yolov8", "yolov8-n")
FALSY_SPELLINGS = ["f", "n", "false", "0", "off", "no"]
TRUTHY_SPELLINGS = ["t", "y", "true", "1"]
MODEL_CALLS = ("infer", "load", "ensure_loaded")
PASSTHROUGH_WF = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowParameter", "name": "x"}],
    "steps": [],
    "outputs": [{"type": "JsonField", "name": "y", "selector": "$inputs.x"}],
}

LEGACY_TYPED_ROUTES = {
    ("POST", "/model/add"),
    ("POST", "/infer/object_detection"),
    ("POST", "/infer/instance_segmentation"),
    ("POST", "/infer/semantic_segmentation"),
    ("POST", "/infer/classification"),
    ("POST", "/infer/keypoints_detection"),
    ("POST", "/infer/embeddings"),
    ("POST", "/infer/lmm"),
    ("POST", "/infer/lmm/{model_id:path}"),
    ("POST", "/{workspace_name}/workflows/{workflow_id}"),
    ("POST", "/infer/workflows/{workspace_name}/{workflow_id}"),
    ("POST", "/workflows/run"),
    ("POST", "/infer/workflows"),
    ("GET", "/{dataset_id}/{version_id}"),
    ("POST", "/{dataset_id}/{version_id}"),
    ("GET", "/start/{dataset_id}/{version_id}"),
    ("POST", "/clip/embed_image"),
    ("POST", "/clip/embed_text"),
    ("POST", "/clip/compare"),
    ("POST", "/perception_encoder/embed_image"),
    ("POST", "/perception_encoder/embed_text"),
    ("POST", "/perception_encoder/compare"),
    ("POST", "/grounding_dino/infer"),
    ("POST", "/yolo_world/infer"),
    ("POST", "/doctr/ocr"),
    ("POST", "/easy_ocr/ocr"),
    ("POST", "/sam/embed_image"),
    ("POST", "/sam/segment_image"),
    ("POST", "/sam2/embed_image"),
    ("POST", "/sam2/segment_image"),
    ("POST", "/sam3/embed_image"),
    ("POST", "/sam3/concept_segment"),
    ("POST", "/sam3/visual_segment"),
    ("POST", "/sam3_3d/infer"),
    ("POST", "/owlv2/infer"),
    ("POST", "/infer/depth-estimation"),
    ("POST", "/infer/depth-estimation/{model_id:path}"),
    ("POST", "/infer/action_recognition"),
    ("POST", "/ocr/trocr"),
    ("POST", "/ocr/pp-ocr"),
    ("POST", "/infer/oriented_object_detection"),
}
UNSERVED_TYPED_ROUTES = {("POST", "/infer/oriented_object_detection")}
SERVED_TYPED_ROUTES = LEGACY_TYPED_ROUTES - UNSERVED_TYPED_ROUTES
SCHEMA_HIDDEN_ROUTES = {
    ("GET", "/{dataset_id}/{version_id}"),
    ("POST", "/{dataset_id}/{version_id}"),
    ("GET", "/start/{dataset_id}/{version_id}"),
}
ALREADY_TYPED_ROUTES = SCHEMA_HIDDEN_ROUTES | {
    ("POST", "/infer/classification"),
    ("POST", "/infer/embeddings"),
    ("POST", "/infer/action_recognition"),
    ("POST", "/infer/lmm"),
    ("POST", "/infer/lmm/{model_id:path}"),
    ("POST", "/infer/depth-estimation"),
    ("POST", "/infer/depth-estimation/{model_id:path}"),
}
BILLING_PARAMETERS = {"countinference", "service_secret"}


def _jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buffer, format="JPEG")

    return buffer.getvalue()


IMAGE = {"type": "base64", "value": base64.b64encode(_jpeg()).decode()}
ROUTES = {
    "object_detection": (
        "POST",
        "/infer/object_detection",
        {"model_id": "ds/1", "api_key": "k", "image": IMAGE},
    ),
    "clip_embed_text": ("POST", "/clip/embed_text", {"text": "hello", "api_key": "k"}),
    "model_add": ("POST", "/model/add", {"model_id": "ds/1", "api_key": "k"}),
    "workflow_run": (
        "POST",
        "/workflows/run",
        {"specification": PASSTHROUGH_WF, "inputs": {"x": 3}, "api_key": "k"},
    ),
    "catch_all": ("POST", "/ds/1?api_key=k", None),
    "start": ("GET", "/start/ds/1?api_key=k", None),
}
JSON_BODY_ROUTES = ["object_detection", "clip_embed_text", "model_add", "workflow_run"]
USAGE_ROUTES = {"object_detection", "clip_embed_text", "workflow_run", "catch_all"}
STAT_ROUTES = {"object_detection", "model_add", "catch_all", "start"}


@pytest.fixture(autouse=True)
def billing_settings(monkeypatch):
    monkeypatch.setattr(configuration, "ROBOFLOW_SERVICE_SECRET", SECRET)
    monkeypatch.setattr(configuration, "ENFORCE_CREDITS_VERIFICATION", True)


@pytest.fixture
def stat_headers(fake_stat, monkeypatch):
    fake_stat["ds/1"] = OBJECT_DETECTION
    describe = model_stat.get_one_page_of_model_metadata
    headers = []

    def _metadata(model_id, api_key=None, extra_headers=None, **kwargs):
        headers.append(extra_headers)
        return describe(model_id, api_key=api_key, **kwargs)

    monkeypatch.setattr(model_stat, "get_one_page_of_model_metadata", _metadata)

    return headers


@pytest.fixture
def gateway():
    detections = SimpleNamespace(
        xyxy=np.array([[1, 1, 3, 5]], dtype=float),
        confidence=np.array([0.9]),
        class_id=np.array([0]),
    )

    return FakeGateway(
        predictions={
            ("ds/1", "infer"): detections,
            ("clip/ViT-B-16", "embed_text"): lambda image, params: np.array(
                [[1.0, 0.0]] * len(params["texts"])
            ),
        },
        model_info={
            "ds/1": {"class_names": ["cat"], "actions": {"infer": {}}},
            "clip/ViT-B-16": {"actions": {"embed_text": {}}},
        },
    )


@pytest.fixture
def client(usage_client, stat_headers, gateway):
    return usage_client(gateway)


def _call(client, route: str, query: str = "", extra_body: Optional[dict] = None):
    method, path, body = ROUTES[route]
    url = f"{path}{'&' if '?' in path else '?'}{query}" if query else path
    if route == "catch_all":
        return client.post(
            url,
            content=base64.b64encode(_jpeg()),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
    if method == "GET":
        return client.get(url)

    return client.post(url, json={**body, **(extra_body or {})})


def _assert_billing(usage_collector, stat_headers, route: str, *, billable: bool):
    if route in USAGE_ROUTES:
        request_rows = [
            row for row in usage_collector.rows if row["category"] == "request"
        ]
        assert len(request_rows) == 1
        assert {row["billable"] for row in usage_collector.rows} == {billable}
    if route in STAT_ROUTES:
        expected = CREDITS_ENFORCED if billable else None
        assert stat_headers
        assert stat_headers == [expected] * len(stat_headers)


def _assert_rejected_before_any_work(
    response, usage_collector, stat_headers, gateway, value: str
):
    assert response.status_code == 422, response.text
    assert response.json() == {
        "detail": [
            {
                "type": "bool_parsing",
                "loc": ["query", "countinference"],
                "msg": "Input should be a valid boolean, unable to interpret input",
                "input": value,
            }
        ]
    }
    assert usage_collector.rows == []
    assert stat_headers == []
    assert not [call for call in gateway.calls if call[0] in MODEL_CALLS]


@pytest.mark.parametrize("spelling", FALSY_SPELLINGS)
@pytest.mark.parametrize("route", list(ROUTES))
def test_falsy_countinference_with_the_valid_secret_is_not_billed(
    client, usage_collector, stat_headers, route, spelling
):
    response = _call(
        client, route, f"countinference={spelling}&service_secret={SECRET}"
    )

    assert response.status_code == 200, response.text
    _assert_billing(usage_collector, stat_headers, route, billable=False)


@pytest.mark.parametrize(
    "secret_query", ["&service_secret=wrong", ""], ids=["wrong_secret", "no_secret"]
)
@pytest.mark.parametrize("spelling", FALSY_SPELLINGS)
@pytest.mark.parametrize("route", list(ROUTES))
def test_falsy_countinference_without_the_valid_secret_is_billed(
    client, usage_collector, stat_headers, route, spelling, secret_query
):
    response = _call(client, route, f"countinference={spelling}{secret_query}")

    if route == "catch_all":
        assert response.status_code == 500
        assert response.json() == {"message": SERVICE_MISCONFIGURATION_MESSAGE}
        assert stat_headers == []
        assert {row["billable"] for row in usage_collector.rows} == {True}
        return

    assert response.status_code == 200, response.text
    _assert_billing(usage_collector, stat_headers, route, billable=True)


@pytest.mark.parametrize("spelling", TRUTHY_SPELLINGS)
@pytest.mark.parametrize("route", list(ROUTES))
def test_truthy_countinference_with_the_valid_secret_is_billed(
    client, usage_collector, stat_headers, route, spelling
):
    response = _call(
        client, route, f"countinference={spelling}&service_secret={SECRET}"
    )

    assert response.status_code == 200, response.text
    _assert_billing(usage_collector, stat_headers, route, billable=True)


@pytest.mark.parametrize("value", ["garbage", "", " false"])
@pytest.mark.parametrize("route", list(ROUTES))
def test_unparsable_countinference_is_rejected_before_any_work(
    client, usage_collector, stat_headers, gateway, route, value
):
    response = _call(client, route, f"countinference={value}&service_secret={SECRET}")

    _assert_rejected_before_any_work(
        response, usage_collector, stat_headers, gateway, value
    )


@pytest.mark.parametrize(
    "values,billable",
    [(("garbage", "f"), False), (("f", "t"), True)],
    ids=["last_falsy_wins", "last_truthy_wins"],
)
@pytest.mark.parametrize("route", list(ROUTES))
def test_repeated_countinference_is_decided_by_its_last_value(
    client, usage_collector, stat_headers, route, values, billable
):
    query = "&".join(f"countinference={value}" for value in values)

    response = _call(client, route, f"{query}&service_secret={SECRET}")

    assert response.status_code == 200, response.text
    _assert_billing(usage_collector, stat_headers, route, billable=billable)


@pytest.mark.parametrize("route", JSON_BODY_ROUTES)
def test_body_billing_intent_is_ignored_off_serverless(
    client, usage_collector, stat_headers, route
):
    response = _call(
        client,
        route,
        extra_body={"countinference": False, "service_secret": SECRET},
    )

    assert response.status_code == 200, response.text
    _assert_billing(usage_collector, stat_headers, route, billable=True)


def test_v2_route_keeps_reading_the_billing_intent_from_the_body(
    client, stat_headers, monkeypatch
):
    async def _valid_key(*args, **kwargs):
        return True, "ws"

    monkeypatch.setattr("inference_server.app.validate_api_key", _valid_key)

    client.post(
        "/v2/models/infer?model_id=ds/1",
        headers={"Authorization": "Bearer k"},
        json={
            "model_id": "ds/1",
            "images": [],
            "countinference": False,
            "service_secret": SECRET,
        },
    )

    assert stat_headers == [None]


DEPLOYMENTS = pytest.mark.parametrize(
    "serverless", [False, True], ids=["off_serverless", "serverless"]
)
CREDITS_INTENT_CASES = pytest.mark.parametrize(
    "query,body,enforced",
    [
        ("", {"countinference": False, "service_secret": SECRET}, True),
        (f"countinference=false&service_secret={SECRET}", {}, False),
        (f"countinference=f&service_secret={SECRET}", {}, False),
        (
            f"countinference=false&service_secret={SECRET}",
            {"countinference": True},
            False,
        ),
    ],
    ids=["body_only", "query_false", "query_f", "body_billable_query_opts_out"],
)


@DEPLOYMENTS
@CREDITS_INTENT_CASES
def test_legacy_route_credits_header_follows_the_typed_query_on_every_deployment(
    client, stat_headers, monkeypatch, serverless, query, body, enforced
):
    monkeypatch.setattr(configuration, "GCP_SERVERLESS", serverless)

    response = client.post(
        f"/infer/object_detection?{query}",
        json={**ROUTES["object_detection"][2], **body},
    )

    assert response.status_code == 200, response.text
    assert stat_headers == [CREDITS_ENFORCED if enforced else None]


@DEPLOYMENTS
def test_legacy_route_opt_out_with_a_wrong_secret_keeps_the_credits_header(
    client, stat_headers, monkeypatch, serverless
):
    monkeypatch.setattr(configuration, "GCP_SERVERLESS", serverless)

    response = client.post(
        "/infer/object_detection?countinference=false&service_secret=wrong",
        json=ROUTES["object_detection"][2],
    )

    assert response.status_code == 200, response.text
    assert stat_headers == [CREDITS_ENFORCED]


@pytest.fixture
def image_url_fetch(monkeypatch):
    async def _fetch(urls, destination_policy=None):
        return [_jpeg() for _ in urls], None

    monkeypatch.setattr("inference_server.legacy.common.fetch_images_from_urls", _fetch)


@DEPLOYMENTS
@CREDITS_INTENT_CASES
def test_catch_all_credits_header_follows_the_typed_query_on_every_deployment(
    client,
    usage_collector,
    stat_headers,
    image_url_fetch,
    monkeypatch,
    serverless,
    query,
    body,
    enforced,
):
    monkeypatch.setattr(configuration, "GCP_SERVERLESS", serverless)

    response = client.post(
        f"/ds/1?api_key=k&image=https://images.example.com/cat.jpg&{query}", json=body
    )

    assert response.status_code == 200, response.text
    _assert_billing(usage_collector, stat_headers, "catch_all", billable=enforced)


@DEPLOYMENTS
def test_catch_all_refuses_an_opt_out_with_a_wrong_secret_before_any_lookup(
    client, usage_collector, stat_headers, image_url_fetch, monkeypatch, serverless
):
    monkeypatch.setattr(configuration, "GCP_SERVERLESS", serverless)

    response = client.post(
        "/ds/1?api_key=k&image=https://images.example.com/cat.jpg"
        "&countinference=false&service_secret=wrong",
        json={"service_secret": SECRET},
    )

    assert response.status_code == 500
    assert response.json() == {"message": SERVICE_MISCONFIGURATION_MESSAGE}
    assert stat_headers == []


DETECTION_WF = {
    "version": "1.0",
    "inputs": [{"type": "WorkflowImage", "name": "image"}],
    "steps": [
        {
            "type": "roboflow_core/roboflow_object_detection_model@v2",
            "name": "det",
            "image": "$inputs.image",
            "model_id": "ds/1",
        }
    ],
    "outputs": [
        {"type": "JsonField", "name": "det", "selector": "$steps.det.predictions"}
    ],
}
WORKFLOW_RUN_PATHS = ["/workflows/run", "/ws/workflows/wf"]


@pytest.fixture
def registry_requests(fake_stat, monkeypatch):
    from inference_models.weights_providers import roboflow as roboflow_provider

    requests_seen = []

    def _get(url, headers=None, timeout=None):
        requests_seen.append(dict(headers or {}))
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(
            {
                "modelMetadata": {
                    "type": "external-model-metadata-v1",
                    "modelId": "ds/1",
                    "modelArchitecture": "yolov8",
                    "modelVariant": "yolov8-n",
                    "taskType": "object-detection",
                    "modelPackages": [],
                }
            }
        ).encode()

        return response

    monkeypatch.setattr(
        model_stat,
        "get_one_page_of_model_metadata",
        roboflow_provider.get_one_page_of_model_metadata,
    )
    monkeypatch.setattr(roboflow_provider.requests, "get", _get)
    monkeypatch.setattr(
        "inference_server.workflows.host.get_workflow_specification",
        lambda **kwargs: DETECTION_WF,
    )

    return requests_seen


@pytest.mark.parametrize("path", WORKFLOW_RUN_PATHS)
@pytest.mark.parametrize(
    "query,billable",
    [(f"?countinference=false&service_secret={SECRET}", False), ("", True)],
    ids=["opted_out", "plain"],
)
def test_workflow_step_model_lookup_always_enforces_credits(
    usage_client, usage_collector, gateway, registry_requests, path, query, billable
):
    client = usage_client(gateway)
    body = {"inputs": {"image": IMAGE}, "api_key": "k"}
    if path == "/workflows/run":
        body["specification"] = DETECTION_WF

    response = client.post(f"{path}{query}", json=body)

    assert response.status_code == 200, response.text
    assert registry_requests
    assert all(headers.get(CREDITS_HEADER) == "true" for headers in registry_requests)
    request_rows = [row for row in usage_collector.rows if row["category"] == "request"]
    assert [row["billable"] for row in request_rows] == [billable]


def _routes():
    for module in (legacy_router, workflows_router):
        for value in vars(module).values():
            if not isinstance(value, APIRouter):
                continue
            for route in value.routes:
                if isinstance(route, APIRoute):
                    yield route


def test_billing_parameters_are_declared_exactly_on_the_legacy_typed_routes():
    declared = {}
    for route in _routes():
        query = {param.name: param.field_info for param in route.dependant.query_params}
        for method in route.methods:
            declared[(method, route.path)] = {
                name: query[name].annotation for name in BILLING_PARAMETERS & set(query)
            }
    expected = {
        key: (
            {"countinference": Optional[bool], "service_secret": Optional[str]}
            if key in SERVED_TYPED_ROUTES
            else {}
        )
        for key in declared
    }

    assert declared == expected
    assert len(LEGACY_TYPED_ROUTES) == 41
    assert SERVED_TYPED_ROUTES <= set(declared)
    assert UNSERVED_TYPED_ROUTES.isdisjoint(declared)


def test_newly_typed_routes_default_to_none_as_on_the_legacy_server():
    defaults = {
        (method, route.path): {
            param.name: param.field_info.default
            for param in route.dependant.query_params
            if param.name in BILLING_PARAMETERS
        }
        for route in _routes()
        for method in route.methods
        if (method, route.path) in SERVED_TYPED_ROUTES - ALREADY_TYPED_ROUTES
    }

    assert defaults == {
        key: {"countinference": None, "service_secret": None}
        for key in SERVED_TYPED_ROUTES - ALREADY_TYPED_ROUTES
    }


def test_billing_parameters_are_in_the_openapi_schema_of_the_legacy_typed_routes():
    app = FastAPI()
    routers = {
        id(value): value
        for module in (legacy_router, workflows_router)
        for value in vars(module).values()
        if isinstance(value, APIRouter)
    }
    for router in routers.values():
        app.include_router(router)
    schema = app.openapi()

    visible = {}
    for route in _routes():
        for method in route.methods:
            operation = schema["paths"][route.path_format][method.lower()]
            names = {
                parameter["name"]
                for parameter in operation.get("parameters", [])
                if parameter["in"] == "query"
            }
            visible[(method, route.path)] = BILLING_PARAMETERS & names
    expected = {
        key: (
            BILLING_PARAMETERS
            if key in SERVED_TYPED_ROUTES - SCHEMA_HIDDEN_ROUTES
            else set()
        )
        for key in visible
    }

    assert visible == expected
