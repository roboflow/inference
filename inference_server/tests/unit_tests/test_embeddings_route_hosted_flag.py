import importlib

import pytest
from fastapi.testclient import TestClient

from tests.unit_tests.legacy.conftest import route_paths

HIDDEN_ON_HOSTED = (
    "/infer/object_detection",
    "/infer/instance_segmentation",
    "/infer/semantic_segmentation",
    "/infer/classification",
    "/infer/keypoints_detection",
)
EMBEDDINGS_PATH = "/infer/embeddings"
OBB_PATH = "/infer/oriented_object_detection"


@pytest.fixture
def reloaded_app(monkeypatch):
    import inference_server.app as app_mod
    from inference_server import configuration

    monkeypatch.setattr(
        "inference_model_manager.watchdogs.start_enabled_watchdogs", lambda: []
    )
    monkeypatch.delenv("INFERENCE_PRELOAD_MODELS", raising=False)

    def _reload(**overrides):
        for name, value in overrides.items():
            monkeypatch.setattr(configuration, name, value)
        return importlib.reload(app_mod)

    yield _reload
    monkeypatch.undo()
    importlib.reload(app_mod)


def _walk(routes):
    for route in routes:
        inner = getattr(route, "original_router", None)
        if inner is not None:
            yield from _walk(inner.routes)
        else:
            yield route


def _post_endpoint_name(app, path: str):
    for route in _walk(app.routes):
        regex = getattr(route, "path_regex", None)
        methods = getattr(route, "methods", None) or set()
        if regex is not None and "POST" in methods and regex.match(path):
            return route.endpoint.__name__
    return None


def _openapi_paths(app) -> set:
    return set(TestClient(app).get("/openapi.json").json()["paths"])


@pytest.mark.parametrize("lambda_flag", [False, True])
@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("gcp_flag", [False, True])
def test_embeddings_route_truth_table(reloaded_app, gcp_flag, flag, lambda_flag):
    module = reloaded_app(
        LAMBDA=lambda_flag,
        GCP_SERVERLESS=gcp_flag,
        SERVERLESS_IMAGE_EMBEDDINGS_ENDPOINT_ENABLED=flag,
    )

    served = not lambda_flag and (not gcp_flag or flag)
    expected_handler = "infer_embeddings" if served else "legacy_infer_from_request"
    assert _post_endpoint_name(module.app, EMBEDDINGS_PATH) == expected_handler
    assert (EMBEDDINGS_PATH in route_paths(module.app)) is served
    assert (EMBEDDINGS_PATH in _openapi_paths(module.app)) is served


@pytest.mark.parametrize("lambda_flag", [False, True])
@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("gcp_flag", [False, True])
def test_oriented_detection_route_truth_table(
    reloaded_app, gcp_flag, flag, lambda_flag
):
    module = reloaded_app(
        LAMBDA=lambda_flag,
        GCP_SERVERLESS=gcp_flag,
        SERVERLESS_OBB_ENDPOINT_ENABLED=flag,
        SERVERLESS_IMAGE_EMBEDDINGS_ENDPOINT_ENABLED=not flag,
    )

    served = not lambda_flag and (not gcp_flag or flag)
    expected_handler = (
        "infer_oriented_objects" if served else "legacy_infer_from_request"
    )
    assert _post_endpoint_name(module.app, OBB_PATH) == expected_handler
    assert (OBB_PATH in route_paths(module.app)) is served
    assert (OBB_PATH in _openapi_paths(module.app)) is served
    if gcp_flag and not lambda_flag:
        assert (EMBEDDINGS_PATH in route_paths(module.app)) is not flag


def test_serverless_oriented_detection_requires_credentials(reloaded_app):
    module = reloaded_app(
        GCP_SERVERLESS=True,
        LAMBDA=False,
        SERVERLESS_OBB_ENDPOINT_ENABLED=True,
    )

    response = TestClient(module.app).post(
        OBB_PATH,
        json={"model_id": "ds/1", "image": {"type": "base64", "value": "unused"}},
    )

    assert response.status_code == 401


@pytest.mark.parametrize("path", HIDDEN_ON_HOSTED)
def test_other_infer_routes_stay_hidden_on_gcp_serverless_with_flag(reloaded_app, path):
    module = reloaded_app(
        GCP_SERVERLESS=True,
        SERVERLESS_IMAGE_EMBEDDINGS_ENDPOINT_ENABLED=True,
        SERVERLESS_OBB_ENDPOINT_ENABLED=True,
    )

    assert path not in route_paths(module.app)
    assert path not in _openapi_paths(module.app)
    assert _post_endpoint_name(module.app, path) == "legacy_infer_from_request"
