import importlib
import sys

import pytest
from starlette.testclient import TestClient

from inference_server import configuration

_BUILDER_ROUTES_MODULE = "inference_server.builder.routes"


@pytest.fixture
def hosted_builder_app(tmp_path, monkeypatch):
    import inference_server.app as app_mod

    monkeypatch.setattr(
        "inference_model_manager.watchdogs.start_enabled_watchdogs", lambda: []
    )
    monkeypatch.delenv("INFERENCE_PRELOAD_MODELS", raising=False)
    monkeypatch.setattr(configuration, "MODEL_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(configuration, "ENABLE_BUILDER", True)
    monkeypatch.setattr(configuration, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", "ws")
    sys.modules.pop(_BUILDER_ROUTES_MODULE, None)
    module = importlib.reload(app_mod)
    yield module.app
    monkeypatch.undo()
    sys.modules.pop(_BUILDER_ROUTES_MODULE, None)
    importlib.reload(module)


@pytest.mark.parametrize(
    "method,path",
    [("POST", "/workflows/run"), ("GET", "/build/api")],
)
def test_auth_denial_on_builder_path_carries_builder_cors_headers(
    hosted_builder_app, method, path
):
    origin = configuration.BUILDER_ORIGIN

    with TestClient(hosted_builder_app, raise_server_exceptions=False) as client:
        response = client.request(
            method, path, headers={"Origin": origin, "X-CSRF": "1"}
        )

    assert response.status_code == 401
    assert response.headers["access-control-allow-origin"] == origin
    assert response.headers["access-control-allow-credentials"] == "true"


def test_auth_denial_on_other_path_carries_no_cors_headers(hosted_builder_app):
    with TestClient(hosted_builder_app, raise_server_exceptions=False) as client:
        response = client.post(
            "/infer/object_detection",
            headers={"Origin": configuration.BUILDER_ORIGIN},
        )

    assert response.status_code == 401
    assert "access-control-allow-origin" not in response.headers
