import importlib
import sys

import pytest
from starlette.testclient import TestClient

from inference_server import configuration

FOREIGN_ORIGIN = "https://evil.example"
_BUILDER_ROUTES_MODULE = "inference_server.builder.routes"


@pytest.fixture
def app_with_empty_allow_origins(monkeypatch, tmp_path):
    import inference_server.app as app_mod

    monkeypatch.setattr(
        "inference_model_manager.watchdogs.start_enabled_watchdogs", lambda: []
    )
    monkeypatch.delenv("INFERENCE_PRELOAD_MODELS", raising=False)
    monkeypatch.setenv("ALLOW_ORIGINS", "")
    importlib.reload(configuration)
    monkeypatch.setattr(configuration, "MODEL_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(configuration, "ENABLE_BUILDER", True)
    sys.modules.pop(_BUILDER_ROUTES_MODULE, None)
    module = importlib.reload(app_mod)
    yield module.app
    monkeypatch.undo()
    importlib.reload(configuration)
    sys.modules.pop(_BUILDER_ROUTES_MODULE, None)
    importlib.reload(app_mod)


def test_empty_allow_origins_parses_to_single_empty_entry(
    app_with_empty_allow_origins,
):
    assert configuration.ALLOW_ORIGINS == [""]


def test_simple_request_with_origin_gets_credentials_and_expose_headers(
    app_with_empty_allow_origins,
):
    with TestClient(app_with_empty_allow_origins, raise_server_exceptions=False) as c:
        response = c.get("/", headers={"Origin": FOREIGN_ORIGIN})

    assert response.headers["access-control-allow-credentials"] == "true"
    assert "access-control-expose-headers" in response.headers
    assert "access-control-allow-origin" not in response.headers


def test_preflight_with_origin_is_rejected_as_disallowed(
    app_with_empty_allow_origins,
):
    with TestClient(app_with_empty_allow_origins, raise_server_exceptions=False) as c:
        response = c.options(
            "/infer/object_detection",
            headers={
                "Origin": FOREIGN_ORIGIN,
                "Access-Control-Request-Method": "POST",
            },
        )

    assert response.status_code == 400
    assert response.text == "Disallowed CORS origin"


def test_request_without_origin_has_no_cors_headers(app_with_empty_allow_origins):
    with TestClient(app_with_empty_allow_origins, raise_server_exceptions=False) as c:
        response = c.get("/")

    assert not [h for h in response.headers if h.startswith("access-control-")]


def test_builder_paths_keep_their_own_cors_policy(app_with_empty_allow_origins):
    with TestClient(app_with_empty_allow_origins, raise_server_exceptions=False) as c:
        page = c.get("/build", headers={"Origin": FOREIGN_ORIGIN})
        api = c.get(
            "/build/api/models",
            headers={"Origin": configuration.BUILDER_ORIGIN},
        )

    assert not [h for h in page.headers if h.startswith("access-control-")]
    assert api.headers["access-control-allow-origin"] == configuration.BUILDER_ORIGIN
