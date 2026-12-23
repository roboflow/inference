import importlib

import pytest
from starlette.testclient import TestClient

from inference_server import configuration
from inference_server.middlewares import headers as headers_mod

ALLOWED_ORIGIN = "https://app.example"


@pytest.fixture
def app_with_empty_execution_id_header(monkeypatch, tmp_path):
    import inference_server.app as app_mod

    monkeypatch.setattr(
        "inference_model_manager.watchdogs.start_enabled_watchdogs", lambda: []
    )
    monkeypatch.delenv("INFERENCE_PRELOAD_MODELS", raising=False)
    monkeypatch.setattr(configuration, "MODEL_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(configuration, "ALLOW_ORIGINS", [ALLOWED_ORIGIN])
    monkeypatch.setattr(configuration, "EXECUTION_ID_HEADER", "")
    importlib.reload(headers_mod)
    module = importlib.reload(app_mod)
    yield module.app
    monkeypatch.undo()
    importlib.reload(headers_mod)
    importlib.reload(app_mod)


def test_empty_execution_id_header_adds_empty_expose_entry(
    app_with_empty_execution_id_header,
):
    with TestClient(
        app_with_empty_execution_id_header, raise_server_exceptions=False
    ) as client:
        response = client.get("/", headers={"Origin": ALLOWED_ORIGIN})

    exposed = response.headers["access-control-expose-headers"].split(",")

    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN
    assert [item.strip() for item in exposed].count("") == 1
