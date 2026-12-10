import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from inference_server import configuration
from inference_server.hosted import dedicated_auth
from inference_server.hosted.common import HostedRequest
from inference_server.hosted.dedicated_auth import DedicatedAuthMiddleware


@pytest.fixture
def allow_list(monkeypatch):
    monkeypatch.setattr(configuration, "DEDICATED_DEPLOYMENT_WORKSPACE_URL", "ws-url")
    monkeypatch.setattr(
        configuration, "WORKSPACES_WHITELISTED_FOR_LOCAL_DEPLOYMENT", ["ws-a", "ws-b"]
    )


def _scope(headers):
    return {
        "type": "http",
        "method": "GET",
        "path": "/infer/x",
        "query_string": b"",
        "headers": [(name.encode(), value.encode()) for name, value in headers],
    }


def test_hosted_request_keeps_first_occurrence_of_a_repeated_header():
    request = HostedRequest(
        _scope(
            [
                ("Authorization", "Bearer first"),
                ("authorization", "Bearer second"),
                ("Content-Type", "application/json"),
            ]
        ),
        None,
    )

    assert request.headers["authorization"] == "Bearer first"
    assert request.headers["content-type"] == "application/json"


@pytest.mark.parametrize(
    "keys,expected_calls,expected_status",
    [
        (["allowed", "other"], ["allowed"], 200),
        (["other", "allowed"], ["other"], 401),
    ],
)
def test_dedicated_middleware_authorises_the_first_authorization_header(
    monkeypatch, allow_list, keys, expected_calls, expected_status
):
    calls = []
    answers = {"allowed": (True, "ws-a")}

    async def _validate(api_key, *, through_secure_gateway):
        calls.append(api_key)
        return answers.get(api_key, (False, None))

    monkeypatch.setattr(dedicated_auth, "validate_api_key", _validate)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/infer/x")
    async def _probe(request: Request):
        return JSONResponse({"authorization": request.headers.get("authorization")})

    app.add_middleware(DedicatedAuthMiddleware)

    response = TestClient(app).get(
        "/infer/x", headers=[("Authorization", f"Bearer {key}") for key in keys]
    )

    assert response.status_code == expected_status
    assert calls == expected_calls
    if expected_status == 200:
        assert response.json() == {"authorization": f"Bearer {keys[0]}"}


def _v2_app(*, hosted):
    import inference_server.app as app_mod

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.api_route("/{full_path:path}", methods=["GET", "POST"])
    async def _probe(request: Request):
        return JSONResponse({"path": request.scope["path"]})

    app.add_middleware(app_mod._AuthMiddleware)
    if hosted:
        app.add_middleware(DedicatedAuthMiddleware)

    return app


@pytest.mark.parametrize("hosted", [True, False])
def test_v2_bearer_check_authorises_the_first_authorization_header(
    monkeypatch, allow_list, hosted
):
    import inference_server.app as app_mod

    async def _hosted_validate(api_key, *, through_secure_gateway):
        return (api_key == "allowed", "ws-a" if api_key == "allowed" else None)

    async def _inner_validate(api_key):
        return (api_key == "allowed", "ws-a" if api_key == "allowed" else None)

    monkeypatch.setattr(dedicated_auth, "validate_api_key", _hosted_validate)
    monkeypatch.setattr(app_mod, "validate_api_key", _inner_validate)
    client = TestClient(_v2_app(hosted=hosted))

    valid_first = client.post(
        "/v2/models/infer",
        headers=[
            ("Authorization", "Bearer allowed"),
            ("Authorization", "Bearer other"),
        ],
    )
    invalid_first = client.post(
        "/v2/models/infer",
        headers=[
            ("Authorization", "Bearer other"),
            ("Authorization", "Bearer allowed"),
        ],
    )

    assert valid_first.status_code == 200
    assert valid_first.json() == {"path": "/v2/models/infer"}
    if hosted:
        assert invalid_first.status_code == 401
        assert invalid_first.json() == {
            "status": 401,
            "message": "Unauthorized api_key",
        }
    else:
        assert invalid_first.status_code == 403
        assert invalid_first.text == "Invalid API key"


def test_dedicated_middleware_reads_the_body_key_under_the_first_content_type(
    monkeypatch, allow_list
):
    calls = []

    async def _validate(api_key, *, through_secure_gateway):
        calls.append(api_key)
        return (True, "ws-a")

    monkeypatch.setattr(dedicated_auth, "validate_api_key", _validate)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.post("/infer/x")
    async def _probe(request: Request):
        return JSONResponse(await request.json())

    app.add_middleware(DedicatedAuthMiddleware)

    response = TestClient(app).post(
        "/infer/x",
        content=b'{"api_key": "from-body"}',
        headers=[
            ("Content-Type", "application/json"),
            ("Content-Type", "text/plain"),
        ],
    )

    assert response.status_code == 200
    assert calls == ["from-body"]
