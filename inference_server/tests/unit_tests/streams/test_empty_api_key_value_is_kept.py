import pytest

from tests.unit_tests.streams.test_router import (  # noqa: F401
    INITIALISE_PAYLOAD,
    INITIALISE_WEBRTC_PAYLOAD,
    client,
    stream_client,
)


@pytest.fixture(autouse=True)
def _server_key(monkeypatch):
    monkeypatch.setattr(
        "inference_server.configuration.ALLOW_API_KEY_FROM_HEADERS", True
    )
    monkeypatch.setattr("inference_server.legacy.common.DEFAULT_API_KEY", "env-key")


@pytest.mark.parametrize(
    "path,payload,method_name",
    [
        ("/inference_pipelines/initialise", INITIALISE_PAYLOAD, "initialise_pipeline"),
        (
            "/inference_pipelines/initialise_webrtc",
            INITIALISE_WEBRTC_PAYLOAD,
            "initialise_webrtc_pipeline",
        ),
    ],
)
class TestEmptyBodyKey:
    def test_is_forwarded_instead_of_the_server_key(
        self, client, stream_client, path, payload, method_name
    ):
        response = client.post(path, json={**payload, "api_key": ""})

        assert response.status_code == 200
        sent = getattr(stream_client, method_name).await_args.kwargs[
            "initialisation_request"
        ]
        assert sent.api_key == ""

    def test_gives_way_to_the_header_key(
        self, client, stream_client, path, payload, method_name
    ):
        response = client.post(
            path,
            json={**payload, "api_key": ""},
            headers={"Authorization": "Bearer header-key"},
        )

        assert response.status_code == 200
        sent = getattr(stream_client, method_name).await_args.kwargs[
            "initialisation_request"
        ]
        assert sent.api_key == "header-key"
