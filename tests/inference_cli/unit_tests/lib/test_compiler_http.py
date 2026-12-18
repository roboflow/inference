import pytest
import requests

from inference_cli.lib.enterprise.inference_compiler.adapters.models_service import (
    ModelsServiceClient,
)
from inference_cli.lib.enterprise.inference_compiler.errors import (
    RequestError,
    RetryError,
)
from inference_cli.lib.enterprise.inference_compiler.utils import http


def test_compiler_registration_and_cache_requests_bound_socket_waits(monkeypatch):
    timeouts = []

    def post(url, **kwargs):
        timeouts.append(kwargs.get("timeout"))
        raise requests.Timeout("unresponsive service")

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr("backoff._sync.time.sleep", lambda _: None)
    client = ModelsServiceClient(api_host="https://api.example", api_key="test")
    with pytest.raises(RetryError):
        client.register_model_package(
            model_id="project/1", package_manifest={}, file_handles=["engine.plan"]
        )
    with pytest.raises(RetryError):
        client.get_public_trt_timing_cache(compilation_features={})
    with pytest.raises(RetryError):
        client.delete_model_package(model_id="project/1", model_package_id="rejected")

    assert timeouts == [(10, 60)] * 9


@pytest.mark.parametrize("status", [200, 403, 503, "timeout"])
def test_upload_bounds_waits_and_reopens_artifact(monkeypatch, tmp_path, status):
    artifact = tmp_path / "engine.plan"
    artifact.write_bytes(b"complete-engine")
    attempts = []

    def put(url, *, headers, data, timeout):
        assert url == "https://storage.example/upload"
        assert headers == {"Content-Type": "application/octet-stream"}
        assert timeout == (10, 60)
        attempts.append(data.read())
        if status == "timeout":
            raise requests.Timeout("stalled upload")

        response = requests.Response()
        response.status_code = status
        response._content = b"storage response"
        return response

    monkeypatch.setattr(http.requests, "put", put)
    monkeypatch.setattr("backoff._sync.time.sleep", lambda _: None)

    def upload():
        http.upload_file_to_cloud(
            file_path=str(artifact),
            url="https://storage.example/upload",
            headers={"Content-Type": "application/octet-stream"},
        )

    if status in (503, "timeout"):
        with pytest.raises(RetryError):
            upload()
        assert attempts == [b"complete-engine"] * 3
    elif status == 403:
        with pytest.raises(RequestError) as error:
            upload()
        assert error.value.status_code == 403
        assert attempts == [b"complete-engine"]
    else:
        upload()
        assert attempts == [b"complete-engine"]
